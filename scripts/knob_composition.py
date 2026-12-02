#!/usr/bin/env python
"""The application: correct LD1's amino-acid composition after sampling.

LD1's generated composition is far from natural -- Glu roughly 3x over, Trp
about 0.05x, Cys 0.10x, Ser 0.25x under. Note that La-Proteina's paper does not
report sample composition at all, so this bias is measured here rather than
cited; the measurement is part of the claim and the `--gen-only` mode exists to
report it on its own.

If identity is editable in the raw frame (scripts/knob_identity.py), the bias
is fixable AFTER sampling: move surplus-type residues toward deficit-type
islands. This is the whole point of the capability, and the reason it is not
just interpretability -- there is no retraining, no guidance hook inside the
sampler, and no AE pass. It is a post-processing step on the model's output.

Plan: count each type's surplus and deficit against the natural composition,
then match surplus residues to deficit types greedily by latent island distance
-- cheapest edits first. All edits are applied SIMULTANEOUSLY at a shared dose,
which is the realistic setting and also the hard one: ~50 edits per protein
could interfere, and only a joint decode can show whether they do.

FOUR ARMS, and the nulls are not a formality here. LD1's composition is
over-concentrated, so ANY identity churn disperses it toward natural and moves
TVD on its own. Without the nulls the headline number would be unreadable:
  transport  -- the plan
  random     -- matched-norm random direction per edited residue
  shuffled   -- same residues, same step norms, random target type
  focus      -- a small plan aimed only at Trp/Cys/Ser, the worst-depleted
                types, which the cheapest-first plan rarely reaches

Reported against two reference points, because "TVD 0.05" means nothing alone:
the plan's own integerisation floor (what a perfect plan could reach), and the
AE's round-trip drift floor (what re-encoding costs even with no edit).

    python scripts/knob_composition.py
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import torch

torch.set_num_threads(4)

from laprot import knob
from laprot.constants import AA3, AA_INDEX, DSSP8_TO_3, MAX_ASA
from laprot.encoder import Autoencoder
from laprot.features import dssp_and_sasa
from laprot.steering import backbone_shift, clash_count

TS = np.array([0.0, 0.5, 0.75, 1.0, 1.25, 1.5])
HARD = ["TRP", "CYS", "SER"]   # the worst-depleted types


def atom37_mask(aatype: np.ndarray) -> np.ndarray:
    from openfold.np import residue_constants as rc
    return rc.restype_atom37_mask[np.clip(aatype, 0, 20)].astype(bool)


def _unit(disp):
    """Split a displacement into (unit direction, magnitude).

    The decode path applies `dose * unit * direction`, so an edit computed as a
    whole vector has to be expressed that way to reuse it. At dose 1 the two
    are identical.
    """
    n = float(np.linalg.norm(disp))
    return (disp / n if n > 0 else disp), n


def focus_plan(aa, nat_vec, mu, eligible, rng, per_type: int = 2):
    """A small plan aimed at the worst-depleted types.

    The cheapest-first transport plan optimises total cost, so it rarely buys
    the expensive edits into Trp -- yet those are the ones a user would ask
    for. Sources are the most over-produced types present in the sample, and
    residues are drawn at random within a type to avoid the positional
    confound that picking by index would introduce.
    """
    aa = np.asarray(aa).astype(int)
    L = len(aa)
    cnt = np.bincount(aa, minlength=20).astype(float)
    ratio = np.where(nat_vec > 0, cnt / np.maximum(L * nat_vec, 1e-9), 0.0)
    src_order = [int(a) for a in np.argsort(-ratio) if cnt[a] >= 2][:4]
    plan, taken = [], set()
    for tgt in HARD:
        b = AA_INDEX[tgt]
        got = 0
        for a in src_order:
            cands = [i for i in range(L)
                     if eligible[i] and aa[i] == a and i not in taken]
            if not cands:
                continue
            i = int(rng.choice(cands))
            taken.add(i)
            plan.append((i, a, b))
            got += 1
            if got >= per_type:
                break
    return plan


def structure_context(X, M, aa, tmpdir: Path, tag: str):
    """(ss3, rsa) per residue for a decoded structure, via mdtraj DSSP.

    Computed ONCE per sample and reused by every arm, which is exact rather
    than a shortcut: the decoder passes the Ca trace through unchanged, so
    every arm shares one backbone and therefore one secondary structure. Only
    side chains differ, and DSSP reads the backbone.
    """
    pdb = tmpdir / f"{tag}.pdb"
    knob.write_pdb(pdb, X, M, aa)
    try:
        g = dssp_and_sasa(pdb, len(aa))
    except Exception as exc:                      # mdtraj parse failures
        print(f"    [warn] DSSP failed on {tag}: {exc}")
        return None, None
    ss3 = np.array([DSSP8_TO_3.get(c, "C") for c in g["ss8"]], dtype=object)
    rsa = np.array([g["sasa"][i] / MAX_ASA[AA3[int(aa[i])]]
                    for i in range(len(aa))])
    pdb.unlink(missing_ok=True)
    return ss3, rsa


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", type=Path, default=Path("results/knob_samples.npz"))
    ap.add_argument("--residues", type=Path, default=Path("data/residues.parquet"))
    ap.add_argument("--ckpt", type=Path, default=Path("checkpoints/AE1_ucond_512.ckpt"))
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--pick", default="random", choices=["random", "first"],
                    help="which surplus residue of a type to move; 'first' is "
                         "the positionally confounded version, kept so the "
                         "confound can be measured")
    ap.add_argument("--reference", type=Path,
                    default=Path("results/crystal_residues.parquet"),
                    help="real residues with ss3 and rsa, for the natural "
                         "sequence-structure PMI table")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()

    res = pd.read_parquet(args.residues, columns=["aa3"] + knob.Z)
    mu, _ = knob.fit_identity(res, knob.Z)
    # Island shapes, not just their centres: a plain translation carries the
    # residue's offset from its own island into the target island unchanged,
    # which lands it in the target's far tail whenever the two islands have
    # different shapes. The transport map reshapes the offset instead.
    islands = knob.fit_islands(res, knob.Z)
    nat = res.aa3.value_counts(normalize=True)
    nat_vec = np.array([nat.get(a, 0.0) for a in AA3])
    print(f"natural composition from {len(res):,} real residues", flush=True)
    del res

    pmi = {}
    if args.reference.exists():
        pmi = knob.context_pmi(pd.read_parquet(args.reference))
        print(f"natural sequence-structure PMI over {len(pmi)} "
              f"(ss3, burial) contexts from {args.reference.name}", flush=True)
    else:
        print(f"[warn] {args.reference} missing -- the position-aware arm "
              f"will be skipped", flush=True)

    ae = Autoencoder(str(args.ckpt))
    kb = knob.Knob(ae)
    rng = np.random.default_rng(args.seed)
    tmpdir = args.out / "_knob_tmp"
    tmpdir.mkdir(parents=True, exist_ok=True)
    bank = knob.load_bank(args.bank)
    if args.max_samples:
        bank = bank[: args.max_samples]
    print(f"{len(bank)} LD1 samples, {sum(s['L'] for s in bank):,} residues\n",
          flush=True)

    rows, perres = [], []
    t0 = time.time()
    for s in bank:
        aa, L, z = s["aa"], s["L"], s["z"]
        X = s["X"]
        M = atom37_mask(aa)
        ca_nm = s["ca"] - s["ca"].mean(0)
        eligible = np.ones(L, dtype=bool)
        plan = knob.transport_plan(aa, nat_vec, mu, eligible, rng, args.pick)
        floor = knob.plan_floor(aa, nat_vec, mu, eligible)
        # The position-aware plan converts the SAME number of residues of the
        # SAME types -- so the composition, and therefore the TVD, is
        # identical by construction. Only which positions get edited changes.
        ss3, rsa = (structure_context(X, M, aa, tmpdir, s["tag"])
                    if pmi else (None, None))
        scorer = None
        if ss3 is not None:
            scorer = knob.pmi_scorer(pmi, ss3, knob.burial_tercile(rsa))
            plan_aware = knob.transport_plan(aa, nat_vec, mu, eligible, rng,
                                             args.pick, score=scorer)
        else:
            plan_aware = []
        tvd0 = knob.tvd(aa, nat_vec)
        # The AE's drift on this generated structure: the floor any re-encode
        # comparison has to be read against.
        z_ae = kb.encode(X, M, aa)
        ld1_drift = float(np.linalg.norm(z_ae - z) / np.linalg.norm(z))

        deltas = {}
        for i, a, b in plan:
            d = mu[AA3[b]] - mu[AA3[a]]
            deltas[i] = (d / np.linalg.norm(d), float(np.linalg.norm(d)), a, b)

        arms: dict[str, tuple[list, dict]] = {}
        arms["transport"] = ([(i, deltas[i][0], deltas[i][1]) for i, _, _ in plan],
                             deltas)
        arms["random"] = ([(i, knob.rand_unit(rng), deltas[i][1])
                           for i, _, _ in plan], deltas)
        shuf = []
        for i, a, _b in plan:
            opts = [k for k in range(20) if AA3[k] in mu and k != a]
            b2 = int(rng.choice(opts))
            d = mu[AA3[b2]] - mu[AA3[a]]
            # the real plan's step norm is kept, so the null is matched in
            # magnitude and differs only in where it points
            shuf.append((i, d / np.linalg.norm(d), deltas[i][1]))
        arms["shuffled"] = (shuf, deltas)

        # Same plan, same residues, same target types -- so the composition
        # and its TVD are identical by construction. Only the shape of each
        # displacement differs, which isolates the on-manifold question.
        ot_edits = [(i, *_unit(knob.ot_edit(islands, AA3[a], AA3[b], z[i])))
                    for i, a, b in plan
                    if AA3[a] in islands and AA3[b] in islands]
        if len(ot_edits) == len(plan):
            arms["transport_ot"] = (ot_edits, deltas)

        if plan_aware:
            da = {}
            for i, a, b in plan_aware:
                d = mu[AA3[b]] - mu[AA3[a]]
                da[i] = (d / np.linalg.norm(d), float(np.linalg.norm(d)), a, b)
            arms["transport_aware"] = (
                [(i, da[i][0], da[i][1]) for i, _, _ in plan_aware], da)
            # The two fixes are orthogonal -- the transport map decides the
            # SHAPE of each displacement, position-aware placement decides
            # WHICH residue is moved -- so the combination is the one to ship
            # if both hold up.
            both = [(i, *_unit(knob.ot_edit(islands, AA3[a], AA3[b], z[i])))
                    for i, a, b in plan_aware
                    if AA3[a] in islands and AA3[b] in islands]
            if len(both) == len(plan_aware):
                arms["transport_ot_aware"] = (both, da)

        fp = focus_plan(aa, nat_vec, mu, eligible, rng)
        if fp:
            fd = {}
            for i, a, b in fp:
                d = mu[AA3[b]] - mu[AA3[a]]
                fd[i] = (d / np.linalg.norm(d), float(np.linalg.norm(d)), a, b)
            arms["focus"] = ([(i, fd[i][0], fd[i][1]) for i, _, _ in fp], fd)
            arms["focus_random"] = ([(i, knob.rand_unit(rng), fd[i][1])
                                     for i, _, _ in fp], fd)

        print(f"{s['tag']} L={L} TVD0={tvd0:.4f} floor={floor:.4f} "
              f"edits={len(plan)} drift={ld1_drift:.4f}", flush=True)

        for arm, (edits, dmap) in arms.items():
            if not edits:
                continue
            plan_a = (fp if arm.startswith("focus")
                      else plan_aware
                      if arm in ("transport_aware", "transport_ot_aware")
                      else plan)
            dec, Zb = kb.decode_multi(z, ca_nm, edits, TS)
            edited = np.array([i for i, _, _ in plan_a], dtype=int)
            nonedit = np.setdiff1d(np.arange(L), edited)
            for k, t in enumerate(TS):
                aan = dec["aatype"][k].astype(int)
                c, am = dec["coords_ang"][k], dec["atom_mask"][k]
                hit = (float(np.mean([aan[i] == dmap[i][3] for i, _, _ in plan_a]))
                       if arm.startswith("transport") or arm == "focus"
                       else np.nan)
                z_re = kb.encode(c, am, aan)
                rows.append(dict(
                    sample=s["tag"], L=L, arm=arm, t=float(t),
                    n_edits=len(plan_a), tvd0=tvd0, tvd=knob.tvd(aan, nat_vec),
                    plan_floor=floor, plan_hit=hit,
                    collateral=float((aan[nonedit] != aa[nonedit]).mean())
                    if len(nonedit) else np.nan,
                    clash_edited=float(np.mean(
                        [clash_count(c, am, int(i)) > 0 for i in edited])),
                    clash_other=float(np.mean(
                        [clash_count(c, am, int(j)) > 0 for j in nonedit[::3]]))
                    if len(nonedit) else np.nan,
                    drift=float(np.linalg.norm(z_re - Zb[k])
                                / np.linalg.norm(Zb[k])),
                    ld1_drift=ld1_drift,
                    **{f"n_{a.lower()}": int((aan == AA_INDEX[a]).sum())
                       for a in AA3},
                ))
                if arm.startswith("transport") or arm == "focus":
                    for i, a, b in plan_a:
                        perres.append(dict(
                            sample=s["tag"], arm=arm, t=float(t), resi=int(i),
                            src=AA3[a], dst=AA3[b], new_aa=AA3[int(aan[i])],
                            hit=bool(aan[i] == b), gap=dmap[i][1],
                            clashes=clash_count(c, am, int(i)),
                            crowd=knob.crowding(X[:, 1, :], int(i)),
                            min_nb=knob.min_neighbour_dist(c, am, int(i)),
                            ss3=(str(ss3[i]) if ss3 is not None else None),
                            bur=(int(knob.burial_tercile(rsa)[i])
                                 if rsa is not None else None),
                            # natural fit of the NEW type here, minus the fit
                            # of the type that was there: positive means the
                            # edit put a residue somewhere it belongs
                            pmi_new=(scorer(int(i), b) if scorer else np.nan),
                            pmi_old=(scorer(int(i), a) if scorer else np.nan),
                            # "the backbone is held fixed" is true only of CA:
                            # N, C and O are decoded from z and do move, so
                            # the application must measure that rather than
                            # inherit the chi1 script's assurance.
                            bb_shift=backbone_shift(dec["coords_ang"][0], c,
                                                    int(i)),
                            # a clash COUNT at 2.5 A hides a 1.2 A overlap;
                            # real structures contain no sub-1.5 A contacts at
                            # all, so the severity needs its own columns
                            worst_nb=knob.min_neighbour_dist(c, am, int(i)),
                            cacb=knob.cacb_length(c, am, int(i)),
                            # how far outside the TARGET island this edit
                            # landed, in island sd: an edit that puts a
                            # residue where no real residue of that type has
                            # ever been is not a mutation, whatever the label
                            off_sd=knob.mahalanobis_off(
                                islands, AA3[b], Zb[k][int(i)])))

    df = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out / "knob_composition.parquet", index=False)
    pd.DataFrame(perres).to_parquet(args.out / "knob_composition_perres.parquet",
                                    index=False)
    print(f"\n{time.time() - t0:.0f}s, {len(bank)} samples\n")

    g = (df.groupby(["arm", "t"])
           .agg(n=("tvd", "size"), tvd=("tvd", "mean"),
                plan_hit=("plan_hit", "mean"), collateral=("collateral", "mean"),
                clash_ed=("clash_edited", "mean"), clash_oth=("clash_other", "mean"),
                drift=("drift", "mean"), trp=("n_trp", "mean"),
                cys=("n_cys", "mean"), ser=("n_ser", "mean"), glu=("n_glu", "mean"))
           .reset_index())
    g.to_csv(args.out / "knob_composition_summary.csv", index=False)
    print(g.round(4).to_string(index=False))

    print(f"\nplan integerisation floor: {df.plan_floor.mean():.4f} "
          f"| LD1's own re-encode drift: {df.ld1_drift.mean():.4f}")

    print("\n=== paired per-sample change in TVD, transport vs its nulls ===")
    base = df[(df.t == 0) & (df.arm == "transport")].set_index("sample").tvd
    from scipy.stats import wilcoxon
    for arm in ("transport", "random", "shuffled"):
        a = df[(df.t == 1.0) & (df.arm == arm)].set_index("sample").tvd
        j = base.align(a, join="inner")
        d = (j[1] - j[0]).dropna()
        if len(d) < 3:
            continue
        try:
            pv = wilcoxon(d).pvalue
        except ValueError:
            pv = np.nan
        print(f"  {arm:10s} dTVD {d.mean():+.4f} +- {d.std() / np.sqrt(len(d)):.4f} "
              f"(n={len(d)}, Wilcoxon p={pv:.2g})")

    print("\n=== counts per 150 residues: LD1 vs steered vs natural ===")
    sc = 150.0
    for a in ("TRP", "CYS", "SER", "GLU", "ALA"):
        col = f"n_{a.lower()}"
        z0 = df[(df.t == 0) & (df.arm == "transport")]
        z1 = df[(df.t == 1.0) & (df.arm == "transport")]
        print(f"  {a}: LD1 {(z0[col] / z0.L * sc).mean():6.2f}  "
              f"steered {(z1[col] / z1.L * sc).mean():6.2f}  "
              f"natural {nat.get(a, 0) * sc:6.2f}")

    pr = pd.DataFrame(perres)
    if len(pr):
        print("\n=== per-edit outcome at t=1 (transport) ===")
        p1 = pr[(pr.t == 1.0) & (pr.arm == "transport")]
        print(f"  plan hit {p1.hit.mean():.4f} (n={len(p1)}), "
              f"clash {float((p1.clashes > 0).mean()):.4f}")
        print("\n  by crowding:")
        print(p1.assign(crowded=p1.crowd >= 5).groupby("crowded")
                .agg(n=("hit", "size"), hit=("hit", "mean"),
                     clash=("clashes", lambda x: float((x > 0).mean())),
                     min_nb=("min_nb", "mean")).round(4).to_string())
        print("\n  hardest targets:")
        print(p1.groupby("dst").agg(n=("hit", "size"), hit=("hit", "mean"),
                                    clash=("clashes", lambda x: float((x > 0).mean())))
                .sort_values("hit").round(4).to_string())
    print("\nwrote knob_composition.parquet, _perres.parquet, _summary.csv")


if __name__ == "__main__":
    main()
