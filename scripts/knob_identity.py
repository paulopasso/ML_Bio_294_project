#!/usr/bin/env python
"""Can a residue's IDENTITY be set by editing its latent, in the raw frame?

chi1 needs the residue's own backbone frame, which for a generated sample costs
an AE encode and so is not post-processing. Identity should not: which atoms
exist is not a direction in space. If that holds, identity is editable directly
on LD1's output, which is what makes the composition application in
scripts/knob_composition.py possible at all.

The edit is z + t * (mu_B - mu_A), where mu are per-type centroids fitted on
609k real residues. t is DIMENSIONLESS: t = 1 lands exactly on the target
type's centroid. That matters because island separations range over roughly
1.3 to 4.1 in latent units, so a fixed absolute step would be a large edit for
a near pair and a small one for a distant pair, and the dose-response curves
would not be comparable.

Three questions, with their nulls:

  1. DOES IT WORK, and does it need the canonical frame? Arms: gen/raw on LD1's
     own z, gen/canon, real/raw. Null: a matched-norm random direction.
  2. IS IT REALLY THE LATENT, or could a probe have told us the answer anyway?
     A linear identity probe trained on real GLOBAL-frame latents is scored on
     generated z. If that transfers, the type structure is shared.
  3. DO SUBSTITUTION PARTNERS STEER BETTER? The latent clusters chemically
     similar types together (the paper's Fig. 8), so the tempting story is that
     the code has learned substitution chemistry. Tested three ways, because
     the naive comparison is confounded: partners are also CLOSER (so their
     edits are smaller) and usually SIMILAR IN SIZE (so they cost less
     sterically). Hence a gap-matched arm, within-source-type stratification,
     and a split by whether the target side chain is bigger.

    python scripts/knob_identity.py --per-sample 10 --real-proteins 60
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
from laprot.constants import AA3, AA_INDEX
from laprot.encoder import Autoencoder
from laprot.features import chi_angles, load_atom37, rotamer_state
from laprot.steering import backbone_shift, clash_count

TS = np.array([0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0])

# Heavy-atom side-chain size, for the volume control. The partner-vs-arbitrary
# comparison is confounded by size, so "is the target bigger" has to be a
# column rather than an afterthought.
SIDECHAIN_ATOMS = {
    "GLY": 0, "ALA": 1, "SER": 2, "CYS": 2, "THR": 3, "VAL": 3, "PRO": 3,
    "ASN": 4, "ASP": 4, "LEU": 4, "ILE": 4, "MET": 4, "GLN": 5, "GLU": 5,
    "LYS": 5, "HIS": 6, "ARG": 7, "PHE": 7, "TYR": 8, "TRP": 10,
}

# Conventional exchangeable groups (BLOSUM-style chemistry), used only as the
# hypothesis under test -- not as an assumption anywhere else.
PARTNERS = [
    ("ASP", "GLU"), ("ASN", "GLN"), ("SER", "THR"), ("ILE", "VAL"),
    ("ILE", "LEU"), ("LEU", "VAL"), ("PHE", "TYR"), ("TYR", "TRP"),
    ("LYS", "ARG"), ("ALA", "SER"), ("ASP", "ASN"), ("GLU", "GLN"),
]


def atom37_mask(aatype: np.ndarray) -> np.ndarray:
    from openfold.np import residue_constants as rc
    return rc.restype_atom37_mask[np.clip(aatype, 0, 20)].astype(bool)


def is_partner(a: str, b: str) -> bool:
    return (a, b) in PARTNERS or (b, a) in PARTNERS


def identity_probe(res: pd.DataFrame, cols, seed: int = 0):
    """Multinomial logistic probe on raw-frame latents; returns (model, acc).

    Deliberately LINEAR and deliberately fitted in the GLOBAL frame: the claim
    being tested is that type is linearly readable without any frame
    correction, so a nonlinear model or a canonicalised one would not answer
    the question asked.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    X = res[cols].to_numpy(float)
    y = res.aa3.to_numpy()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2,
                                          random_state=seed, stratify=y)
    m = LogisticRegression(max_iter=2000, multi_class="multinomial")
    m.fit(Xtr, ytr)
    return m, float(m.score(Xte, yte))


def run_pair(kb, rows, meta, z0, ca_nm, i, src, dst, mu, rng, ts=TS) -> None:
    """One A->B identity edit, plus its matched-norm random control."""
    gap = knob.island_gap(mu, src, dst)
    d = (mu[dst] - mu[src]) / gap
    rnd = knob.rand_unit(rng)
    for arm, vec in (("direction", d), ("random", rnd)):
        dec, _ = kb.decode_doses(z0, ca_nm, i, vec, gap, ts)
        base = dec["coords_ang"][0]
        for k, t in enumerate(ts):
            c, am = dec["coords_ang"][k], dec["atom_mask"][k]
            new = AA3[int(dec["aatype"][k][i])]
            resn = np.asarray([AA3[int(a)] for a in dec["aatype"][k]],
                              dtype=object)
            chi1 = chi_angles(c, am, resn)[i, 0]
            bad, tot = knob.sidechain_bond_outliers(c, am, new, i)
            rows.append(dict(
                **meta["tags"], resi=int(i), src=src, dst=dst, arm=arm,
                t=float(t), gap=gap, partner=is_partner(src, dst),
                bigger=SIDECHAIN_ATOMS[dst] > SIDECHAIN_ATOMS[src],
                d_size=SIDECHAIN_ATOMS[dst] - SIDECHAIN_ATOMS[src],
                new_aa=new, hit=(new == dst),
                rotamer_ok=bool(not np.isnan(chi1)) if dst not in ("ALA", "GLY")
                else True,
                clashes=clash_count(c, am, i),
                adj_clashes=knob.adjacent_clashes(c, am, i),
                cacb=knob.cacb_length(c, am, i),
                bond_bad=bad, bond_tot=tot,
                min_nb=knob.min_neighbour_dist(c, am, i),
                bb_shift=backbone_shift(base, c, i),
                crowd=meta["crowd"][i],
            ))


def choose_targets(src: str, mu: dict, rng, n_arb: int = 2) -> list[str]:
    """One partner target and `n_arb` arbitrary ones for a source type.

    Arbitrary targets are drawn at random rather than picked, so the arbitrary
    arm is not accidentally stacked with easy or hard cases.
    """
    parts = [b for b in mu if b != src and is_partner(src, b)]
    arb = [b for b in mu if b != src and not is_partner(src, b)]
    out = []
    if parts:
        out.append(str(rng.choice(parts)))
    out += [str(x) for x in rng.choice(arb, size=min(n_arb, len(arb)),
                                      replace=False)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", type=Path, default=Path("results/knob_samples.npz"))
    ap.add_argument("--residues", type=Path, default=Path("data/residues.parquet"))
    ap.add_argument("--ckpt", type=Path, default=Path("checkpoints/AE1_ucond_512.ckpt"))
    ap.add_argument("--structures", type=Path, default=Path("data/structures"))
    ap.add_argument("--per-sample", type=int, default=10)
    ap.add_argument("--real-proteins", type=int, default=60)
    ap.add_argument("--per-real", type=int, default=6)
    ap.add_argument("--skip", type=int, default=400)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--probe-rows", type=int, default=120_000)
    ap.add_argument("--no-canon", action="store_true",
                    help="skip the canonical-frame arm (it costs one AE "
                         "encode per residue and identity does not need it)")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    res = pd.read_parquet(args.residues, columns=["aa3"] + knob.Z)
    mu, sd = knob.fit_identity(res, knob.Z)
    print(f"islands fitted on {len(res):,} real residues; mean within-island "
          f"scatter {np.mean(list(sd.values())):.3f}", flush=True)
    gaps = [(knob.island_gap(mu, a, b), a, b)
            for ii, a in enumerate(AA3) for b in AA3[ii + 1:]]
    gaps.sort()
    print(f"island gaps: min {gaps[0][0]:.2f} ({gaps[0][1]}-{gaps[0][2]}), "
          f"max {gaps[-1][0]:.2f} ({gaps[-1][1]}-{gaps[-1][2]})", flush=True)

    sub = res.sample(n=min(args.probe_rows, len(res)), random_state=0)
    probe, acc = identity_probe(sub, knob.Z)
    print(f"linear identity probe on RAW latents: held-out real acc {acc:.4f}",
          flush=True)
    del res

    ae = Autoencoder(str(args.ckpt))
    kb = knob.Knob(ae)
    rng = np.random.default_rng(args.seed)
    rows: list[dict] = []
    probe_rows: list[dict] = []
    t0 = time.time()

    bank = knob.load_bank(args.bank) if args.bank.exists() else []
    if args.max_samples:
        bank = bank[: args.max_samples]
    print(f"\n=== generated: {len(bank)} samples ===", flush=True)
    for n, s in enumerate(bank, 1):
        aa, L = s["aa"], s["L"]
        M = atom37_mask(aa)
        X = s["X"]
        ca_ang = X[:, 1, :]
        crowd = np.array([knob.crowding(ca_ang, i) for i in range(L)])
        ca_nm = s["ca"] - s["ca"].mean(0)
        # probe transfer: does a probe trained on REAL raw latents read LD1's?
        pred = probe.predict(s["z"])
        probe_rows.append(dict(sample=s["tag"], L=L, n=L,
                               acc=float(np.mean(pred == [AA3[int(a)] for a in aa]))))
        for i in rng.permutation(L)[: args.per_sample]:
            i = int(i)
            src = AA3[int(aa[i])]
            for dst in choose_targets(src, mu, rng):
                meta = dict(tags=dict(population="gen", sample=s["tag"], L=L,
                                      frame="raw", latent="ld1"), crowd=crowd)
                run_pair(kb, rows, meta, s["z"], ca_nm, i, src, dst, mu, rng)
                if not args.no_canon:
                    zc, cac, Xr = kb.canonical_view(X, M, aa, i)
                    meta2 = dict(tags=dict(population="gen", sample=s["tag"],
                                           L=L, frame="canon", latent="ae"),
                                 crowd={i: crowd[i]})
                    run_pair(kb, rows, meta2, zc, cac, i, src, dst, mu, rng)
        if n % 5 == 0:
            print(f"  {n}/{len(bank)}, {len(rows):,} rows, "
                  f"{time.time() - t0:.0f}s", flush=True)

    paths = sorted(args.structures.glob("*.pdb"))[args.skip: args.skip + 4 * args.real_proteins]
    print(f"\n=== real: up to {args.real_proteins} structures ===", flush=True)
    used = 0
    for path in paths:
        if used >= args.real_proteins:
            break
        st = load_atom37(path)
        if not 40 <= len(st["resname"]) <= 320:
            continue
        used += 1
        aa = np.array([AA_INDEX[r] for r in st["resname"]])
        X, M = np.nan_to_num(st["coords"]), st["mask"]
        L = len(aa)
        ca_ang = X[:, 1, :]
        crowd = np.array([knob.crowding(ca_ang, i) for i in range(L)])
        z_raw = kb.encode(X, M, aa, st["resseq"])
        ca_nm = X[:, 1, :] * 0.1
        ca_nm = ca_nm - ca_nm.mean(0)
        ok = [i for i in range(L) if M[i, :3].all() and st["plddt"][i] >= 70]
        for i in rng.permutation(ok)[: args.per_real]:
            i = int(i)
            src = AA3[int(aa[i])]
            for dst in choose_targets(src, mu, rng):
                meta = dict(tags=dict(population="real", sample=path.stem, L=L,
                                      frame="raw", latent="ae"), crowd=crowd)
                run_pair(kb, rows, meta, z_raw, ca_nm, i, src, dst, mu, rng)
        if used % 20 == 0:
            print(f"  {used}/{args.real_proteins}, {len(rows):,} rows, "
                  f"{time.time() - t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    df["clash"] = df.clashes > 0
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out / "knob_identity.parquet", index=False)
    pr = pd.DataFrame(probe_rows)
    if len(pr):
        pr.to_csv(args.out / "knob_identity_probe.csv", index=False)

    print(f"\n{len(df):,} rows | "
          f"{df.groupby(['population','sample','resi']).ngroups:,} residues | "
          f"{time.time() - t0:.0f}s")

    if len(pr):
        tot = int(pr.n.sum())
        w = float((pr.acc * pr.n).sum() / tot)
        print(f"\n=== probe transfer ===\nlinear probe trained on REAL raw "
              f"latents, scored on LD1's generated z: {w:.4f} "
              f"({tot:,} residues); held-out real {acc:.4f}")

    summ = (df.groupby(["population", "frame", "arm", "t"])
              .agg(n=("hit", "size"), hit=("hit", "mean"),
                   clash=("clash", "mean"), cacb=("cacb", "mean"),
                   min_nb=("min_nb", "mean"), bb_shift=("bb_shift", "mean"))
              .reset_index())
    summ.to_csv(args.out / "knob_identity_summary.csv", index=False)
    print("\n=== identity hit rate ===")
    print(summ.round(4).to_string(index=False))

    print("\n=== direction vs random, with z ===")
    out = []
    for keys, g in df.groupby(["population", "frame", "t"]):
        a, b = g[g.arm == "direction"].hit, g[g.arm == "random"].hit
        if not len(a) or not len(b):
            continue
        lo, hi = knob.boot_ci(a.to_numpy(float))
        out.append(dict(population=keys[0], frame=keys[1], t=keys[2], n=len(a),
                        direction=a.mean(), lo=lo, hi=hi, random=b.mean(),
                        z=knob.two_prop_z(a.sum(), len(a), b.sum(), len(b))))
    pd.DataFrame(out).to_csv(args.out / "knob_identity_contrast.csv", index=False)
    print(pd.DataFrame(out).round(4).to_string(index=False))

    d1 = df[(df.arm == "direction") & (df.t == 1.0)]
    print("\n=== partners vs arbitrary at t=1 (the chemistry hypothesis) ===")
    print(d1.groupby(["population", "frame", "partner"])
            .agg(n=("hit", "size"), hit=("hit", "mean"), clash=("clash", "mean"),
                 gap=("gap", "mean")).round(4).to_string())

    # Gap-matched: restrict arbitrary pairs to the partners' gap range, because
    # partners are closer and a closer target is an easier target.
    print("\n=== gap-matched ===")
    for (pop, fr), g in d1.groupby(["population", "frame"]):
        pg = g[g.partner].gap
        if not len(pg):
            continue
        lo, hi = pg.min(), pg.max()
        m = g[(~g.partner) & g.gap.between(lo, hi)]
        print(f"  {pop}/{fr}: partner {g[g.partner].hit.mean():.4f} "
              f"(n={g.partner.sum()}) vs arbitrary in gap [{lo:.2f},{hi:.2f}] "
              f"{m.hit.mean():.4f} (n={len(m)})")

    print("\n=== within source type (removes the type-mix confound) ===")
    for (pop, fr), g in d1.groupby(["population", "frame"]):
        diffs = []
        for src, h in g.groupby("src"):
            p, a = h[h.partner].hit, h[~h.partner].hit
            if len(p) >= 2 and len(a) >= 2:
                diffs.append(p.mean() - a.mean())
        if diffs:
            from scipy.stats import wilcoxon
            try:
                pv = wilcoxon(diffs).pvalue
            except ValueError:
                pv = np.nan
            print(f"  {pop}/{fr}: mean partner-minus-arbitrary "
                  f"{np.mean(diffs):+.4f} over {len(diffs)} source types, "
                  f"Wilcoxon p={pv:.3f}")

    print("\n=== structural cost: is it chemistry or just volume? ===")
    print(d1.assign(size=np.where(d1.bigger, "to larger", "to smaller/equal"))
            .groupby(["size", "partner"])
            .agg(n=("clash", "size"), clash=("clash", "mean"),
                 min_nb=("min_nb", "mean")).round(4).to_string())
    print("\nwrote knob_identity.parquet + 3 CSVs")


if __name__ == "__main__":
    main()
