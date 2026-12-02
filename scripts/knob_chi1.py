#!/usr/bin/env python
"""Does the chi1 knob work on GENERATED latents, and how far does it carry?

Part B fitted per-type chi1 directions on real encoded latents and steered real
structures (92.7% at dose 6). The question here is whether the same directions
work on latents LD1 sampled from nothing -- which is not guaranteed, because
LD1's latent distribution is narrower than the encoder's and sits off the
frame-consistency floor.

Four things are varied, and each one is a possible way for the claim to fail:

  POPULATION   gen  -- LD1 samples; the real test
               real -- held-out PDB structures through the identical pipeline,
                       so "it works on generated latents" has a same-code
                       reference rather than a number quoted from Part B
  FRAME        canon -- the residue's own backbone frame (costs an AE encode)
               raw   -- the global frame; the only one LD1's own z lives in
  LATENT       ld1   -- LD1's own generated z, edited directly
               ae    -- the AE's re-encoding of the same generated structure.
                        If these differ, "steering generated proteins" would
                        really mean "steering the AE's reading of them".
  ARM          direction vs a matched-norm RANDOM direction at every dose.

The random arm is not decoration. A rotamer has three states, so a hit rate of
~0.33 is free, and any large perturbation of a latent changes the decoded side
chain somehow. Only the gap between the fitted direction and a random one of
the same length is evidence of control.

Damage is measured at the same time, because a direction that "works" by
breaking the side chain is not a knob: identity preservation, CA-CB bond
length, side-chain bond outliers, clashes (non-local and immediately adjacent
separately), closest approach, and backbone displacement.

    python scripts/knob_chi1.py --per-sample 12 --real-proteins 120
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

DOSES = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0])


def atom37_mask(aatype: np.ndarray) -> np.ndarray:
    """Which atom37 slots exist for each residue type, (L, 37) bool.

    LD1's `mask` is a residue mask of shape (L,), not the per-atom mask the
    encoder needs. Inferring occupancy from zero coordinates would silently
    delete any atom the decoder happened to place at the origin, so the
    canonical per-type atom set is taken from the vendored openfold -- the same
    source `laprot.constants` is verified against, and the same one
    `scripts/flow_latents.py` uses, so the two agree by construction.
    """
    from openfold.np import residue_constants as rc
    return rc.restype_atom37_mask[np.clip(aatype, 0, 20)].astype(bool)


def load_or_build_geometry(path: Path, structures: Path, n_proteins: int):
    """Mean side-chain bond lengths and angles from real structures.

    Cached, because it is pure geometry over a few hundred PDBs and does not
    change between runs. Built from real structures rather than from a
    hard-coded ideal-geometry table so that the comparison is "no worse than
    the structures the model was trained on", which is the standard the edit
    actually has to meet.
    """
    if path.exists():
        ref = np.load(path, allow_pickle=True).item()
        print(f"side-chain geometry reference: {len(ref)} types (cached)")
        return ref
    paths = sorted(structures.glob("*.pdb"))[:n_proteins]
    if not paths:
        print("  no structures for a geometry reference; "
              "strict metrics will be NaN")
        return None
    C, M, R = [], [], []
    for q in paths:
        try:
            st = load_atom37(q)
        except Exception:
            continue
        C.append(st["coords"])
        M.append(st["mask"])
        R.append(st["resname"])
    if not C:
        return None
    coords = np.concatenate(C)
    mask = np.concatenate(M)
    resn = np.concatenate(R)
    ref = knob.sidechain_geometry_reference(coords, mask, resn)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, ref, allow_pickle=True)
    nb = sum(len(v["bonds"]) for v in ref.values())
    na = sum(len(v["angles"]) for v in ref.values())
    print(f"side-chain geometry reference: {len(ref)} types, {nb} bonds, "
          f"{na} angles, from {len(resn):,} real residues -> {path}")
    return ref


def measure(dec, k, i, resname, aa_i, base_coords, geom=None) -> dict:
    """All the damage metrics for one decoded variant at one dose.

    CA-CB length and the 1.0-2.1 A bond window are both BLIND to the damage
    this edit actually does: CA-CB stays at 1.525-1.530 A at every dose and
    the loose window catches under 5% of the real deviations, while 39% of
    successful edits move a side-chain bond more than 0.10 A off its real mean
    -- 0.10 A being the decoder's own 99th percentile on unedited output. So
    the worst per-residue bond and angle deviation against a reference learned
    from real structures is measured here too, and it is the quantity the
    strict hit rate is built on.
    """
    c, am = dec["coords_ang"][k], dec["atom_mask"][k]
    bad, tot = knob.sidechain_bond_outliers(c, am, resname, i)
    out = dict(
        identity_ok=bool(dec["aatype"][k][i] == aa_i),
        clashes=clash_count(c, am, i),
        adj_clashes=knob.adjacent_clashes(c, am, i),
        cacb=knob.cacb_length(c, am, i),
        bond_bad=bad, bond_tot=tot,
        min_nb=knob.min_neighbour_dist(c, am, i),
        bb_shift=backbone_shift(base_coords, c, i),
    )
    wb, wa = (knob.geometry_violation(geom, c, am, resname, i)
              if geom else (np.nan, np.nan))
    out.update(worst_bond=wb, worst_angle=wa)
    return out


def run_residue(kb, rows, meta, z0, ca_nm, i, resname, aa_i, rot_src, dirs,
                rng, ca_ang, doses=DOSES, geom=None) -> None:
    """Every available transition for residue i, direction and random arms."""
    targets = [k for k in dirs if k[0] == resname and k[1] == rot_src]
    if not targets:
        return
    resnames = meta["resnames"]
    for key in targets:
        d, sd = dirs[key]
        rnd = knob.rand_unit(rng)
        for arm, vec in (("direction", d), ("random", rnd)):
            dec, _ = kb.decode_doses(z0, ca_nm, i, vec, sd, doses)
            base = dec["coords_ang"][0]
            for k, dose in enumerate(doses):
                c, am = dec["coords_ang"][k], dec["atom_mask"][k]
                # Scored on BOTH the original and the decoded residue type.
                # Scoring only on the original silently auto-fails any edit
                # that changed the identity -- the old type's chi1 atoms are
                # simply not there, so chi1 is NaN and the row reads as a
                # miss. That hits the random arms (21-33% of their rows) and
                # essentially never the fitted one, so it flattered every
                # contrast in this file until it was fixed.
                sc = knob.score_chi1(c, am, dec["aatype"][k], resnames, i,
                                     key[2])
                m = measure(dec, k, i, resname, aa_i, base, geom)
                m.pop("identity_ok", None)      # score_chi1 reports it
                rows.append(dict(
                    **meta["tags"], resi=int(i), aa3=resname,
                    transition=f"{key[1]}->{key[2]}", target=key[2],
                    arm=arm, dose=float(dose), **sc,
                    chi1_new=sc["chi1_dec"],
                    new_state=sc["state_dec"],
                    # source state travels with the row so the CONDITIONAL
                    # rate -- did it reach the intended bin GIVEN that it left
                    # the source bin -- can be computed downstream. That is
                    # the sharper statistic: the unconditional null mostly
                    # measures "a random direction does not move chi1 at all".
                    src_state=rot_src,
                    well_dist=knob.rotamer_well_distance(float(sc["chi1_dec"])),
                    crowd=meta["crowd"][i], **m))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", type=Path, default=Path("results/knob_samples.npz"))
    ap.add_argument("--train", type=Path, default=Path("results/canonicalised.parquet"))
    ap.add_argument("--ckpt", type=Path, default=Path("checkpoints/AE1_ucond_512.ckpt"))
    ap.add_argument("--structures", type=Path, default=Path("data/structures"))
    ap.add_argument("--per-sample", type=int, default=12,
                    help="residues examined per generated protein")
    ap.add_argument("--real-proteins", type=int, default=120)
    ap.add_argument("--per-real", type=int, default=8)
    ap.add_argument("--skip", type=int, default=400,
                    help="structures to skip -- the first ones fitted the "
                         "directions, and reusing them would leak")
    ap.add_argument("--plddt-min", type=float, default=70.0)
    ap.add_argument("--frames", nargs="+", default=["canon", "raw"])
    ap.add_argument("--max-samples", type=int, default=0,
                    help="0 = use the whole bank")
    ap.add_argument("--only", default="both", choices=["both", "gen", "real"],
                    help="measure one population only, so the generated and "
                         "real halves can run as separate processes -- they "
                         "share no state, and the real half does not need the "
                         "sample bank to exist yet")
    ap.add_argument("--parquet", type=Path, default=None,
                    help="where to write the measurements; defaults to "
                         "results/knob_chi1.parquet. Set it when running "
                         "halves separately, then report with "
                         "scripts/knob_report.py")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--geom-ref", type=Path,
                    default=Path("results/sidechain_geometry.npy"),
                    help="covalent reference learned from real structures; "
                         "built and cached on first use")
    ap.add_argument("--geom-proteins", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    train = pd.read_parquet(args.train)
    geom = load_or_build_geometry(args.geom_ref, args.structures,
                                  args.geom_proteins)
    dirs_can = knob.fit_chi1_directions(train, knob.CAN)
    dirs_raw = knob.fit_chi1_directions(train, knob.RAW)
    print(f"directions fitted on {train.pid.nunique()} proteins "
          f"({len(train):,} residues): {len(dirs_can)} canonical, "
          f"{len(dirs_raw)} raw", flush=True)

    ae = Autoencoder(str(args.ckpt))
    kb = knob.Knob(ae)
    rng = np.random.default_rng(args.seed)
    rows: list[dict] = []
    t0 = time.time()

    # --------------------------------------------------------------- generated
    bank = (knob.load_bank(args.bank)
            if args.bank.exists() and args.only in ("both", "gen") else [])
    if args.max_samples:
        bank = bank[: args.max_samples]
    print(f"\n=== generated: {len(bank)} LD1 samples, "
          f"{sum(s['L'] for s in bank):,} residues ===", flush=True)

    for n, s in enumerate(bank, 1):
        aa, L = s["aa"], s["L"]
        resnames = np.array([AA3[int(a)] for a in aa], dtype=object)
        M = atom37_mask(aa)
        X = s["X"]
        ca_ang = X[:, 1, :]
        chi0 = chi_angles(X, M, resnames)
        rot0 = rotamer_state(chi0[:, 0])
        crowd = np.array([knob.crowding(ca_ang, i) for i in range(L)])
        # LD1's own latent, and the AE's re-encoding of the same structure
        z_ld1 = s["z"]
        z_ae = kb.encode(X, M, aa)
        ca_nm = s["ca"] - s["ca"].mean(0)

        cand = [i for i in range(L)
                if any((resnames[i], rot0[i], t) in dirs_can for t in "mtp")]
        if not cand:
            continue
        pick = rng.permutation(cand)[: args.per_sample]
        for i in pick:
            i = int(i)
            meta_raw = dict(tags=dict(population="gen", sample=s["tag"], L=L),
                            crowd=crowd, resnames=resnames)
            if "raw" in args.frames:
                for lat, z0 in (("ld1", z_ld1), ("ae", z_ae)):
                    m = dict(meta_raw)
                    m["tags"] = dict(m["tags"], frame="raw", latent=lat)
                    run_residue(kb, rows, m, z0, ca_nm, i, resnames[i],
                                int(aa[i]), rot0[i], dirs_raw, rng, ca_ang,
                                geom=geom)
            if "canon" in args.frames:
                zc, cac, Xr = kb.canonical_view(X, M, aa, i)
                m = dict(tags=dict(population="gen", sample=s["tag"], L=L,
                                   frame="canon", latent="ae"),
                         crowd=crowd, resnames=resnames)
                run_residue(kb, rows, m, zc, cac, i, resnames[i], int(aa[i]),
                            rot0[i], dirs_can, rng, Xr[:, 1, :], geom=geom)
        if n % 5 == 0:
            print(f"  {n}/{len(bank)} samples, {len(rows):,} measurements, "
                  f"{time.time() - t0:.0f}s", flush=True)

    # -------------------------------------------------------------------- real
    paths = ([] if args.only == "gen" else
             sorted(args.structures.glob("*.pdb"))[
                 args.skip: args.skip + 4 * args.real_proteins])
    train_pids = set(train.pid)
    print(f"\n=== real: up to {args.real_proteins} held-out structures ===",
          flush=True)
    used = 0
    for path in paths:
        if used >= args.real_proteins:
            break
        if path.stem in train_pids:
            continue
        st = load_atom37(path)
        if not 40 <= len(st["resname"]) <= 320:
            continue
        aa = np.array([AA_INDEX[r] for r in st["resname"]])
        X, M = np.nan_to_num(st["coords"]), st["mask"]
        resnames = np.asarray(st["resname"], dtype=object)
        L = len(aa)
        chi0 = chi_angles(X, M, resnames)
        rot0 = rotamer_state(chi0[:, 0])
        ca_ang = X[:, 1, :]
        crowd = np.array([knob.crowding(ca_ang, i) for i in range(L)])
        cand = [i for i in range(L)
                if M[i, :3].all() and st["plddt"][i] >= args.plddt_min
                and any((resnames[i], rot0[i], t) in dirs_can for t in "mtp")]
        if not cand:
            continue
        used += 1
        z_raw = kb.encode(X, M, aa, st["resseq"])
        ca_nm = X[:, 1, :] * 0.1
        ca_nm = ca_nm - ca_nm.mean(0)
        for i in rng.permutation(cand)[: args.per_real]:
            i = int(i)
            if "raw" in args.frames:
                m = dict(tags=dict(population="real", sample=path.stem, L=L,
                                   frame="raw", latent="ae"),
                         crowd=crowd, resnames=resnames)
                run_residue(kb, rows, m, z_raw, ca_nm, i, resnames[i],
                            int(aa[i]), rot0[i], dirs_raw, rng, ca_ang,
                                geom=geom)
            if "canon" in args.frames:
                zc, cac, Xr = kb.canonical_view(X, M, aa, i, st["resseq"])
                m = dict(tags=dict(population="real", sample=path.stem, L=L,
                                   frame="canon", latent="ae"),
                         crowd=crowd, resnames=resnames)
                run_residue(kb, rows, m, zc, cac, i, resnames[i], int(aa[i]),
                            rot0[i], dirs_can, rng, Xr[:, 1, :], geom=geom)
        if used % 20 == 0:
            print(f"  {used}/{args.real_proteins} proteins, {len(rows):,} "
                  f"measurements, {time.time() - t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    df["hit"] = df.new_state == df.target
    df["clash"] = df.clashes > 0
    args.out.mkdir(parents=True, exist_ok=True)
    out_pq = args.parquet or (args.out / "knob_chi1.parquet")
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_pq, index=False)
    print(f"wrote {out_pq}")

    n_res = df.groupby(["population", "sample", "resi"]).ngroups
    print(f"\n{len(df):,} measurements | {n_res:,} residues | "
          f"{df.groupby(['population','sample']).ngroups} proteins | "
          f"{time.time() - t0:.0f}s")

    summ = (df.groupby(["population", "frame", "latent", "arm", "dose"])
              .agg(n=("hit", "size"), hit=("hit", "mean"),
                   identity=("identity_ok", "mean"), clash=("clash", "mean"),
                   adj=("adj_clashes", "mean"), cacb=("cacb", "mean"),
                   min_nb=("min_nb", "mean"), bb_shift=("bb_shift", "mean"))
              .reset_index())
    summ.to_csv(args.out / "knob_chi1_summary.csv", index=False)
    print("\n=== hit rate by population / frame / latent / arm ===")
    print(summ.round(4).to_string(index=False))

    print("\n=== direction vs random, with z and a bootstrap CI ===")
    out = []
    for keys, g in df.groupby(["population", "frame", "latent", "dose"]):
        a = g[g.arm == "direction"].hit
        b = g[g.arm == "random"].hit
        if len(a) == 0 or len(b) == 0:
            continue
        lo, hi = knob.boot_ci(a.to_numpy(float))
        out.append(dict(population=keys[0], frame=keys[1], latent=keys[2],
                        dose=keys[3], n=len(a), direction=a.mean(),
                        lo=lo, hi=hi, random=b.mean(),
                        z=knob.two_prop_z(a.sum(), len(a), b.sum(), len(b))))
    cmp = pd.DataFrame(out)
    cmp.to_csv(args.out / "knob_chi1_contrast.csv", index=False)
    print(cmp.round(4).to_string(index=False))

    print("\n=== length dependence (generated, canonical, dose 6) ===")
    g6 = df[(df.population == "gen") & (df.frame == "canon") & (df.dose == 6)]
    if len(g6):
        print(g6.groupby(["L", "arm"]).agg(n=("hit", "size"), hit=("hit", "mean"),
                                           identity=("identity_ok", "mean"),
                                           clash=("clash", "mean"))
                 .round(4).to_string())

    print("\n=== crowding (dose 6, canonical) ===")
    d6 = df[(df.dose == 6) & (df.frame == "canon") & (df.arm == "direction")]
    if len(d6):
        d6 = d6.assign(crowded=d6.crowd >= 5)
        print(d6.groupby(["population", "crowded"])
                .agg(n=("hit", "size"), hit=("hit", "mean"),
                     clash=("clash", "mean"), min_nb=("min_nb", "mean"))
                .round(4).to_string())
    print("\nwrote knob_chi1.parquet, knob_chi1_summary.csv, "
          "knob_chi1_contrast.csv")


if __name__ == "__main__":
    main()
