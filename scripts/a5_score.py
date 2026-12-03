#!/usr/bin/env python
"""Score ANY sample bank or redesign arm with the full physical-quality and
chemical-diversity family. Agent 5's service interface for the overnight run.

Why this exists. Tonight every redesign arm needs the same metrics, reported
the same way, with the same provenance split -- and one specific failure mode
guarded. The B4 artifact overstated `surf_ratio` by 72.6% because a new
residue identity sat on old side-chain coordinates and every SASA-derived
quantity is normalised by a per-type denominator indexed by identity. Selective
sequence repair will reproduce that failure exactly unless the side chains are
rebuilt to match the assigned sequence. So:

* any arm carrying a REDESIGNED SEQUENCE is FASPR-packed before measurement;
* every metric is reported in both families, SASA-based and IDENTITY-FREE
  (virtual-CB burial from N/CA/C, which reads no side-chain atom and so cannot
  move under relabelling);
* H-bonds, salt bridges and buried unsatisfied polars accompany every
  diversity number, per amendment 17a -- `proj_at_late` passes every current
  gate while being partially unfolded at H-bonds -62%, and until there is a
  `clash30` floor the H-bond count is the only thing separating that artifact
  from a real structure.

Usage:
    a5_score.py --npz results/a4_samples.npz --out results/a5_a4arms.parquet
    a5_score.py --npz results/a4_repair.npz --seqs results/a4_repair_seqs.parquet \
                --out results/a5_repair.parquet
    a5_score.py --report results/a5_repair.parquet

A bank key is `<arm>_s<seed>_X` with `<arm>_s<seed>_aa` beside it (Agent 4's
convention) or `<arm>|L<len>|s<seed>|X` (Agent 3's). Both are read.
`--seqs` takes a parquet with columns (arm, seed, index, seq) and, if present,
`protected` -- a position list that is verified residue by residue.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import a5_b4 as B4                                           # noqa: E402
import a5_sap as SAP                                         # noqa: E402
from laprot.constants import AA_INDEX, THREE_TO_ONE          # noqa: E402
from laprot.encoder import _add_paths                        # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc             # noqa: E402

RES = HERE.parent / "results"
ONE_TO_THREE = {v: k for k, v in THREE_TO_ONE.items()}
KSWEEP = B4.KSWEEP
NDRAW = 4000


def read_bank(path):
    """(arm, seed) -> (X, aa) for either naming convention."""
    d = dict(np.load(path, allow_pickle=True))
    out = {}
    for k in d:
        if k.endswith("_X") and f"{k[:-2]}_aa" in d:
            stem = k[:-2]
            arm, _, s = stem.rpartition("_s")
            if not s.isdigit():
                continue
            out[(arm, int(s))] = (d[k].astype(float),
                                  np.clip(d[f"{stem}_aa"], 0, 20))
        elif k.endswith("|X") and f"{k[:-2]}|aa" in d:
            arm, L, s = k[:-2].split("|")
            out[(f"{arm}_{L}", int(s[1:]))] = (
                d[k].astype(float), np.clip(d[f"{k[:-2]}|aa"], 0, 20))
    return out


def seq_to_aa(seq):
    return np.array([AA_INDEX[ONE_TO_THREE[c]] for c in seq])


def score(npz, seqs, out_path, nbr_cut, parents=None, limit=None):
    geom = np.load(RES / "sidechain_geometry.npy", allow_pickle=True).item()
    sapref = SAP.load_ref()
    bank = read_bank(npz) if npz else {}
    if parents:
        bank.update(read_bank(parents))
    sq = pd.read_parquet(seqs) if seqs else None
    rows, failures = [], []

    for (arm, seed), (X, aa) in sorted(bank.items()):
        n = len(aa) if limit is None else min(limit, len(aa))
        for i in range(n):
            protein = f"{arm}_s{seed}_{i}"
            am = rc.restype_atom37_mask[aa[i]].astype(bool)

            # (a) the parent itself, unredesigned and unrepacked
            r = B4.row_for(X[i], am, aa[i], arm, protein, "none",
                           nbr_cut, geom, sapref)
            if r:
                rows.append(r)
            else:
                failures.append((arm, seed, i, "none", "metric failure"))

            # (b) the parent FASPR-packed -- the control that separates the
            #     repacker's own effect from any sequence change
            Y, amy, _ = B4.A5.run_faspr(X[i], am, aa[i], f"sc_{protein}")
            if Y is not None:
                r = B4.row_for(Y, amy, aa[i], arm, protein, "faspr",
                               nbr_cut, geom, sapref)
                if r:
                    rows.append(r)
            else:
                failures.append((arm, seed, i, "faspr", "FASPR failed"))

            # (c) any redesigned sequence for this parent, FASPR-packed
            if sq is None:
                continue
            sel = sq[(sq.arm.astype(str) == arm) & (sq.seed == seed)
                     & (sq["index"] == i)]
            for _, row in sel.iterrows():
                seq = str(row.seq)
                if len(seq) != len(aa[i]):
                    failures.append((arm, seed, i, "redesign",
                                     f"length {len(seq)} != {len(aa[i])}"))
                    continue
                aa_m = seq_to_aa(seq)
                am_m = rc.restype_atom37_mask[aa_m].astype(bool)
                sub = str(row.get("sub_arm", row.get("mpnn_i", "0")))
                tag = f"{arm}__{sub}"
                Z, amz, aaz = SAP.faspr_with_seq(
                    X[i], am_m, aa_m, seq, f"rd_{protein}_{sub}")
                if Z is None:
                    failures.append((arm, seed, i, sub, "FASPR failed"))
                    continue
                # verify the packed coordinates carry the redesigned sequence
                got = "".join(THREE_TO_ONE[B4.AA3[int(a)]] for a in aaz)
                assert got == seq, f"{tag}: packed sequence mismatch"
                # and that every protected position kept its parent residue
                prot = row.get("protected", None)
                if prot is not None and not isinstance(prot, float):
                    idx = np.asarray(list(prot), dtype=int)
                    par = "".join(THREE_TO_ONE[B4.AA3[int(a)]]
                                  for a in aa[i])
                    bad = [int(j) for j in idx if seq[j] != par[j]]
                    assert not bad, (f"{tag}: protected positions CHANGED "
                                     f"at {bad[:10]}")
                r = B4.row_for(Z, amz, aaz, tag, protein, "faspr",
                               nbr_cut, geom, sapref)
                if r:
                    r["sub_arm"] = sub
                    r["parent"] = arm
                    for c in ("identity_to_ld1", "n_mut", "budget"):
                        if c in row.index:
                            r[c] = row[c]
                    rows.append(r)
        print(f"  {arm} s{seed}: {len(rows)} rows", flush=True)

    df = pd.DataFrame(rows)
    if df.empty:
        print("NO ROWS -- nothing to write")
        return df
    df["armn"] = df.arm + "/" + df.refiner
    df.to_parquet(out_path, index=False)
    print(f"\nwrote {out_path}: {len(df)} rows, "
          f"{df.armn.nunique()} arm/refiner combinations")
    if failures:
        print(f"\n{len(failures)} FAILURES (counted in every denominator):")
        for f in failures[:20]:
            print(f"  {f}")
    return df


# --------------------------------------------------------------------- report
def boot(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return (np.nan,) * 3
    r = np.random.default_rng(0)
    bs = v[r.integers(0, len(v), (NDRAW, len(v)))].mean(axis=1)
    return v.mean(), *np.percentile(bs, [2.5, 97.5])


def report(df, u3=None):
    pd.set_option("display.width", 260)
    arms = sorted(df.armn.unique())
    print("\n" + "=" * 100)
    print("PHYSICAL QUALITY AND CHEMICAL DIVERSITY -- every arm, both metric "
          "families")
    print("=" * 100)
    print("\nPROVENANCE (protocol amendment 18):")
    print("  IDENTITY-FREE, cannot move when residues are relabelled:")
    print("    surf_ratio_free, largest_patch_free, n_patches_ge3_free,")
    print("    nbr_* , rg, ca_mean, ca_sd, cn_* .  Virtual CB is built from")
    print("    N/CA/C only and reads no side-chain atom.")
    print("  REPACKING-DEPENDENT, valid only because FASPR rebuilt the side")
    print("  chains to match the assigned sequence:")
    print("    surf_ratio, largest_patch, n_patches_ge3, exposed_hyd_sasa,")
    print("    mean_rsa, sap_*, hb_per_res, sb_per_res, unsat_*, clash,")
    print("    clash30.")

    print("\n--- 1. diversity, BOTH families side by side ---")
    print(f"{'arm':30s} {'n':>3s} {'surf_r':>7s} {'surf_r_FREE':>11s} "
          f"{'patch':>6s} {'patch_FREE':>10s} {'SAPmax':>7s} {'hydFrac':>8s}")
    for a in arms:
        g = df[df.armn == a]
        print(f"{a:30s} {len(g):3d} {g.surf_ratio.mean():7.3f} "
              f"{g.surf_ratio_free.mean():11.3f} {g.largest_patch.mean():6.2f} "
              f"{g.largest_patch_free.mean():10.2f} {g.sap_max.mean():7.3f} "
              f"{g.hyd_frac.mean():8.4f}")

    print("\n--- 2. H-BONDS AND POLAR CHEMISTRY, required beside every "
          "diversity number (amendment 17a) ---")
    print("    proj_at_late passes every current gate at H-bonds -62% while")
    print("    partially unfolded. No diversity claim goes out without this.")
    print(f"{'arm':30s} {'n':>3s} {'H-bond':>8s} {'vs parent':>10s} "
          f"{'saltbr':>8s} {'unsat':>7s} {'clash':>7s} {'clash30':>8s} "
          f"{'C-N':>6s} {'badCN':>6s} {'brk':>4s}")
    for a in arms:
        g = df[df.armn == a]
        par = df[df.armn == f"{g.parent.iloc[0]}/faspr"] if (
            "parent" in g and g.parent.notna().any()) else None
        rel = (f"{100 * (g.hb_per_res.mean() / par.hb_per_res.mean() - 1):+9.1f}%"
               if par is not None and not par.empty else "        --")
        print(f"{a:30s} {len(g):3d} {g.hb_per_res.mean():8.4f} {rel:>10s} "
              f"{g.sb_per_res.mean():8.4f} {g.unsat_per_buried.mean():7.4f} "
              f"{g.clash.mean():7.4f} {g.clash30.mean():8.3f} "
              f"{g.cn_mean.mean():6.3f} {g.cn_bad.mean():6.3f} "
              f"{g.cn_breaks.mean():4.1f}")

    print("\n--- 3. k = 3..10 SWEEP plus the continuous mean (protocol 9f), "
          "both families ---")
    for col, lab in (("largest_patch", "SASA-based"),
                     ("largest_patch_free", "IDENTITY-FREE (U4 uses k=6)")):
        print(f"\n    {lab}")
        print(f"    {'arm':30s} {'mean':>6s}  "
              + "  ".join(f"k={k}" for k in KSWEEP))
        for a in arms:
            g = df[df.armn == a]
            ks = "  ".join(f"{int((g[col] >= k).sum()):2d}/{len(g)}"
                           for k in KSWEEP)
            print(f"    {a:30s} {g[col].mean():6.2f}  {ks}")

    print("\n--- 4. U4 and U5, the two frozen criteria this agent owns ---")
    print("    U4 identity-free largest patch >= 6 ; U5 SAP_max in "
          "[0.143, 1.433]")
    print(f"{'arm':30s} {'n':>3s} {'U4':>9s} {'U5':>9s} {'U4 and U5':>10s}")
    for a in arms:
        g = df[df.armn == a]
        u4 = g.largest_patch_free >= 6
        u5 = g.sap_max.between(0.143, 1.433)
        print(f"{a:30s} {len(g):3d} {f'{int(u4.sum())}/{len(g)}':>9s} "
              f"{f'{int(u5.sum())}/{len(g)}':>9s} "
              f"{f'{int((u4 & u5).sum())}/{len(g)}':>10s}")

    print("\n--- 5. Rg-ADJUSTED RESIDUAL (compactness confound, amendment 5) ---")
    try:
        from scipy.stats import theilslopes
        dp = pd.read_parquet(RES / "a5_proteins.parquet")
        nat = dp[(dp.refiner == "none")
                 & dp.source.isin(("crystal", "afdb"))]
        sl, ic, slo, shi = theilslopes(nat.largest_patch, nat.rg)
        print(f"    natural trend largest_patch = {sl:.2f}*Rg/L^0.38 {ic:+.2f}"
              f"  slope 95% CI [{slo:.2f}, {shi:.2f}]")
        print(f"    {'arm':30s} {'Rg':>6s} {'patch':>6s} {'exp@Rg':>7s} "
              f"{'excess':>7s} {'95% CI':>18s}")
        for a in arms:
            g = df[df.armn == a]
            ex = (g.largest_patch - (sl * g.rg + ic)).to_numpy(float)
            m, lo, hi = boot(ex)
            print(f"    {a:30s} {g.rg.mean():6.3f} "
                  f"{g.largest_patch.mean():6.2f} "
                  f"{(sl * g.rg + ic).mean():7.2f} {m:+7.2f} "
                  f"{f'[{lo:+.2f}, {hi:+.2f}]':>18s}")
    except Exception as e:                                # noqa: BLE001
        print(f"    (skipped: {e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz")
    ap.add_argument("--parents", help="extra bank holding the parent arms")
    ap.add_argument("--seqs")
    ap.add_argument("--out", default=str(RES / "a5_scored.parquet"))
    ap.add_argument("--report")
    ap.add_argument("--cut", type=int, default=17,
                    help="virtual-CB neighbour cutoff; 17 is the value "
                         "calibrated on 30 crystals in a5_b4.py")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    if a.report:
        report(pd.read_parquet(a.report))
        return
    df = score(a.npz, a.seqs, a.out, a.cut, a.parents, a.limit)
    if not df.empty:
        report(df)


if __name__ == "__main__":
    main()
