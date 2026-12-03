#!/usr/bin/env python
"""TASK 2: the filtered vs unfiltered split, one of the claim's four clauses.

WHY. La-Proteina's Appendix J.4 and Table 1 both measure **co-designable
(filtered)** samples. Every number of ours is **unfiltered**. The coordinator's
governing claim (protocol amendment 6) names `unfiltered` as load-bearing: drop
it and J.4 and Ovo both have a version of our result. So every headline patch
metric must be reported TWICE -- on the full sample and on the co-designable
subset -- and if the deficit vanishes under filtering, our practical claim
largely collapses, because practitioners filter.

PRE-REGISTERED SUBSET DEFINITION, fixed before Agent 2's column exists so it
cannot be chosen to flatter us:
  co-designable  :=  scTM >= 0.8  AND  scRMSD <= 2.0 A
That is the standard convention and the one La-Proteina uses for its all-atom
co-designability. Two sensitivities are reported beside it and neither is the
headline: scTM >= 0.5 alone, and scRMSD <= 2.0 A alone.

WHAT THIS SCRIPT NEEDS FROM AGENT 2 (`results/a2_designability.parquet`):
  * one row per generated protein
  * a key joinable to our `protein` column, which is "<source>_s<seed>_<i>"
    with source in {low, high, a3_*}, seed in {0,1,2}, i the index within that
    (source, seed) batch -- OR the triple (source|arm, seed, index), which we
    will assemble ourselves
  * columns `scTM` and `scRMSD_aligned` (or `scRMSD`), as in
    `results/a2_validation.parquet`
The join is reported, never assumed: any protein that fails to match is
listed, and the analysis refuses to run if the match rate is under 90%.

THE ASYMMETRY WE MUST NOT HIDE. The crystal and AFDB reference populations
cannot be filtered the same way -- they have no "model's own sequence" to
refold, and their deposited coordinates are the ground truth. So the natural
references are reported once, unfiltered, and the comparison of a filtered LD1
subset against an unfiltered natural population is noted as favouring us
slightly (filtering removes LD1's worst samples but not nature's).

I DO NOT RUN ESMFOLD. Agent 2 is its sole executor (16.26 GB RSS; two
concurrent runs would OOM the machine).

    .venv/bin/python scripts/a5_filtered.py --dry-run   # plumbing + power
    .venv/bin/python scripts/a5_filtered.py             # once the column lands
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

RES = Path("results")
DESIGN = RES / "a2_designability.parquet"
KS = (4, 5, 6, 7, 8)
NDRAW = 4000
rng = np.random.default_rng(0)

# pre-registered, before the column exists
SCTM_CUT, SCRMSD_CUT, SCTM_LOOSE = 0.80, 2.0, 0.50
METRICS = [("largest_patch", "largest exposed hyd patch"),
           ("n_patches_ge3", "patches >= 3"),
           ("surf_ratio", "surf_ratio"),
           ("n_exposed_hyd", "exposed hyd residues"),
           ("exposed_hyd_sasa", "exposed hyd SASA (A^2)"),
           ("sap_max", "SAP max"),
           ("sap_hyd_max", "Hydrophobic SAP max")]


def load_table():
    dp = pd.read_parquet(RES / "a5_proteins.parquet")
    sp = RES / "a5_sap.parquet"
    if sp.exists():
        s = pd.read_parquet(sp)
        keep = [c for c in s.columns
                if c.startswith(("sap_", "cn_")) or c in ("protein", "refiner")]
        dp = dp.merge(s[keep], on=["protein", "refiner"], how="left")
    return dp


def ci(v, n=NDRAW):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return np.nan, np.nan, np.nan
    b = np.array([np.mean(rng.choice(v, len(v), replace=True))
                  for _ in range(n)])
    return v.mean(), *np.percentile(b, [2.5, 97.5])


def ksweep(g):
    return "  ".join(f"{int((g.largest_patch >= k).sum()):2d}/{len(g)}"
                     for k in KS)


def power_analysis(dp) -> None:
    """How much can a patch metric move by SUBSETTING ALONE?

    This is not a result about designability. It is the null the filtered
    comparison has to beat: if drawing m of 30 proteins at random shifts
    P(largest >= 6) as much as the co-designable subset will, the comparison is
    underpowered and we must say so rather than read the shift.
    """
    print("=" * 76)
    print("POWER / NULL: shift from SUBSETTING ALONE (random, not designable)")
    print("=" * 76)
    print("  La-Proteina's own co-designability at eta=0.9 is 11%, and 54% at")
    print("  eta=0.5 (J.4). At n=30 that is 3 and 16 proteins, so the honest")
    print("  question is whether 3-16 proteins can show anything at all.")
    for src in ("low", "high"):
        g = dp[(dp.source == src) & (dp.refiner == "none")]
        if g.empty:
            continue
        v = g.largest_patch.to_numpy(float)
        print(f"\n  {src}/none  full n={len(v)}  mean {v.mean():.3f}  "
              f"P(>=6) {int((v >= 6).sum())}/{len(v)}")
        print(f"    {'subset':>8s} {'mean largest patch 95% range':>32s}"
              f" {'P(>=6) 95% range':>22s}")
        for m in (3, 8, 16, 24):
            if m > len(v):
                continue
            mm = np.array([np.mean(rng.choice(v, m, replace=False))
                           for _ in range(NDRAW)])
            pp = np.array([np.mean(rng.choice(v, m, replace=False) >= 6)
                           for _ in range(NDRAW)])
            print(f"    {m:8d} {mm.mean():8.3f} "
                  f"[{np.percentile(mm, 2.5):.3f}, "
                  f"{np.percentile(mm, 97.5):.3f}]"
                  f"        {pp.mean():.3f} "
                  f"[{np.percentile(pp, 2.5):.3f}, "
                  f"{np.percentile(pp, 97.5):.3f}]")
    print("\n  Read this before reading any filtered number: a subset of 3")
    print("  cannot distinguish our deficit from its absence, so if the")
    print("  co-designable fraction at high noise is that small, the filtered")
    print("  comparison is UNINFORMATIVE and must be reported as such, not as")
    print("  evidence that the deficit survives OR vanishes.")

    # One conclusion is available WITHOUT Agent 2's column, by arithmetic.
    g = dp[(dp.source == "low") & (dp.refiner == "none")]
    if not g.empty:
        k6 = int((g.largest_patch >= 6).sum())
        print("\n  " + "-" * 72)
        print("  ONE RESULT THAT NEEDS NO DESIGNABILITY COLUMN AT ALL:")
        print(f"  default-noise LD1 has P(largest >= 6) = {k6}/{len(g)}. Every")
        print("  subset of a set with zero successes also has zero successes,")
        print("  so **the patch deficit cannot vanish under co-designability")
        print("  filtering** -- not for any threshold, not for any subset")
        print("  size. Filtering removes samples; it cannot create patches.")
        print("  So the clause `unfiltered` is safe for the DEFICIT. What")
        print("  filtering can still change, and what we must therefore")
        print("  actually measure, is:")
        print("    (i)  the mean largest patch, which is a continuous metric")
        print("         and does move under subsetting;")
        print("    (ii) whether the high-noise RECOVERY survives filtering --")
        print("         co-designability falls steeply with noise (J.4: 90% ->")
        print("         54% -> 11%), so the recovered patches may live")
        print("         disproportionately in the samples filtering discards.")
        print("         That is the real risk to our practical claim, and it")
        print("         is the opposite of the risk the amendment anticipated.")


def describe_need(dp) -> None:
    print("=" * 76)
    print(f"{DESIGN} DOES NOT EXIST YET -- dry run")
    print("=" * 76)
    print("\nOur side is ready. Proteins awaiting a designability column:")
    g = (dp[dp.refiner == "none"].groupby("source")
         .agg(n=("protein", "nunique"), L=("L", "first")))
    print(g.to_string())
    print("\nOur join key `protein` looks like:")
    for s in sorted(dp.source.unique()):
        ex = dp[dp.source == s].protein.iloc[0]
        print(f"  {s:30s} e.g. {ex}")
    print("\nColumns needed: a joinable key plus `scTM` and `scRMSD_aligned`.")
    print("Pre-registered subset: scTM >= 0.80 AND scRMSD <= 2.0 A.")
    print("\nNOTE for the coordinator: per amendment 5c, B2 == B1 on")
    print("designability, so Agent 2 need only refold the `none` rows. Every")
    print("refiner row inherits its source's designability exactly (max CA")
    print("displacement 5e-4 A), and this script propagates it that way.\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--design", type=Path, default=DESIGN)
    args = ap.parse_args()

    dp = load_table()
    power_analysis(dp)

    if not args.design.exists() or args.dry_run:
        describe_need(dp)
        return

    dz = pd.read_parquet(args.design)
    print("\n" + "=" * 76)
    print(f"joining {args.design} ({len(dz)} rows, columns {list(dz.columns)})")
    print("=" * 76)
    key = next((c for c in ("protein", "tag", "sample", "id", "name")
                if c in dz.columns), None)
    tm = next((c for c in ("scTM", "sctm", "tm") if c in dz.columns), None)
    rm = next((c for c in ("scRMSD_aligned", "scRMSD", "rmsd_aligned")
               if c in dz.columns), None)
    if key is None or tm is None:
        raise SystemExit(f"cannot find a key / scTM column in {list(dz.columns)}"
                         f" -- update the detection list after reading"
                         f" Agent 2's schema")
    dz = dz.rename(columns={key: "protein", tm: "scTM"}
                   | ({rm: "scRMSD"} if rm else {}))
    cols = ["protein", "scTM"] + (["scRMSD"] if rm else [])
    base = dp[dp.refiner == "none"][["protein", "source", "seed"]]
    m = base.merge(dz[cols], on="protein", how="left")
    rate = float(m.scTM.notna().mean())
    print(f"  match rate {rate:.1%} ({int(m.scTM.notna().sum())}/{len(m)})")
    if rate < 0.90:
        miss = m[m.scTM.isna()].protein.tolist()[:20]
        raise SystemExit(f"match rate below 90% -- unmatched e.g. {miss}. "
                         f"Fix the key mapping before reading any number.")

    # designability is a property of the SOURCE sample, inherited by every
    # refiner row of that protein (amendment 5c: repacking cannot change it)
    dp = dp.merge(m[["protein", "scTM"] + (["scRMSD"] if rm else [])],
                  on="protein", how="left")
    subsets = {"full": lambda d: d.scTM.notna() | d.scTM.isna()}
    if rm:
        subsets["codesignable"] = lambda d: ((d.scTM >= SCTM_CUT)
                                             & (d.scRMSD <= SCRMSD_CUT))
        subsets["scRMSD<=2 only"] = lambda d: d.scRMSD <= SCRMSD_CUT
    subsets[f"scTM>={SCTM_LOOSE} only"] = lambda d: d.scTM >= SCTM_LOOSE
    subsets[f"scTM>={SCTM_CUT} only"] = lambda d: d.scTM >= SCTM_CUT

    rows = []
    print("\n" + "=" * 76)
    print("PATCH AND AGGREGATION METRICS, UNFILTERED vs CO-DESIGNABLE")
    print("(every headline metric twice, per protocol amendment 6)")
    print("=" * 76)
    for src in [s for s in ("low", "high") if s in set(dp.source)]:
        for ref in ("none", "faspr"):
            g0 = dp[(dp.source == src) & (dp.refiner == ref)]
            if g0.empty:
                continue
            print(f"\n--- {src}/{ref} ---")
            print(f"  {'subset':>18s} {'n':>3s}  "
                  + "  ".join(f"P>={k}" for k in KS)
                  + "   " + "  ".join(f"{lab[:14]:>14s}"
                                      for _, lab in METRICS))
            for name, fn in subsets.items():
                g = g0[fn(g0)]
                if len(g) == 0:
                    print(f"  {name:>18s}   0   (empty subset)")
                    continue
                vals = "  ".join(f"{ci(g[c])[0]:14.3f}" for c, _ in METRICS)
                print(f"  {name:>18s} {len(g):3d}  {ksweep(g)}   {vals}")
                rows.append(dict(source=src, refiner=ref, subset=name,
                                 n=len(g),
                                 **{f"p{k}": float((g.largest_patch >= k).mean())
                                    for k in KS},
                                 **{c: ci(g[c])[0] for c, _ in METRICS}))
    out = pd.DataFrame(rows)
    out.to_parquet(RES / "a5_filtered.parquet", index=False)
    print(f"\nwrote {RES / 'a5_filtered.parquet'}: {len(out)} rows")
    print("\n  THE QUESTION: does the deficit survive filtering? Compare the")
    print("  `full` and `codesignable` rows of low/none against crystal")
    print("  (largest patch 5.53, P(>=6) 11/30) and AFDB (8.67, 24/30).")
    print("  If co-designable low/none still shows ~0 patches >= 6, the")
    print("  deficit is not an artifact of including unusable samples.")
    print("  Read the POWER section above first: a subset of 3 proves nothing.")


if __name__ == "__main__":
    main()
