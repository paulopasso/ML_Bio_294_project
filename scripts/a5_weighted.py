#!/usr/bin/env python
"""Amendment 25: the sensitivity analysis, the weighted replacement, and the
reconciliation with Agent 6.

WHAT BROKE. `largest_patch_free` selected residues with `hyd & (nb <= cut)`.
The burial term is identity-free; the SELECTION reads the sequence. So the
metric is immune to REPACKING -- verified bit-identically, and that stands --
and was never immune to RELABELLING, which is what MPNN does to 62% of
residues. Under the 9-residue set ALA scores a full unit while carrying 0.23
of PHE's hydrophobicity, and MPNN loads high-noise backbones with 14.3% ALA
against 7.8% in crystals, so swapping polars for alanine raises the count
without raising exposed hydrophobicity.

WHY THE STRICT SET IS NOT THE ANSWER EITHER. Agent 6 raised the honest
complication against its own argument: crystals carry 22.8% ALA in their own
largest patch. A metric that scores real proteins' patches as mostly-nothing
is not obviously better than one that over-counts them.

THE FIX: weight by measured hydrophobicity instead of selecting on a
hand-picked set, and keep separate the two quantities the old metric conflated:
  (a) HOW MUCH exposed hydrophobicity there is -- selection purely geometric,
      identity enters only as a weight, no residue set and no threshold;
  (b) WHETHER IT IS CONTIGUOUS -- needs a selection, so the threshold is
      explicit and swept rather than buried in a residue list.
Units are Phe-equivalents (Black & Mould, Gly = 0, rescaled so PHE = 1), so
magnitudes stay comparable to the old counts. This is the same scale SAP uses,
which is very likely why SAP behaved sensibly all along while the count did not.

THE VALIDATION THAT DECIDES WHETHER THE FIX WORKS. A metric of hydrophobic
patch quality must not rank a randomly permuted sequence above a deposited
crystal. The old one did, badly (16.42 vs 11.10). That is the acid test here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
sys.path.insert(0, str(HERE))

NDRAW = 4000
ARMS = [("b0/faspr", "B0 default"), ("b4_i0/faspr", "B4 MPNN i0"),
        ("b4_i1/faspr", "B4 MPNN i1"), ("high/faspr", "B1 noise"),
        ("comb_i0/faspr", "combination i0"), ("comb_i1/faspr", "combination i1"),
        ("crystal/none", "crystal"), ("afdb/none", "AFDB")]
NULLS = [("shuf_mpnn/faspr", "MPNN comp, SHUFFLED"),
         ("shuf_ld1/faspr", "LD1 comp, shuffled"),
         ("comp_nat/faspr", "natural comp, random")]


def ci(v, w, rng):
    v, w = np.asarray(v, float), np.asarray(w, float)
    if not len(v) or not len(w):
        return np.nan, np.nan, np.nan
    bs = (v[rng.integers(0, len(v), (NDRAW, len(v)))].mean(1)
          - w[rng.integers(0, len(w), (NDRAW, len(w)))].mean(1))
    return v.mean() - w.mean(), *np.percentile(bs, [2.5, 97.5])


def get(df, nul, arm):
    g = df[df.armn == arm]
    if g.empty and nul is not None:
        g = nul[nul.armn == arm]
    return g


def main():
    df = pd.read_parquet(RES / "a5_b4.parquet")
    try:
        nul = pd.read_parquet(RES / "a5_null.parquet")
    except FileNotFoundError:
        nul = None
    need = ["wexp_per_res", "wsurf_ratio", "wpatch_0p2", "largest_patch_h6"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        print(f"a5_b4.parquet lacks {miss}; run `a5_b4.py --rebuild` first")
        return
    rng = np.random.default_rng(0)
    rows = ARMS + ([("--nulls--", "")] + NULLS if nul is not None else [])

    # ------------------------------------------------- 1. the sensitivity
    print("=" * 100)
    print("1. SENSITIVITY OF THE HEADLINE TO THE HYDROPHOBIC SET "
          "(amendment 25 requires all three, not just the strict one)")
    print("=" * 100)
    print(f"\n{'arm':22s} {'ALA%':>6s} {'HYD9':>7s} {'HYD6':>7s} "
          f"{'wpatch':>7s} {'wexp/res':>9s} {'wsurf_r':>8s} {'SAPmax':>7s}")
    print(f"{'':22s} {'':>6s} {'(old)':>7s} {'(strict)':>7s} "
          f"{'(Phe-eq)':>7s} {'(Phe-eq)':>9s}")
    for arm, lab in rows:
        if arm == "--nulls--":
            print("-" * 86)
            continue
        g = get(df, nul, arm)
        if g.empty:
            continue
        print(f"{lab:22s} {100 * g.ala_frac.mean():6.1f} "
              f"{g.largest_patch_free.mean():7.2f} "
              f"{g.largest_patch_h6.mean():7.2f} "
              f"{g.wpatch_0p2.mean():7.2f} {g.wexp_per_res.mean():9.4f} "
              f"{g.wsurf_ratio.mean():8.3f} {g.sap_max.mean():7.3f}")

    # ------------------------------- 2. the acid test: does it beat random?
    print("\n" + "=" * 100)
    print("2. THE ACID TEST. A metric of hydrophobic-patch quality must not "
          "rank a PERMUTED sequence above a CRYSTAL.")
    print("=" * 100)
    if nul is None:
        print("   (no a5_null.parquet yet)")
    else:
        cr = df[df.armn == "crystal/none"]
        sh = nul[nul.armn == "shuf_mpnn/faspr"]
        print(f"\n{'metric':24s} {'crystal':>9s} {'shuffled':>9s} "
              f"{'shuf - crystal':>16s}  verdict")
        for c, lab in (("largest_patch_free", "HYD9 patch (old)"),
                       ("largest_patch_h6", "HYD6 patch (strict)"),
                       ("wpatch_0p2", "weighted patch"),
                       ("wexp_per_res", "weighted exposed/res"),
                       ("wsurf_ratio", "weighted enrichment"),
                       ("sap_max", "SAP_max")):
            d, lo, hi = ci(sh[c], cr[c], rng)
            bad = d > 0 and lo > 0
            v = ("FAILS: random wins" if bad
                 else ("ok: crystal wins" if d < 0 and hi < 0 else "ns"))
            print(f"{lab:24s} {cr[c].mean():9.3f} {sh[c].mean():9.3f} "
                  f"{d:+8.3f} [{lo:+.2f},{hi:+.2f}]  {v}")

    # ------------------- 3. the contrast the retraction turns on
    print("\n" + "=" * 100)
    print("3. THE RETRACTED CONTRAST under every metric: combination vs B4")
    print("=" * 100)
    print("\n(B4 is MPNN on DEFAULT-noise backbones; the combination is MPNN "
          "on high-noise ones.\n The claim was that the combination beats it.)")
    for mi in (0, 1):
        c = df[df.armn == f"comb_i{mi}/faspr"]
        b = df[df.armn == f"b4_i{mi}/faspr"]
        if c.empty or b.empty:
            continue
        print(f"\n  mpnn_i={mi}")
        for col, lab in (("largest_patch_free", "HYD9 patch (old)"),
                         ("largest_patch_h6", "HYD6 patch (strict)"),
                         ("wpatch_0p2", "weighted patch"),
                         ("wexp_per_res", "weighted exposed/res"),
                         ("wsurf_ratio", "weighted enrichment"),
                         ("sap_max", "SAP_max")):
            d, lo, hi = ci(c[col], b[col], rng)
            s = "SIG" if not (lo <= 0 <= hi) else "ns "
            print(f"    {lab:24s} {d:+8.3f} [{lo:+.3f}, {hi:+.3f}] {s}")

    # --------------- 4. reconciliation with Agent 6
    print("\n" + "=" * 100)
    print("4. RECONCILING MY 'BEST ON DISTANCE-FROM-NATURAL' WITH AGENT 6'S "
          "'FURTHEST FROM NATURAL'")
    print("=" * 100)
    print("""
Both are distance-from-natural claims pointing opposite ways. They measure
different things AND mine has a defect, which is the part that settles it.

  surf_ratio_free = hyd[exposed].mean() / hyd.mean()

It is a RATIO, and its DENOMINATOR is the overall hydrophobic fraction -- the
very quantity the ALA loading inflates. So the metric can report "natural-like
enrichment" purely because the base rate it divides by has risen. Decomposing
it below separates the conditional propensity from the absolute level.""")
    crh = df[df.armn == "crystal/none"]
    afh = df[df.armn == "afdb/none"]
    nat_abs = (crh.surf_ratio_free.mean() * crh.hyd_frac.mean()
               + afh.surf_ratio_free.mean() * afh.hyd_frac.mean()) / 2
    nat_sr = (crh.surf_ratio_free.mean() + afh.surf_ratio_free.mean()) / 2
    nat_w = (crh.wsurf_ratio.mean() + afh.wsurf_ratio.mean()) / 2
    print(f"\n{'arm':22s} {'hyd_frac':>9s} {'surf_r_free':>12s} "
          f"{'= abs expo hyd':>15s} {'|d| ratio':>10s} {'|d| abs':>8s} "
          f"{'|d| wsurf':>10s}")
    for arm, lab in ARMS:
        g = df[df.armn == arm]
        if g.empty:
            continue
        sr, hf = g.surf_ratio_free.mean(), g.hyd_frac.mean()
        print(f"{lab:22s} {hf:9.4f} {sr:12.3f} {sr * hf:15.4f} "
              f"{abs(sr - nat_sr):10.3f} {abs(sr * hf - nat_abs):8.4f} "
              f"{abs(g.wsurf_ratio.mean() - nat_w):10.3f}")
    print(f"\n  natural: surf_ratio_free {nat_sr:.3f}, absolute exposed "
          f"hydrophobic fraction {nat_abs:.4f}, weighted enrichment {nat_w:.3f}")
    print("""
  READ THE THREE DISTANCE COLUMNS. If the combination's rank changes between
  them, my "best of everything" was an artifact of the normalising denominator
  and Agent 6's residual is the quantity that belongs in the write-up, because
  it is in residue units and is not divided by anything that moves.""")

    # --------------- 5. what the gain is worth in physical units
    print("\n" + "=" * 100)
    print("5. THE SUMMARY SENTENCE, CHECKED: what is a unit of the old metric "
          "actually worth?")
    print("=" * 100)
    for mi in (0, 1):
        c = df[df.armn == f"comb_i{mi}/faspr"]
        b = df[df.armn == f"b4_i{mi}/faspr"]
        if c.empty or b.empty:
            continue
        d9 = c.largest_patch_free.mean() - b.largest_patch_free.mean()
        d6 = c.largest_patch_h6.mean() - b.largest_patch_h6.mean()
        dw = c.wpatch_0p2.mean() - b.wpatch_0p2.mean()
        print(f"  mpnn_i={mi}: HYD9 {d9:+.3f} residues -> HYD6 {d6:+.3f} "
              f"strong residues -> weighted {dw:+.3f} Phe-equivalents")
    print("\n  A gain that shrinks by an order of magnitude when the units are")
    print("  made physical was never a physical gain.")


if __name__ == "__main__":
    main()
