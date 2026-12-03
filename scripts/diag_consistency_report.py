#!/usr/bin/env python
"""Report on results/diag_consistency.parquet: is latent inconsistency a
defect detector?

Two passes over the same table, because the first one is misleading on its own:

  1. pooled Spearman of the discrepancy against each structural defect, with
     the CI from resampling PROTEINS (residues within a protein are not
     independent);
  2. the SAME correlation computed WITHIN each residue type and pooled by n.
     Both r_J = ||J d|| and bond/angle deviation grow with side-chain size, so
     residue identity alone can manufacture a correlation. Any row whose
     within-type CI covers zero is composition, not signal.

    .venv/bin/python scripts/diag_consistency_report.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

RES = Path("results")


def spear(x, y) -> float:
    if len(x) < 8 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def main() -> None:
    df = pd.read_parquet(RES / "diag_consistency.parquet")
    rng = np.random.default_rng(0)
    print(f"{len(df):,} residues from {df['sample'].nunique()} proteins")
    print(f"mean relative round-trip discrepancy r_rel = {df.r_rel.mean():.3f}")
    print(f"r_J computed on {df.r_J.notna().sum()} residues (Jacobian is "
          f"16 decodes per residue, so it is subsampled)")
    # adjacent_clashes is ~always 0 here, so it carries no variance to
    # correlate against; the pair-level metric in diag_packing2 is the usable
    # clash measure. Recorded rather than silently dropped.
    print(f"adjacent-clash prevalence {(df.clash > 0).mean():.4f} "
          f"-- too rare to correlate, see diag_packing2.py instead\n")

    rows = []
    for xc in ("r", "r_J"):
        for yc in ("clash", "worst_bond", "worst_angle", "well_dist"):
            s = df[[xc, yc, "aa3", "sample"]].dropna()
            if len(s) < 50 or s[yc].nunique() < 3:
                continue
            X, Y, A = (s[xc].to_numpy(float), s[yc].to_numpy(float),
                       s["aa3"].to_numpy())
            codes, _ = pd.factorize(s["sample"])
            groups = [np.flatnonzero(codes == g)
                      for g in range(codes.max() + 1)]

            def within(xx, yy, aa):
                d = pd.DataFrame({"x": xx, "y": yy, "a": aa})
                rr = [(len(g), spear(g.x.to_numpy(), g.y.to_numpy()))
                      for _, g in d.groupby("a")]
                rr = [(n, r) for n, r in rr if np.isfinite(r)]
                if not rr:
                    return np.nan
                n = np.array([q[0] for q in rr])
                v = np.array([q[1] for q in rr])
                return float((v * n).sum() / n.sum())

            pooled, wobs = spear(X, Y), within(X, Y, A)
            pb, wb = [], []
            for _ in range(400):
                idx = np.concatenate([groups[g] for g in rng.integers(
                    0, len(groups), len(groups))])
                pb.append(spear(X[idx], Y[idx]))
                wb.append(within(X[idx], Y[idx], A[idx]))
            plo, phi = np.percentile(pb, [2.5, 97.5])
            wlo, whi = np.nanpercentile(wb, [2.5, 97.5])
            rows.append(dict(
                predictor=xc, defect=yc, n=len(s),
                pooled_rho=pooled, pooled_lo=plo, pooled_hi=phi,
                within_type_rho=wobs, within_lo=wlo, within_hi=whi,
                survives_type_control=bool((wlo > 0) == (whi > 0))))

    out = pd.DataFrame(rows)
    out.to_csv(RES / "diag_consistency_report.csv", index=False)
    print("Spearman rho (CIs resample proteins; 'within' holds residue type fixed)")
    for r in rows:
        v = "SURVIVES" if r["survives_type_control"] else "VANISHES"
        print(f"  {r['predictor']:4s} vs {r['defect']:12s} n={r['n']:>6,}  "
              f"pooled {r['pooled_rho']:+.4f} "
              f"[{r['pooled_lo']:+.4f}, {r['pooled_hi']:+.4f}]   "
              f"within-type {r['within_type_rho']:+.4f} "
              f"[{r['within_lo']:+.4f}, {r['within_hi']:+.4f}]  {v}")
    print("\nwrote results/diag_consistency_report.csv")


if __name__ == "__main__":
    main()
