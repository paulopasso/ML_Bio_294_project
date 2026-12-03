#!/usr/bin/env python
"""Confounder controls on the coordination statistic.

C_clash conditions on each pair's own geometry and both identities (the 9
alternatives share them) and draws alternatives from each arm's OWN marginals,
so neither the pair's geometry nor the arm's marginal error can drive it
WITHIN a pair. What is still unmatched is the MIX of pairs: generated
proteins contribute more contended pairs than crystals, and the arms differ in
composition and density.

Control: stratify by the pair's CB-CB distance and by how many of the two
residues are large, then reweight every arm to the EXPERIMENTAL stratum
distribution. Protein-level bootstrap throughout.

    .venv/bin/python scripts/diag_coordination_report.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RES = Path("results")
BIG = {"ARG", "LYS", "PHE", "TYR", "TRP", "MET", "GLU", "GLN", "HIS",
       "LEU", "ILE"}
NULL = "exp_independent"


def main() -> None:
    df = pd.read_parquet(RES / "diag_coordination.parquet")
    df = df[df.contended].copy()
    df["nbig"] = df.aa_i.isin(BIG).astype(int) + df.aa_j.isin(BIG).astype(int)
    df["cb_bin"] = pd.cut(df.cb, [0, 5, 6, 7, 8],
                          labels=["<5", "5-6", "6-7", "7-8"]).astype(str)
    arms = ["experimental", "ae_recon", "generated", "repacked", NULL]

    w = df[df.arm == "experimental"].groupby(["cb_bin", "nbig"]).size()
    w = w / w.sum()
    rng = np.random.default_rng(0)

    def weighted_per_protein(g):
        r = g.groupby(["cb_bin", "nbig"]).C_clash.mean()
        c = r.index.intersection(w.index)
        if not len(c):
            return np.nan
        return float((r[c] * w[c]).sum() / w[c].sum())

    print("=== stratum-reweighted C_clash (experimental weights) ===")
    est = {}
    for arm in arms:
        g = df[df.arm == arm]
        per = np.array([weighted_per_protein(x) for _, x in g.groupby("pid")])
        per = per[np.isfinite(per)]
        bs = np.array([np.mean(rng.choice(per, len(per), replace=True))
                       for _ in range(4000)])
        est[arm] = per
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"  {arm:16s} {per.mean():.4f} [{lo:.4f}, {hi:.4f}]  "
              f"({len(per)} proteins)")

    base = est[NULL].mean()
    nat = est["experimental"].mean() - base
    print(f"\n=== coordination above the validated null "
          f"(null = {base:.4f}) ===")
    for arm in ("experimental", "ae_recon", "generated", "repacked"):
        d = est[arm].mean() - base
        print(f"  {arm:16s} {d:+.4f}   {100 * d / nat:5.1f}% of natural")

    print("\n=== unpaired difference vs experimental, protein bootstrap ===")
    for arm in ("ae_recon", "generated", "repacked"):
        a, b = est[arm], est["experimental"]
        bs = np.array([np.mean(rng.choice(a, len(a), replace=True))
                       - np.mean(rng.choice(b, len(b), replace=True))
                       for _ in range(4000)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        v = "differs" if not (lo <= 0 <= hi) else "indistinguishable"
        print(f"  {arm:16s} {bs.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]  {v}")

    # repacked vs generated is PAIRED (same samples), so pair it
    com = sorted(set(df[df.arm == "repacked"].pid)
                 & set(df[df.arm == "generated"].pid))
    pr = np.array([weighted_per_protein(
        df[(df.arm == "repacked") & (df.pid == p)]) for p in com])
    pg = np.array([weighted_per_protein(
        df[(df.arm == "generated") & (df.pid == p)]) for p in com])
    ok = np.isfinite(pr) & np.isfinite(pg)
    d = pr[ok] - pg[ok]
    bs = np.array([np.mean(rng.choice(d, len(d), replace=True))
                   for _ in range(4000)])
    print(f"\n  repacked - generated (PAIRED, {ok.sum()} proteins) "
          f"{d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, "
          f"{np.percentile(bs, 97.5):+.4f}]")

    print("\n=== C_clash by CB-CB distance (reweighted within bin) ===")
    t = df.pivot_table(index="cb_bin", columns="arm", values="C_clash",
                       aggfunc="mean")
    print(t[arms].to_string(float_format=lambda v: f"{v:.4f}"))
    out = pd.DataFrame({a: pd.Series(est[a]) for a in arms})
    out.to_csv(RES / "diag_coordination_report.csv", index=False)
    print("\nwrote results/diag_coordination_report.csv")


if __name__ == "__main__":
    main()
