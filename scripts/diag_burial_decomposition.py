#!/usr/bin/env python
"""Where does the 7x burial odds ratio come from: the backbone or the sequence?

The odds ratio confounds two things that can be separated with data already
on disk:

  BACKBONE TERM    how many deeply buried sites the fold offers at all. A more
                   compact fold with a sharper core/surface split makes a high
                   odds ratio easier for ANY sequence assignment. Measured by
                   the RSA distribution alone, which carries no sequence
                   information.
  ASSIGNMENT TERM  given the burial profile, how aggressively the model puts
                   hydrophobic residues in the buried sites. Measured by
                   P(hydrophobic | RSA bin), which conditions the backbone out.

The latent-concentration test refuted the idea that over-idealisation lives in
the latent spread (generated latents are ~2% narrower than encodings of the
training distribution, and pre-registered gate G1 failed). The decoder's other
input is the Ca trace, which LD1 also generates, so the backbone term is the
live candidate.

PRE-REGISTERED PREDICTION, before looking:
  if the BACKBONE term dominates, generated RSA should be markedly more
  bimodal / core-heavy than AFDB while P(hydrophobic | RSA bin) tracks AFDB;
  if the ASSIGNMENT term dominates, the RSA distributions should be similar
  while P(hydrophobic | RSA bin) is steeper for generated.
  Both can be true; the point is to apportion them, not to pick one.

COUNTERFACTUAL that apportions them directly: recompute each arm's odds ratio
after transplanting the OTHER arm's assignment curve onto its own burial
profile. The residual that survives both transplants is the interaction.

    .venv/bin/python scripts/diag_burial_decomposition.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RES = Path("results")
HYD = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "CYS"}
BINS = np.array([0.0, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.70, 1.01])
BURIED = 0.25
ARMS = ["experimental", "afdb", "ae_recon", "generated", "repacked"]
rng = np.random.default_rng(0)


def ci(v, n=4000):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    b = np.array([np.mean(rng.choice(v, len(v), replace=True))
                  for _ in range(n)])
    return v.mean(), *np.percentile(b, [2.5, 97.5])


def main() -> None:
    df = pd.concat([pd.read_parquet(RES / "audit_residues.parquet"),
                    pd.read_parquet(RES / "audit_afdb.parquet")],
                   ignore_index=True)
    df = df[np.isfinite(df.rsa)].copy()
    df["hyd"] = df.aa3.isin(HYD)
    df["bin"] = pd.cut(df.rsa, BINS, right=False,
                       labels=[f"{BINS[i]:.2f}-{BINS[i+1]:.2f}"
                               for i in range(len(BINS) - 1)])

    print("=== BACKBONE TERM: the RSA distribution (no sequence involved) ===")
    print(f"{'arm':14s} {'mean':>7s} {'frac<0.05':>10s} {'frac<0.10':>10s} "
          f"{'frac>0.50':>10s} {'bimodality':>11s}")
    for arm in ARMS:
        g = df[df.arm == arm]
        per = g.groupby("tag").rsa
        # bimodality: fraction in the tails vs the middle band
        f05 = g.groupby("tag").apply(lambda h: float((h.rsa < 0.05).mean()))
        f10 = g.groupby("tag").apply(lambda h: float((h.rsa < 0.10).mean()))
        f50 = g.groupby("tag").apply(lambda h: float((h.rsa > 0.50).mean()))
        mid = g.groupby("tag").apply(
            lambda h: float(((h.rsa >= 0.15) & (h.rsa <= 0.35)).mean()))
        bim = (f10.to_numpy() + f50.to_numpy()) / (mid.to_numpy() + 1e-9)
        print(f"  {arm:12s} {per.mean().mean():7.4f} {f05.mean():10.4f} "
              f"{f10.mean():10.4f} {f50.mean():10.4f} {np.mean(bim):11.3f}")

    print("\n=== ASSIGNMENT TERM: P(hydrophobic | RSA bin) ===")
    tab = df.pivot_table(index="bin", columns="arm", values="hyd",
                         aggfunc="mean", observed=True)
    print(tab[ARMS].to_string(float_format=lambda v: f"{v:.4f}"))
    print("\n  n per bin:")
    print(df.pivot_table(index="bin", columns="arm", values="hyd",
                         aggfunc="size", observed=True)[ARMS].to_string())

    print("\n=== COUNTERFACTUAL APPORTIONMENT ===")
    print("  Each arm's odds ratio recomputed with its OWN burial profile but")
    print("  the OTHER arm's assignment curve, and vice versa.")

    def or_from(profile_counts, assign):
        """profile_counts: residues per RSA bin; assign: P(hyd | bin)."""
        a = b = c = d = 0.0
        for bn, n in profile_counts.items():
            p = assign.get(bn)
            if p is None or not np.isfinite(p):
                continue
            buried = float(bn.split("-")[0]) < BURIED
            if buried:
                a += n * p
                c += n * (1 - p)
            else:
                b += n * p
                d += n * (1 - p)
        if min(a, b, c, d) <= 0:
            return np.nan
        return (a * d) / (b * c)

    prof = {arm: df[df.arm == arm].bin.value_counts().to_dict()
            for arm in ARMS}
    asg = {arm: df[df.arm == arm].groupby("bin", observed=True).hyd.mean()
           .to_dict() for arm in ARMS}
    for x in ("experimental", "afdb", "generated"):
        for y in ("experimental", "afdb", "generated"):
            v = or_from(prof[x], asg[y])
            mark = "  <- own" if x == y else ""
            print(f"    burial profile {x:13s} + assignment {y:13s} "
                  f"OR = {v:7.3f}{mark}")

    print("\n  Reading: compare each row-block. If swapping the ASSIGNMENT")
    print("  curve moves the OR to the donor's value, assignment dominates;")
    print("  if swapping the PROFILE does, the backbone dominates.")

    print("\n=== per-protein odds ratio, for reference ===")
    def burial_or(g):
        h, q = g[g.hyd], g[~g.hyd]
        a, b = (h.rsa < BURIED).sum(), (h.rsa >= BURIED).sum()
        c, d = (q.rsa < BURIED).sum(), (q.rsa >= BURIED).sum()
        if min(a, b, c, d) == 0:
            return np.nan
        return float((a * d) / (b * c))
    for arm in ARMS:
        v = np.array([burial_or(g) for _, g in
                      df[df.arm == arm].groupby("tag")])
        m, lo, hi = ci(v)
        print(f"  {arm:14s} {m:7.3f} [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    main()
