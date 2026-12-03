#!/usr/bin/env python
"""AGENT 3 / sampling baselines: statistics over `results/a3_noise_sweep.parquet`.

Protein-level bootstrap, 4000 draws, STRATIFIED BY SEED so the matched-seed
design of the protocol is respected (arm X seed 1 is resampled against arm
Y seed 1). Residues are never bootstrapped.

Bonferroni: the corrected alpha is 0.05 / (number of non-baseline arms
compared at that length), printed with every table. Differences vs the
baseline arm are reported at BOTH the nominal 95% level and the corrected
level, and only the corrected one is treated as evidence.

Validity gates V1-V5 exactly as pre-registered in PROTOCOL-benchmark.md
section 6; an arm failing any gate is marked FAIL and its headline metric
does not count.

    .venv/bin/python scripts/a3_analyze.py [--L 128] [--seeds 0] [--baseline bb0.1_lat0.1]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

RES = Path("results")
NDRAW = 4000
# metric -> (higher is better?, label)
METRICS = {
    "p_ge6":              (True,  "P(largest patch >= 6)"),
    "largest_patch":      (True,  "largest patch (residues)"),
    "largest_patch_area": (True,  "largest patch area (A^2)"),
    "exposed_hyd_sasa":   (True,  "exposed hydrophobic SASA (A^2)"),
    "surf_ratio":         (True,  "surf_ratio"),
    "n_patches_ge3":      (True,  "patches >= 3"),
    "chi1_entropy":       (True,  "chi1 rotamer entropy (bits)"),
    "rot_tvd":            (False, "chi1 rotamer TVD vs AFDB"),
    "chi1_well_sd":       (True,  "within-well chi1 sd (deg)"),
    "aa_entropy":         (True,  "composition entropy (bits)"),
}


def strat_boot(df, col, rng, n=NDRAW):
    """Bootstrap the mean of `col`, resampling proteins within each seed."""
    groups = [g[col].to_numpy(float) for _, g in df.groupby("seed")]
    groups = [g[np.isfinite(g)] for g in groups]
    groups = [g for g in groups if len(g)]
    if not groups:
        return np.full(n, np.nan)
    w = np.array([len(g) for g in groups], float)
    w /= w.sum()
    draws = np.empty(n)
    for b in range(n):
        draws[b] = sum(wi * rng.choice(g, len(g), replace=True).mean()
                       for wi, g in zip(w, groups))
    return draws


def gates(g):
    v1 = (3.75 <= g.ca_mean.mean() <= 3.85) and (g.ca_sd.mean() <= 0.10)
    v2 = g.clash.mean() <= 0.10
    v3 = 1.95 <= g.rg.mean() <= 2.45
    v4 = 0.20 <= g.mean_rsa.mean() <= 0.45
    v5 = len(g) >= 24
    ok = [("1", v1), ("2", v2), ("3", v3), ("4", v4), ("5", v5)]
    return (all(v for _, v in ok),
            "PASS" if all(v for _, v in ok)
            else "FAIL" + "".join(n for n, v in ok if not v))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=128)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--baseline", default="bb0.1_lat0.1")
    ap.add_argument("--arms", default=None, help="comma list; default all")
    ap.add_argument("--final", action="store_true",
                    help="label output as FINAL (frozen config, all seeds)")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]

    df = pd.read_parquet(RES / "a3_noise_sweep.parquet")
    df = df[(df.L == a.L) & df.seed.isin(seeds)]
    if a.arms:
        df = df[df.arm.isin(a.arms.split(","))]
    df["p_ge6"] = (df.largest_patch >= 6).astype(float)
    arms = sorted(df.arm.unique(),
                  key=lambda s: (s != a.baseline, df[df.arm == s].bb_noise.iloc[0],
                                 df[df.arm == s].lat_noise.iloc[0], s))
    if a.baseline not in arms:
        raise SystemExit(f"baseline {a.baseline} absent; have {arms}")
    m = len([x for x in arms if x != a.baseline])
    alpha = 0.05 / max(m, 1)
    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)

    tag = "FINAL (frozen config)" if a.final else "EXPLORATORY (tuning)"
    print(f"=== {tag} :: L={a.L}, seeds={seeds}, "
          f"{len(df)} proteins, {len(arms)} arms ===")
    print(f"Bonferroni over {m} non-baseline arms: corrected alpha = "
          f"{alpha:.5f} ({100 * (1 - alpha):.3f}% CI)")
    print("References (section 0): surf_ratio crystal 0.59 / AFDB 0.65; "
          "P(largest>=6) crystal 0.378 / AFDB 0.656\n")

    hdr = (f"{'arm':22s} {'n':>3s} {'P(>=6)':>7s} {'lgst':>5s} {'area':>6s} "
           f"{'expSASA':>8s} {'surfR':>6s} {'chi1H':>6s} {'TVD':>6s} "
           f"{'caMu':>5s} {'caSd':>5s} {'clash':>5s} {'nclsh':>5s} "
           f"{'rg':>4s} {'rsa':>5s}  gates")
    print(hdr)
    print("-" * len(hdr))
    for arm in arms:
        g = df[df.arm == arm]
        _, gt = gates(g)
        print(f"{arm:22s} {len(g):3d} {g.p_ge6.mean():7.3f} "
              f"{g.largest_patch.mean():5.2f} {g.largest_patch_area.mean():6.1f} "
              f"{g.exposed_hyd_sasa.mean():8.1f} {g.surf_ratio.mean():6.3f} "
              f"{g.chi1_entropy.mean():6.3f} {g.rot_tvd.mean():6.3f} "
              f"{g.ca_mean.mean():5.3f} {g.ca_sd.mean():5.3f} "
              f"{g.clash.mean():5.3f} {g.nearclash.mean():5.2f} "
              f"{g.rg.mean():4.2f} {g.mean_rsa.mean():5.3f}  {gt}")

    base = df[df.arm == a.baseline]
    print(f"\n=== differences vs baseline {a.baseline} "
          f"(stratified protein bootstrap, {NDRAW} draws) ===")
    for col, (hib, label) in METRICS.items():
        if df[col].isna().all():
            continue
        print(f"\n--- {label} {'(higher better)' if hib else '(lower better)'} ---")
        rng = np.random.default_rng(0)
        bb = strat_boot(base, col, rng)
        print(f"  {a.baseline:22s} {np.nanmean(base[col]):8.3f}  "
              f"[{np.nanpercentile(bb, 2.5):.3f}, {np.nanpercentile(bb, 97.5):.3f}]")
        for arm in arms:
            if arm == a.baseline:
                continue
            g = df[df.arm == arm]
            rng = np.random.default_rng(0)
            d = strat_boot(g, col, rng) - bb
            n95 = (np.nanpercentile(d, 2.5), np.nanpercentile(d, 97.5))
            nbf = (np.nanpercentile(d, lo_q), np.nanpercentile(d, hi_q))
            sig95 = "*" if (n95[0] > 0 or n95[1] < 0) else " "
            sigbf = "**" if (nbf[0] > 0 or nbf[1] < 0) else "  "
            print(f"  {arm:22s} {np.nanmean(g[col]):8.3f}  "
                  f"d={np.nanmean(d):+.3f} 95%[{n95[0]:+.3f},{n95[1]:+.3f}]{sig95} "
                  f"bonf[{nbf[0]:+.3f},{nbf[1]:+.3f}]{sigbf}")

    print(f"\n=== Fisher exact, P(largest>=6) vs {a.baseline} "
          f"(two-sided; corrected alpha {alpha:.5f}) ===")
    k0, n0 = int(base.p_ge6.sum()), len(base)
    print(f"  {a.baseline:22s} {k0}/{n0}")
    for arm in arms:
        if arm == a.baseline:
            continue
        g = df[df.arm == arm]
        k, n = int(g.p_ge6.sum()), len(g)
        p = fisher_exact([[k, n - k], [k0, n0 - k0]])[1]
        mark = "** BONF-SIG" if p < alpha else ("* nominal" if p < 0.05 else "")
        print(f"  {arm:22s} {k}/{n}  p={p:.4f} {mark}")


if __name__ == "__main__":
    main()
