#!/usr/bin/env python
"""AGENT 3 / sampling baselines: statistics over `results/a3_noise_sweep.parquet`.

Protein-level bootstrap, 4000 draws, STRATIFIED BY SEED so the matched-seed
design of the protocol is respected. Residues are never bootstrapped.

Three corrections from the coordinator's audit are built in:

  * **Threshold-free metrics are primary.** The headline patch metric is the
    MEAN largest-patch size, plus a sweep of P(largest >= k) for k = 3..10.
    A single thresholded proportion at k=6 is reported only as one column of
    that sweep, never on its own, because k=6 is the weakest point of the
    effect and fails the corrected alpha.
  * **Each arm is compared against its own MATCHED one-knob control**, not
    only against B0. For an arm (bb, lat) the matched controls are
    (0.1, lat) -- isolating the backbone knob -- and (bb, 0.1) -- isolating
    the latent knob. Comparing a two-knob arm against the shipped default
    conflates both knobs and inflates significance.
  * **Banks are never mixed by accident.** `--bank` selects one of
    `correction_samples` (canonical, protocol amendment 9a) or `a3_samples`
    (this agent's sweep). Rows carry `bank` and `stage` and the table names
    them. A comma list is accepted ONLY for the one sanctioned cross-bank
    pair -- canonical B0 against the frozen B1 regenerated on the canonical
    footing -- because B1 cannot live in another agent's npz. That pair is
    matched on seeds (0/1/2), n (10), L (128) and nsteps (400); only the file
    differs. Any such call prints a loud banner naming what is being crossed.

Validity gates V1-V5 as pre-registered, plus **V6** (peptide bond C-N mean in
[1.30, 1.36] A with >= 95% within 0.1 A of 1.329 A).

    .venv/bin/python scripts/a3_analyze.py --L 128 --seeds 0 --bank a3_samples
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

RES = Path("results")
NDRAW = 4000
KS = range(3, 11)
METRICS = {
    "largest_patch":      (True,  "MEAN largest patch, residues (PRIMARY, threshold-free)"),
    "largest_patch_area": (True,  "MEAN largest patch area, A^2 (aggregation proxy)"),
    "exposed_hyd_sasa":   (True,  "exposed hydrophobic SASA, A^2"),
    "surf_ratio":         (True,  "surf_ratio"),
    "n_patches_ge3":      (True,  "patches >= 3"),
    "chi1_entropy":       (True,  "chi1 rotamer entropy, bits"),
    "rot_tvd":            (False, "chi1 rotamer TVD vs AFDB"),
    "chi1_well_sd":       (True,  "within-well chi1 sd, deg"),
    "aa_entropy":         (True,  "composition entropy, bits"),
    "p_ge6":              (True,  "P(largest >= 6)  [secondary, thresholded]"),
}


def strat_boot(df, col, rng, n=NDRAW):
    groups = [g[col].to_numpy(float) for _, g in df.groupby("seed")]
    groups = [g[np.isfinite(g)] for g in groups]
    groups = [g for g in groups if len(g)]
    if not groups:
        return np.full(n, np.nan)
    w = np.array([len(g) for g in groups], float)
    w /= w.sum()
    out = np.empty(n)
    for b in range(n):
        out[b] = sum(wi * rng.choice(g, len(g), replace=True).mean()
                     for wi, g in zip(w, groups))
    return out


def gates(g, require_v5=True):
    v = [("1", (3.75 <= g.ca_mean.mean() <= 3.85) and g.ca_sd.mean() <= 0.10),
         ("2", g.clash.mean() <= 0.10),
         ("3", 1.95 <= g.rg.mean() <= 2.45),
         ("4", 0.20 <= g.mean_rsa.mean() <= 0.45),
         ("6", (1.30 <= g.pep_mean.mean() <= 1.36)
               and g.pep_frac_ok.mean() >= 0.95)]
    if require_v5:
        v.append(("5", len(g) >= 24))
    bad = "".join(n for n, ok in v if not ok)
    return (not bad), ("PASS" if not bad else "FAIL" + bad)


def diff(g, base, col, alpha):
    rng = np.random.default_rng(0)
    d = strat_boot(g, col, rng) - strat_boot(base, col, np.random.default_rng(0))
    lo, hi = np.nanpercentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    n95 = np.nanpercentile(d, [2.5, 97.5])
    return np.nanmean(d), n95, (lo, hi), (lo > 0 or hi < 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=128)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--bank", default="a3_samples")
    ap.add_argument("--baseline", default="bb0.1_lat0.1")
    ap.add_argument("--arms", default=None)
    ap.add_argument("--stage", default=None,
                    help="comma list of stages to keep (exploratory, "
                         "canonical, final). Without it every stage for the "
                         "selected banks is kept, which can silently pool an "
                         "arm's canonical and exploratory proteins -- so the "
                         "final B0/B1 report always passes it explicitly.")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]

    df = pd.read_parquet(RES / "a3_noise_sweep.parquet")
    banks = a.bank.split(",")
    df = df[(df.L == a.L) & df.seed.isin(seeds) & df.bank.isin(banks)]
    if len(banks) > 1:
        print("!" * 78)
        print("CROSS-BANK COMPARISON -- sanctioned only for canonical B0 vs the")
        print("frozen B1 at canonical footing. Matched on seeds, n, L and nsteps;")
        print("the npz file differs because B1 cannot be written into another")
        print(f"agent's bank. Banks crossed: {banks}")
        print("!" * 78)
    if a.stage:
        df = df[df.stage.isin(a.stage.split(","))]
    if a.arms:
        df = df[df.arm.isin(a.arms.split(","))]
    if not len(df):
        raise SystemExit(f"no rows for bank={a.bank} L={a.L} seeds={seeds}")
    df = df.copy()
    df["p_ge6"] = (df.largest_patch >= 6).astype(float)
    key = {arm: (g.bb_noise.iloc[0], g.lat_noise.iloc[0])
           for arm, g in df.groupby("arm")}
    arms = sorted(df.arm.unique(), key=lambda s: (s != a.baseline, key[s]))
    m = len(arms) - 1
    alpha = 0.05 / max(m, 1)

    stage = df.stage.unique()
    print(f"=== {'FINAL (frozen config)' if a.final else 'EXPLORATORY (tuning)'}"
          f" :: bank={a.bank} stage={sorted(stage)} L={a.L} seeds={seeds} "
          f"{len(df)} proteins {len(arms)} arms ===")
    print(f"Bonferroni over {m} non-baseline arms: corrected alpha = "
          f"{alpha:.5f} ({100 * (1 - alpha):.3f}% CI)")
    print("References: largest patch crystal 5.46 / AFDB 9.20 residues; area "
          "crystal 436 / AFDB 847 A^2; surf_ratio crystal 0.59 / AFDB 0.65; "
          "chi1 entropy crystal 1.448 / AFDB 1.373 bits\n")

    hdr = (f"{'arm':20s} {'n':>3s} {'lgst':>5s} {'area':>6s} {'expSASA':>8s} "
           f"{'surfR':>6s} {'chi1H':>6s} {'TVD':>6s} {'P>=6':>5s} "
           f"{'caMu':>5s} {'caSd':>5s} {'clash':>5s} {'rg':>4s} {'rsa':>5s} "
           f"{'pepMu':>5s} {'pepOK':>5s}  gates")
    print(hdr)
    print("-" * len(hdr))
    for arm in arms:
        g = df[df.arm == arm]
        print(f"{arm:20s} {len(g):3d} {g.largest_patch.mean():5.2f} "
              f"{g.largest_patch_area.mean():6.1f} {g.exposed_hyd_sasa.mean():8.1f} "
              f"{g.surf_ratio.mean():6.3f} {g.chi1_entropy.mean():6.3f} "
              f"{g.rot_tvd.mean():6.3f} {g.p_ge6.mean():5.3f} "
              f"{g.ca_mean.mean():5.3f} {g.ca_sd.mean():5.3f} "
              f"{g.clash.mean():5.3f} {g.rg.mean():4.2f} {g.mean_rsa.mean():5.3f} "
              f"{g.pep_mean.mean():5.3f} {g.pep_frac_ok.mean():5.3f}"
              f"  {gates(g, require_v5=a.final)[1]}")

    print("\n=== THRESHOLD-FREE patch sweep: P(largest >= k), k = 3..10 ===")
    print(f"{'arm':20s} " + " ".join(f"k={k:<4d}" for k in KS))
    for arm in arms:
        g = df[df.arm == arm]
        print(f"{arm:20s} " + " ".join(
            f"{(g.largest_patch >= k).mean():<6.3f}" for k in KS))
    print("\n  (crystal P(>=6) 0.378, AFDB 0.656, for the k=6 column only)")

    base = df[df.arm == a.baseline]
    print(f"\n=== vs shipped default {a.baseline} "
          f"(stratified protein bootstrap, {NDRAW} draws) ===")
    for col, (hib, label) in METRICS.items():
        if df[col].isna().all():
            continue
        print(f"\n--- {label} {'[up]' if hib else '[down]'} ---")
        print(f"  {a.baseline:20s} {np.nanmean(base[col]):8.3f}")
        for arm in arms:
            if arm == a.baseline:
                continue
            g = df[df.arm == arm]
            d, n95, bf, sig = diff(g, base, col, alpha)
            print(f"  {arm:20s} {np.nanmean(g[col]):8.3f}  d={d:+.3f} "
                  f"95%[{n95[0]:+.3f},{n95[1]:+.3f}]"
                  f"{'*' if (n95[0] > 0 or n95[1] < 0) else ' '} "
                  f"bonf[{bf[0]:+.3f},{bf[1]:+.3f}]{'**' if sig else '  '}")

    # ---- matched one-knob controls ------------------------------------
    print("\n=== MATCHED one-knob controls (the comparator is the SAME "
          "pipeline with only that knob at default) ===")
    bylat = {v: k for k, v in key.items()}
    for col in ("largest_patch", "surf_ratio", "largest_patch_area"):
        print(f"\n--- {col} ---")
        for arm in arms:
            bb, lat = key[arm]
            for which, ctrl_key in (("latent knob", (bb, 0.1)),
                                    ("backbone knob", (0.1, lat))):
                ctrl = bylat.get(ctrl_key)
                if ctrl is None or ctrl == arm:
                    continue
                g, c = df[df.arm == arm], df[df.arm == ctrl]
                d, n95, bf, sig = diff(g, c, col, alpha)
                print(f"  {arm:18s} {which:14s} vs {ctrl:18s} "
                      f"d={d:+.3f} 95%[{n95[0]:+.3f},{n95[1]:+.3f}]"
                      f"{'*' if (n95[0] > 0 or n95[1] < 0) else ' '} "
                      f"bonf{'**' if sig else '  '}")

    print(f"\n=== Mann-Whitney on largest patch (threshold-free) and Fisher at "
          f"k=6, vs {a.baseline}; corrected alpha {alpha:.5f} ===")
    for arm in arms:
        if arm == a.baseline:
            continue
        g = df[df.arm == arm]
        pu = mannwhitneyu(g.largest_patch, base.largest_patch,
                          alternative="two-sided")[1]
        k, n = int(g.p_ge6.sum()), len(g)
        k0, n0 = int(base.p_ge6.sum()), len(base)
        pf = fisher_exact([[k, n - k], [k0, n0 - k0]])[1]
        print(f"  {arm:20s} MW p={pu:.4f}{' **' if pu < alpha else ''}   "
              f"Fisher k=6 {k}/{n} vs {k0}/{n0} p={pf:.4f}"
              f"{' **' if pf < alpha else ''}")


if __name__ == "__main__":
    main()
