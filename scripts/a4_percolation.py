#!/usr/bin/env python
"""AGENT 4: is the patch gain PLACEMENT, or just COUNT plus percolation?

Control 1 showed a uniform shuffle reaches largest_patch_free 17.5 against
crystal's 11.1, so the metric rewards scattering hydrophobics. That raises a
sharper question about the headline arm itself.

Observed, n=30 high-noise parents:

    arm         exposed hydrophobics   largest patch   fraction in largest
    ld1                 21.9                7.67              35%
    mpnn                24.5               10.37              42%
    rand_comp           36.3               17.48              48%

The fraction of all exposed hydrophobics sitting in ONE single-linkage cluster
RISES with their number. That is the signature of percolation: on a fixed
surface, adding nodes merges components. So MPNN raising the count 21.9 ->
24.5 would raise the largest patch even if it placed them at random.

This script separates the two with a CONDITIONAL randomisation that holds
fixed, per protein: the backbone, the identity-free exposed set, and the
NUMBER of exposed hydrophobics. Only their placement is randomised.

    H0: MPNN's largest patch is what you would get by scattering the same
        number of hydrophobics over the same exposed surface.

If MPNN sits at the null median, its patch-metric gain is a count effect and
nothing more. If it sits above, MPNN genuinely clusters them.

    .venv/bin/python scripts/a4_percolation.py
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from a5_b4 import nbr_counts, patches_from                    # noqa: E402

RES = HERE.parent / "results"
NBR_CUT, LINK = 17, 8.0
HYD1 = set("AVLIMFWPC")
KEYS = {0: "noise_global_1.0", 1: "noise_global_1.0_s1",
        2: "noise_global_1.0_s2"}
B0KEYS = {0: "baseline", 1: "baseline_s1", 2: "baseline_s2"}
NDRAW = 400


def largest(cb, sel):
    p = patches_from(cb, sel, link=LINK)
    return p[0] if p else 0


def null_dist(cb, exposed, m, rng, ndraw=NDRAW):
    """Largest patch when m hydrophobics are scattered over the exposed set."""
    idx = np.flatnonzero(exposed)
    out = np.empty(ndraw)
    for k in range(ndraw):
        sel = np.zeros(len(exposed), dtype=bool)
        sel[rng.choice(idx, size=min(m, len(idx)), replace=False)] = True
        out[k] = largest(cb, sel)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--ndraw", type=int, default=NDRAW)
    a = ap.parse_args()

    z = np.load(RES / "correction_samples.npz")
    mp = pd.read_parquet(RES / "a2_mpnn_seqs.parquet")
    rows = []
    for parent, keys, marm, mtagp in (
            ("high", KEYS, "mpnn_highnoise", "mpnn_highnoise"),
            ("b0", B0KEYS, "B4_mpnn", "b4")):
        for seed in (0, 1, 2):
            X_all, aa_all = z[f"{keys[seed]}_X"], z[f"{keys[seed]}_aa"]
            for i in range(min(a.n, len(X_all))):
                X = np.asarray(X_all[i], dtype=np.float64)
                nb, cb = nbr_counts(X)
                exposed = nb <= NBR_CUT
                rng = np.random.default_rng(10_000 + 100 * seed + i)
                r = mp[(mp.arm == marm)
                       & (mp.tag == f"{mtagp}_s{seed}_{i:02d}")
                       & (mp.mpnn_i == 0)]
                if not len(r):
                    continue
                for arm, seq in (("ld1", r.iloc[0].native_seq),
                                 ("mpnn", r.iloc[0].seq)):
                    hyd = np.array([c in HYD1 for c in seq])
                    sel = hyd & exposed
                    m = int(sel.sum())
                    obs = largest(cb, sel)
                    nd = null_dist(cb, exposed, m, rng, a.ndraw)
                    rows.append(dict(
                        parent=parent, arm=arm, seed=seed, index=i,
                        n_exposed_hyd=m, observed=obs,
                        null_mean=float(nd.mean()), null_sd=float(nd.std()),
                        null_p50=float(np.median(nd)),
                        pct=float((nd < obs).mean() + 0.5 * (nd == obs).mean()),
                        z=float((obs - nd.mean()) / nd.std())
                        if nd.std() > 0 else np.nan,
                        frac_in_largest=obs / m if m else np.nan))
            print(f"  {parent} seed {seed}: {len(rows)} rows", flush=True)

    df = pd.DataFrame(rows)
    df.to_parquet(RES / "a4_percolation.parquet", index=False)
    print(f"\nwrote results/a4_percolation.parquet ({len(df)})\n")
    report(df)


def report(df):
    print("=" * 98)
    print("COUNT-MATCHED NULL: same backbone, same exposed set, same NUMBER "
          "of exposed hydrophobics")
    print("=" * 98)
    print(f"{'parent':7s} {'arm':5s} {'n':>3s} {'nExpHyd':>8s} {'observed':>9s} "
          f"{'null mean':>10s} {'null sd':>8s} {'z':>7s} {'pctile':>7s} "
          f"{'frac in largest':>16s}")
    for (par, arm), g in df.groupby(["parent", "arm"], sort=False):
        print(f"{par:7s} {arm:5s} {len(g):3d} {g.n_exposed_hyd.mean():8.2f} "
              f"{g.observed.mean():9.3f} {g.null_mean.mean():10.3f} "
              f"{g.null_sd.mean():8.3f} {g.z.mean():7.3f} "
              f"{100 * g.pct.mean():6.1f}% {g.frac_in_largest.mean():15.3f}")

    print("\n--- Is MPNN's patch gain explained by COUNT alone? ---")
    for par in df.parent.unique():
        d = df[df.parent == par]
        l = d[d.arm == "ld1"]
        m = d[d.arm == "mpnn"]
        print(f"\n  parent = {par}")
        print(f"    observed gain   ld1 {l.observed.mean():6.3f} -> "
              f"mpnn {m.observed.mean():6.3f}  = "
              f"{m.observed.mean() - l.observed.mean():+.3f}")
        print(f"    COUNT-ONLY gain null({l.n_exposed_hyd.mean():.1f}) "
              f"{l.null_mean.mean():6.3f} -> "
              f"null({m.n_exposed_hyd.mean():.1f}) {m.null_mean.mean():6.3f}  = "
              f"{m.null_mean.mean() - l.null_mean.mean():+.3f}")
        expl = ((m.null_mean.mean() - l.null_mean.mean())
                / (m.observed.mean() - l.observed.mean()) * 100
                if m.observed.mean() != l.observed.mean() else np.nan)
        print(f"    => raising the hydrophobic count alone, with RANDOM "
              f"placement, reproduces\n       {expl:.1f}% of MPNN's observed "
              f"patch gain on {par} parents")
        from scipy import stats
        ix = l.set_index(["seed", "index"]).index.intersection(
            m.set_index(["seed", "index"]).index)
        li = l.set_index(["seed", "index"]).loc[ix]
        mi = m.set_index(["seed", "index"]).loc[ix]
        for lab, gg in (("ld1", li), ("mpnn", mi)):
            t = stats.wilcoxon(gg.observed - gg.null_mean)
            print(f"    {lab:5s} observed vs its own count-matched null: "
                  f"mean difference {(gg.observed - gg.null_mean).mean():+.3f}, "
                  f"Wilcoxon p = {t.pvalue:.3g}")


if __name__ == "__main__":
    main()
