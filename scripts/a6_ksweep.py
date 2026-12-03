#!/usr/bin/env python
"""AGENT 6 / is P(largest exposed hydrophobic patch >= k) a single-k effect?

Agent 5 found an arm that passes the pre-registered primary test and is an
artifact: it separates from its control ONLY at k=6. The coordinator asks
whether the SAME fragility contaminates the numbers already built on:

  H1  the headline population claim: LD1 0/80 vs crystal 0.378 / AFDB 0.656
  H2  the correction claim: 6/30 at sc_scale_noise = 1.0 vs 0/30 baseline,
      Fisher p = 0.0237

Test, as the coordinator specifies: sweep k = 3..10 on those exact
populations and report the effect at every k, not only at 6. An effect that
exists at one k and vanishes at k-1 and k+1 is a threshold artifact. An effect
that is monotone and present across the whole sweep is not.

H1 is computed from `results/a6_reproduce.parquet`, i.e. from MY OWN
independent patch implementation, not theirs.

    .venv/bin/python scripts/a6_ksweep.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import a6_lib as L  # noqa: E402

RES = Path("results")
KS = range(3, 11)


def main() -> None:
    rows = []

    print("=== H1: the population claim, MY implementation, n=90/90/80 ===")
    d = pd.read_parquet(RES / "a6_reproduce.parquet")
    print(f"{'k':>3s}  {'crystal':>22s} {'AFDB':>22s} {'generated':>22s} "
          f"{'cry/gen':>8s} {'Fisher gen vs cry':>18s}")
    for k in KS:
        cell = {}
        for a in ("experimental", "afdb", "generated"):
            g = d[d.arm == a]
            v = (g.largest_rsa >= k).astype(float).to_numpy()
            m, lo, hi = L.boot_mean(v, seed=7)
            cell[a] = (m, lo, hi, int(v.sum()), len(v))
        kc, nc = cell["experimental"][3], cell["experimental"][4]
        kg, ng = cell["generated"][3], cell["generated"][4]
        p = fisher_exact([[kg, ng - kg], [kc, nc - kc]])[1]
        ratio = cell["experimental"][0] / max(cell["generated"][0], 1e-9)
        print(f"{k:3d}  "
              + " ".join(f"{cell[a][0]:.3f} [{cell[a][1]:.3f},{cell[a][2]:.3f}]"
                         f"{cell[a][3]:3d}/{cell[a][4]:<3d}"
                         for a in ("experimental", "afdb", "generated"))
              + f" {ratio:8.1f}x {p:18.2e}")
        rows.append(dict(claim="H1_population", k=k,
                         crystal=cell["experimental"][0], afdb=cell["afdb"][0],
                         generated=cell["generated"][0], p=p, ratio=ratio))

    print("\n=== H2: the correction claim, 30 per arm, L=128, seeds 0/1/2 ===")
    pw = pd.read_parquet(RES / "correction_power.parquet")
    pw = pw.copy()
    pw["seed"] = np.nan
    for arm, g in pw.groupby("arm", sort=False):
        for j, i in enumerate(g.index.to_numpy()):
            pw.loc[i, "seed"] = j // 10
    base = pw[pw.arm == "baseline"]
    print(f"{'k':>3s} {'baseline':>9s} {'noise1.0':>9s} {'mpnn':>9s} "
          f"{'Fisher noise':>13s} {'Fisher mpnn':>12s} {'vs a=0.025':>11s} "
          f"{'vs a=0.0125':>12s}")
    for k in KS:
        kb = int((base.largest_patch >= k).sum())
        out = [f"{k:3d} {kb:4d}/{len(base):<4d}"]
        res = {}
        for arm in ("noise_global_1.0", "mpnn_redesign"):
            g = pw[pw.arm == arm]
            ka = int((g.largest_patch >= k).sum())
            p = fisher_exact([[ka, len(g) - ka], [kb, len(base) - kb]])[1]
            res[arm] = (ka, len(g), p)
            out.append(f"{ka:4d}/{len(g):<4d}")
        out.append(f"{res['noise_global_1.0'][2]:13.4f}")
        out.append(f"{res['mpnn_redesign'][2]:12.4f}")
        out.append(f"{'PASS' if res['noise_global_1.0'][2] < 0.025 else 'fail':>11s}")
        out.append(f"{'PASS' if res['noise_global_1.0'][2] < 0.0125 else 'fail':>12s}")
        print(" ".join(out))
        rows.append(dict(claim="H2_correction", k=k,
                         baseline=kb / len(base),
                         generated=res["noise_global_1.0"][0] / 30,
                         p=res["noise_global_1.0"][2], ratio=np.nan))

    print("\n=== H2 on the HELD-OUT seeds only (seed 0 chose the arm) ===")
    for k in KS:
        b = base[base.seed > 0]; g = pw[(pw.arm == "noise_global_1.0") & (pw.seed > 0)]
        kb = int((b.largest_patch >= k).sum()); ka = int((g.largest_patch >= k).sum())
        p = fisher_exact([[ka, len(g) - ka], [kb, len(b) - kb]])[1]
        print(f"  k={k}: {ka}/{len(g)} vs {kb}/{len(b)}  p = {p:.4f}")

    print("\n=== continuous metrics, which have no threshold at all ===")
    for nm, g in (("baseline", pw[pw.arm == "baseline"]),
                  ("noise_global_1.0", pw[pw.arm == "noise_global_1.0"]),
                  ("mpnn_redesign", pw[pw.arm == "mpnn_redesign"])):
        m, lo, hi = L.boot_mean(g.largest_patch.to_numpy(float), seed=5)
        s, slo, shi = L.boot_mean(g.surf_ratio.to_numpy(float), seed=5)
        print(f"  {nm:18s} mean largest patch {m:6.3f} [{lo:.3f}, {hi:.3f}]  "
              f"surf_ratio {s:.4f} [{slo:.4f}, {shi:.4f}]")
    bl = pw[pw.arm == "baseline"].largest_patch.to_numpy(float)
    for arm in ("noise_global_1.0", "mpnn_redesign"):
        a = pw[pw.arm == arm].largest_patch.to_numpy(float)
        rg = np.random.default_rng(1)
        bs = np.array([a[rg.integers(0, 30, 30)].mean()
                       - bl[rg.integers(0, 30, 30)].mean() for _ in range(4000)])
        print(f"  delta mean largest patch, {arm:18s} "
              f"{a.mean()-bl.mean():+.3f} "
              f"[{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]")

    print("\n=== population claim on continuous metrics (no threshold) ===")
    for a in ("experimental", "afdb", "generated"):
        g = d[d.arm == a]
        m, lo, hi = L.boot_mean(g.largest_rsa.to_numpy(float), seed=5)
        n3, l3, h3 = L.boot_mean(g.nge3_rsa.to_numpy(float), seed=5)
        print(f"  {a:13s} mean largest patch {m:6.3f} [{lo:.3f}, {hi:.3f}]   "
              f"patches>=3 {n3:.3f} [{l3:.3f}, {h3:.3f}]")

    pd.DataFrame(rows).to_parquet(RES / "a6_ksweep.parquet", index=False)
    print(f"\nwrote {RES / 'a6_ksweep.parquet'}")


if __name__ == "__main__":
    main()
