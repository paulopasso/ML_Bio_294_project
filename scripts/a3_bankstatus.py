#!/usr/bin/env python
"""AGENT 3: running count of the two parent banks, for progress reporting.

Counts proteins per (parameterisation, bank, stage, seed) across BOTH npz
files, so the pooled total for each arm is unambiguous. Targets are n=113 per
arm: the 30 already-refolded canonical proteins plus 83 new ones.

    .venv/bin/python scripts/a3_bankstatus.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

RES = Path("results")
TARGET = 113
# eta_z -> (canonical key stems, a3_samples arm prefix)
ARMS = {
    1.0: (["noise_global_1.0", "noise_global_1.0_s1", "noise_global_1.0_s2"],
          "bb0.1_lat1_SCALED"),
    0.1: (["baseline", "baseline_s1", "baseline_s2"],
          "bb0.1_lat0.1_SCALED"),
}


def main() -> None:
    can = np.load(RES / "correction_samples.npz", allow_pickle=True)
    a3 = (np.load(RES / "a3_samples.npz", allow_pickle=True)
          if (RES / "a3_samples.npz").exists() else {"files": []})
    a3files = a3.files if hasattr(a3, "files") else []
    print(f"{'eta_z':>6s} {'canonical':>10s} {'new':>5s} {'TOTAL':>6s} "
          f"{'target':>7s} {'short':>6s}   new seeds")
    for eta, (stems, prefix) in ARMS.items():
        nc = sum(int(can[f"{s}_aa"].shape[0]) for s in stems
                 if f"{s}_aa" in can.files)
        seeds, nn = [], 0
        for k in sorted(a3files):
            if k.startswith(prefix + "|") and k.endswith("|aa"):
                n = int(a3[k].shape[0])
                nn += n
                seeds.append(f"s{k.split('|')[2][1:]}:{n}")
        tot = nc + nn
        print(f"{eta:6.1f} {nc:10d} {nn:5d} {tot:6d} {TARGET:7d} "
              f"{max(TARGET - tot, 0):6d}   {' '.join(seeds) or '-'}")
    # equivalence test, if present
    eq = [k for k in a3files if k.startswith("bb0.1_lat1_EQ8|") and k.endswith("|aa")]
    print(f"\nEQ8 parameterisation test present: {bool(eq)}")


if __name__ == "__main__":
    main()
