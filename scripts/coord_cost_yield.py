#!/usr/bin/env python
"""Cost-normalised usable-design yield -- the brief's four denominators.

Section 4 requires successes measured "per 100 generation attempts, per hour,
per refold", and requires that we "count all rejected candidates, failed
generations, redesign attempts and refolding costs". Reporting a per-sample
rate alone hides that the combination pays for TWO model passes (LD1 generation
plus ProteinMPNN redesign) where the default pays for one.

This is also the one axis where our accounting is ahead of the literature:
Scaffold-Lab's efficiency metric is mean wall-clock seconds per BACKBONE --
cost per sample, not cost per USABLE DESIGN. Nobody reports the latter.

Refold seconds are measured (`a2_designability.seconds`). Generation and MPNN
costs are NOT instrumented anywhere, so the hourly figures below are refold
time only and are therefore a LOWER BOUND on true cost per usable design; the
column is named to say so. Yield per attempt and per refold are exact.
"""
import numpy as np
import pandas as pd

ARM2A2 = {"comb_i0": "mpnn_highnoise", "comb_i1": "mpnn_highnoise",
          "b4_i0": "B4_mpnn", "b4_i1": "B4_mpnn",
          "b0": "B0_default", "high": "highnoise_global_1.0"}
# Model passes per delivered candidate, for honest cost attribution.
PASSES = {"comb_i0": "LD1 + MPNN + FASPR", "comb_i1": "LD1 + MPNN + FASPR",
          "b4_i0": "LD1 + MPNN + FASPR", "b4_i1": "LD1 + MPNN + FASPR",
          "b0": "LD1 only", "high": "LD1 only"}


def main():
    R = pd.read_parquet("results/coord_yield_u3_rows.parquet")
    a2 = pd.read_parquet("results/a2_designability.parquet")
    sec = a2.groupby("arm").seconds.mean().to_dict()

    rows = []
    for arm, g in R.groupby("arm"):
        n_attempt = len(g)          # one LD1 backbone per row (1 seq/backbone here)
        n_refold = len(g)           # one ESMFold call per candidate
        usable = int(g.usable_all.sum())
        s = sec.get(ARM2A2[arm], np.nan)
        refold_h = n_refold * s / 3600.0
        rows.append(dict(
            arm=arm, passes=PASSES[arm],
            attempts=n_attempt, refolds=n_refold, usable=usable,
            per_100_attempts=round(100.0 * usable / n_attempt, 1),
            refolds_per_usable=round(n_refold / usable, 2) if usable else np.inf,
            refold_s_per_usable=round(n_refold * s / usable, 1) if usable else np.inf,
            usable_per_refold_hour=round(usable / refold_h, 2) if refold_h else np.nan,
        ))
    T = pd.DataFrame(rows).sort_values("per_100_attempts", ascending=False)
    print(T.to_string(index=False))
    print("\nNOTE: hourly figures are REFOLD TIME ONLY -> a LOWER BOUND on true")
    print("cost per usable design. LD1 generation and ProteinMPNN are not")
    print("instrumented, and the redesigned arms pay for a second model pass")
    print("that the LD1-only arms do not. Under U3 the combination and B4 are")
    print("TIED on yield, so any cost difference is a NET LOSS for the")
    print("combination. See OVERNIGHT-PROTOCOL.md amendment 25.")
    T.to_parquet("results/coord_cost_yield.parquet", index=False)


if __name__ == "__main__":
    main()
