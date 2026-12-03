#!/usr/bin/env python
"""Joint usable-design yield WITH U3 applied -- the honest headline number.

This supersedes `coord_joint_yield.py`, which reported U1,U2,U4,U5 only and
therefore overstated every arm. U3 is the per-protein geometry gate calibrated
by Agent 6 on 180 NATURAL structures (90 crystal + 90 AFDB), frozen at the
joint 0.5-99.5 percentile setting -- the loosest quantile that holds natural
rejection to 5.00%, fixing the multiple-comparison defect in the 1-99 version
(which rejected 10.56% of real proteins: six conjoined two-sided windows is a
multiple-comparison problem wearing a gate costume).

Applying it collapses the advantage the project was built on:
    comb_i0 20/30 -> 9/30 ; b4_i0 14/30 -> 9/30.
See OVERNIGHT-PROTOCOL.md amendment 25. Nothing here should be read as showing
the combination beats the baseline; it does not.
"""
import json
import numpy as np
import pandas as pd

RES = "results/"
SAP_LO, SAP_HI, K = 0.143, 1.433, 6
# U3 measure -> column in a5_b4.parquet. `rg` there is ALREADY normalised
# (Agent 6 verified it equals a2.gen_rg_norm to 8e-6), so it maps to rg_norm.
U3COL = {"ca_mean_nb": "ca_mean", "ca_sd_nb": "ca_sd", "clash_nosg": "clash",
         "clash30": "clash30", "rg_norm": "rg", "cn_mean_nb": "cn_mean"}


def u3_pass(df, bounds):
    """Per-row U3 boolean plus a per-measure failure tally."""
    ok = pd.Series(True, index=df.index)
    fails = {}
    for meas, b in bounds.items():
        col = U3COL[meas]
        v = df[col]
        good = v <= b["hi"] if b["sided"] == "hi" else (v >= b["lo"]) & (v <= b["hi"])
        fails[meas] = float((~good).mean())
        ok &= good
    return ok, fails


def ci(x, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    bs = [rng.choice(x, len(x), True).mean() for _ in range(n)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    bounds = json.load(open(RES + "a6_u3_bounds.json"))["u3_joint_calibrated"]
    M = pd.read_parquet(RES + "coord_joint_yield_rows.parquet")
    a5 = pd.read_parquet(RES + "a5_b4.parquet")
    a5 = a5[a5.refiner == "faspr"] if "faspr" in set(a5.refiner) else a5

    A5 = {"comb_i0": "comb_i0", "comb_i1": "comb_i1", "b4_i0": "b4_i0",
          "b4_i1": "b4_i1", "b0": "b0", "high": "high"}
    rows, tallies = [], {}
    for arm, a5arm in A5.items():
        g5 = a5[a5.arm == a5arm].reset_index(drop=True)
        gm = M[M.arm == arm].reset_index(drop=True)
        if len(g5) != len(gm):
            raise SystemExit(f"{arm}: {len(g5)} a5 rows vs {len(gm)} yield rows")
        ok3, fails = u3_pass(g5, bounds)
        tallies[arm] = fails
        d = gm.copy()
        d["U3"] = ok3.values
        d["usable_all"] = d.usable_1245.values & ok3.values
        rows.append(d)
    R = pd.concat(rows, ignore_index=True)

    out = []
    for arm, g in R.groupby("arm"):
        lo, hi = ci(g.usable_all.astype(float))
        out.append(dict(arm=arm, n=len(g),
                        usable_1245=int(g.usable_1245.sum()),
                        U3_rate=round(g.U3.mean(), 4),
                        usable_all=int(g.usable_all.sum()),
                        rate=round(g.usable_all.mean(), 4),
                        lo=round(lo, 4), hi=round(hi, 4)))
    T = pd.DataFrame(out).sort_values("rate", ascending=False)
    print(T.to_string(index=False))
    print("\nU3 per-measure failure rate (fraction of rows failing each term):")
    print(pd.DataFrame(tallies).T.round(3).to_string())
    R.to_parquet(RES + "coord_yield_u3_rows.parquet", index=False)
    T.to_parquet(RES + "coord_yield_u3.parquet", index=False)
    print("\nNOTE: the advantage is GONE once U3 applies. See amendment 25.")


if __name__ == "__main__":
    main()
