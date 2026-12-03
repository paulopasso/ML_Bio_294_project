#!/usr/bin/env python
"""The missing control: plain ProteinMPNN on the REFOLDED joint frontier.

Brief 9 reported plain MPNN as a GAP, because its chemistry existed only on
FASPR-repacked design backbones. It is now measured on ESMFold predictions,
so the comparison the project has been avoiding can finally be made.

WHY IT WAS MISSING. `a5_refold_chem.seq_for` dispatched on
`arm.startswith("mpnn_")`. That is true of `mpnn_highnoise` and
`mpnn_etaz1.5` and FALSE of `B4_mpnn`, whose name ends with the prefix. The
arm fell through to the own-sequence branch, found no bank, and all 120
proteins were rejected as "sequence not recoverable" -- silently, as zero
rows rather than an error. Fixed to dispatch on presence in the sequence
table.

TWO THINGS HELD FIXED SO THIS IS NOT AN UNMATCHED COMPARISON:

1. DRAW COUNT. B4_mpnn now has 4 MPNN draws per backbone; `mpnn_highnoise`
   has 4 and the own-sequence arms have 1. Taking the best of 4 for one arm
   and a single draw for another is best-of-N dressed as a method win, so
   the PRIMARY contrast uses mpnn_i == 0 only, one draw per backbone, one
   refold per sample. Best-of-4 is reported SEPARATELY and carries its own
   4x refolding cost in the per-hour column.
2. METRIC. `apolar_pr` is not stored in a5_refold_chem, so it is recomputed
   as hpatch_total / L -- the identical definition used in a5_canonical.py:143,
   verified to agree there to max|delta| = 0.000e+00 on the arms present in
   both tables.

Seeds 0-2 only, because that is where B4 ran. Every comparison below is
restricted to those three seeds for every arm, and the per-seed breakdown is
printed as a matter of format, not on request.
"""
from __future__ import annotations

import re
import sys

import numpy as np
import pandas as pd

RES = "results/"
THR = 28.0            # the natural anchor, frozen in brief 9 before this ran
SEEDS = [0, 1, 2]


def load():
    d = pd.read_parquet(RES + "a2_designability.parquet")
    d["usable"] = ((d.scTM_indexed >= 0.8) & (d.plddt_mean >= 70)).astype(int)
    d = d.rename(columns={"index": "idx"})[
        ["arm", "seed", "idx", "mpnn_i", "usable", "seconds"]]
    # own-sequence arms (B0, highnoise) carry mpnn_i as NaN, redesigned arms
    # carry 0..3. A NaN never equals -1, so merging without this fill drops
    # B0 and the knob from the join SILENTLY -- they simply vanish from the
    # output table rather than raising.
    d["mpnn_i"] = d.mpnn_i.fillna(-1).astype(int)

    # --- plain MPNN, from the newly produced refold chemistry -------------
    b = pd.read_parquet(RES + "a5_refold_chem.parquet")
    b = b[b.refiner == "esmfold"].copy()
    b["apolar_pr"] = b.hpatch_total / b.L
    pr = b.protein.str.extract(r"_s(\d+)_(\d+)_m(\d+)$")
    b["seed"], b["idx"], b["mpnn_i"] = (pr[0].astype(int), pr[1].astype(int),
                                        pr[2].astype(int))
    b = b[["arm", "seed", "idx", "mpnn_i", "apolar_pr"]]

    # --- the arms already on the frontier ---------------------------------
    c = pd.read_parquet(RES + "a5_canonical.parquet")
    c = c[c.refiner == "refold"].copy()
    c = c.sort_values("run").drop_duplicates(["arm", "seed", "tag"], keep="last")
    c["idx"] = c.tag.str.extract(r"s\d+_(\d+)").astype(int)
    c["mpnn_i"] = np.where(c.arm.isin(["mpnn_highnoise", "rep_hyd6"]), 0, -1)
    c["mpnn_i"] = c.mpnn_i.astype(int)
    c = c[["arm", "seed", "idx", "mpnn_i", "apolar_pr"]]

    chem = pd.concat([b, c], ignore_index=True)
    j = chem.merge(d, on=["arm", "seed", "idx", "mpnn_i"], how="inner")
    return j[j.seed.isin(SEEDS)].copy()


def main():
    j = load()
    print("rows per arm (seeds 0-2, draw 0 where applicable):")
    prim = j[(j.mpnn_i <= 0)]
    for a, g in prim.groupby("arm"):
        print(f"   {a:22s} n={len(g):3d}  seeds={sorted(g.seed.unique())}")

    print(f"\n{'='*76}\nJOINT YIELD, refolded, apolar_pr >= {THR}, "
          f"ONE draw per backbone, seeds 0-2\n{'='*76}")
    print(f"{'arm':22s} {'n':>4} {'usable':>6} {'joint':>6} {'joint/100':>10} "
          f"{'chem|usable':>12} {'joint/h':>8}")
    rows = {}
    for a, g in prim.groupby("arm"):
        ok = g.apolar_pr.values >= THR
        u = g.usable.values == 1
        kj, ku = int((u & ok).sum()), int(u.sum())
        secs = float(g.seconds.sum())
        rows[a] = (len(g), ku, kj)
        print(f"{a:22s} {len(g):4d} {ku:6d} {kj:6d} {100*kj/len(g):10.1f} "
              f"{(kj/ku if ku else np.nan):12.3f} "
              f"{kj/(secs/3600) if secs else np.nan:8.2f}")

    print("\nper-seed joint counts out of 10:")
    for a, g in prim.groupby("arm"):
        r = []
        for s in SEEDS:
            h = g[g.seed == s]
            r.append(f"{int(((h.usable.values==1)&(h.apolar_pr.values>=THR)).sum()):2d}"
                     if len(h) else " -")
        print(f"   {a:22s} " + " ".join(r))

    # ---- best-of-4 for the MPNN arms, with its true cost -----------------
    print(f"\n{'='*76}\nBEST-OF-4 MPNN draws (4x the refolding cost), seeds 0-2"
          f"\n{'='*76}")
    print(f"{'arm':22s} {'backbones':>9} {'joint':>6} {'joint/100':>10} {'joint/h':>8}")
    for a in ("B4_mpnn", "mpnn_highnoise"):
        g = j[j.arm == a]
        if not len(g):
            continue
        g = g.copy()
        g["hit"] = ((g.usable == 1) & (g.apolar_pr >= THR)).astype(int)
        per = g.groupby(["seed", "idx"]).agg(hit=("hit", "max"),
                                             secs=("seconds", "sum"))
        kj, nb = int(per.hit.sum()), len(per)
        tot = float(per.secs.sum())
        print(f"{a:22s} {nb:9d} {kj:6d} {100*kj/nb:10.1f} "
              f"{kj/(tot/3600):8.2f}   (draws used: "
              f"{sorted(g.mpnn_i.unique())})")

    # ---- the direct question: does the knob beat plain MPNN? -------------
    print(f"\n{'='*76}\nPAIRED SEED-LEVEL: knob vs plain MPNN, one draw each"
          f"\n{'='*76}")
    A, B = "highnoise_global_1.0", "B4_mpnn"
    diffs = []
    for s in SEEDS:
        v = []
        for a in (B, A):
            g = prim[(prim.arm == a) & (prim.seed == s)]
            v.append(((g.usable.values == 1) &
                      (g.apolar_pr.values >= THR)).sum() / len(g))
        diffs.append(v[1] - v[0])
        print(f"   seed {s}:  plain MPNN {v[0]:.2f}   knob {v[1]:.2f}   "
              f"diff {v[1]-v[0]:+.2f}")
    diffs = np.array(diffs)
    print(f"   mean paired diff {diffs.mean():+.3f}  "
          f"knob ahead in {int((diffs>0).sum())}/{len(diffs)} seeds")
    print("   n=3 seeds: NO useful power. Reported as a direction, not a test.")


if __name__ == "__main__":
    main()
