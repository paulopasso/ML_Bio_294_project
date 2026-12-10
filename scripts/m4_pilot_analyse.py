#!/usr/bin/env python
"""The pre-registered pilot analysis, and the gate decision it implies.

Reads results/m3_motif_success.parquet and answers exactly one question, in
the form PREREG-motif.md fixed before any arm ran:

    does raising eta_z above its default improve the REFOLDED
    motif-scaffolding success rate?

Statistics are the pre-registered ones and nothing else:
  * raw success fraction per (task, arm) with a Clopper-Pearson interval;
  * PAIRED per-task differences between arms, because tasks differ in
    difficulty by an order of magnitude and an unpaired pooled rate is
    dominated by whichever task happens to be easiest;
  * a task-level bootstrap for the pooled difference. No per-sample-only
    bootstrap is reported: amendments 48 and 58 established that it cannot
    see task-level variance, which is how three earlier claims in this
    project acquired tight intervals while being wrong.

Per-task breakdown prints as a matter of FORMAT (amendment 59d), not on
request.

The gate: proceed to the held-out evaluation set only if some arm beats
default with a paired per-task interval excluding zero. Otherwise the eval
set stays untouched and the result is a negative one.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "results" / "m3_motif_success.parquet"
NB, SEED = 4000, 0
PILOT = ["1YCR_AA", "6E6R_AA_SHORT", "4ZYP_AA"]
BASE = "bb0.1_lat0.1"


def cp(k, n):
    from scipy.stats import beta
    if n == 0:
        return np.nan, np.nan, np.nan
    lo = 0.0 if k == 0 else beta.ppf(.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(.975, k + 1, n - k)
    return k / n, lo, hi


def main():
    d = pd.read_parquet(SRC)
    d = d[d.task.isin(PILOT)].copy()
    if d.empty:
        raise SystemExit("no pilot rows in m3_motif_success.parquet yet")

    for metric in ("success_refold", "success_direct"):
        print("=" * 78)
        print(f"{metric}   (primary)" if metric == "success_refold"
              else f"{metric}   (secondary; saturated by construction)")
        print("=" * 78)
        print(f"{'task':18s} {'arm':16s} {'n':>4} {'k':>4} {'rate':>7} "
              f"{'95% CI':>18}")
        for (t, a), g in d.groupby(["task", "arm"]):
            k, n = int(g[metric].sum()), len(g)
            r, lo, hi = cp(k, n)
            print(f"{t:18s} {a:16s} {n:4d} {k:4d} {r:7.3f} "
                  f"  [{lo:.3f}, {hi:.3f}]")
        print()

    arms = sorted(a for a in d.arm.unique() if a != BASE)
    if not arms:
        print("only the default arm is present; nothing to compare yet.")
        return

    print("=" * 78)
    print("PAIRED PER-TASK, refolded success (the pre-registered contrast)")
    print("=" * 78)
    rng = np.random.default_rng(SEED)
    verdicts = {}
    for a in arms:
        diffs, tasks = [], []
        print(f"\narm {a}  vs  {BASE}")
        for t in PILOT:
            gb = d[(d.task == t) & (d.arm == BASE)]
            ga = d[(d.task == t) & (d.arm == a)]
            if gb.empty or ga.empty:
                print(f"   {t:18s} (incomplete)")
                continue
            rb = gb.success_refold.mean()
            ra = ga.success_refold.mean()
            diffs.append(ra - rb)
            tasks.append(t)
            print(f"   {t:18s} base {rb:.3f} ({int(gb.success_refold.sum())}"
                  f"/{len(gb)})   arm {ra:.3f} "
                  f"({int(ga.success_refold.sum())}/{len(ga)})   "
                  f"diff {ra-rb:+.3f}")
        if len(diffs) < 2:
            print("   too few paired tasks to interval")
            continue
        dd = np.array(diffs)
        bs = np.array([rng.choice(dd, len(dd), True).mean()
                       for _ in range(NB)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"   mean paired diff {dd.mean():+.3f}   "
              f"task-level bootstrap [{lo:+.3f}, {hi:+.3f}]   "
              f"positive in {int((dd>0).sum())}/{len(dd)} tasks")
        verdicts[a] = (dd.mean(), lo, hi)

    print("\n" + "=" * 78)
    print("GATE DECISION (PREREG section 6)")
    print("=" * 78)
    passed = [a for a, (m, lo, hi) in verdicts.items() if lo > 0]
    if passed:
        for a in passed:
            m, lo, hi = verdicts[a]
            print(f"  PASS  {a}: +{m:.3f} [{lo:+.3f}, {hi:+.3f}] excludes 0")
        print("  -> proceed to the held-out evaluation set for these arms ONLY.")
    else:
        print("  NO ARM CLEARS THE GATE.")
        for a, (m, lo, hi) in verdicts.items():
            print(f"        {a}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print("  -> the held-out evaluation set stays UNTOUCHED, per the")
        print("     pre-registered stopping rule. Report the negative result;")
        print("     do not manufacture a positive one.")
    print("\nNOTE: 3 pilot tasks means the task-level bootstrap resamples 3")
    print("values. It is reported because it was pre-registered, but it is")
    print("weak by construction and the per-task breakdown above is the")
    print("honest evidence.")


if __name__ == "__main__":
    main()
