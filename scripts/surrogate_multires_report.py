"""Statistics for the shared-frame / spatial-coordination test."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from surrogate_report import boot_paired, tost  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path,
                    default=Path("results/surrogate_multires.csv"))
    ap.add_argument("--margin", type=float, default=0.01)
    a = ap.parse_args()
    d = pd.read_csv(a.csv)
    piv = d.pivot_table(index="seed", columns=["target", "cond"], values="score")
    conds = [c for c in ("none", "ca", "nbr", "nbrshuf", "ca_nbr",
                         "ca_nbrshuf") if ("raw", c) in piv.columns]
    print(f"{piv.shape[0]} seeds, {d.n_train.iloc[0]} train / "
          f"{d.n_test.iloc[0]} test windows (split by protein)\n")

    print("=== held-out score (lower is better; identical architecture per row "
          "across the two spaces) ===")
    for t in ("raw", "can"):
        for c in conds:
            v = piv[(t, c)].to_numpy()
            print(f"  {t:4s} | {c:11s} {v.mean():.4f} +/- {v.std(ddof=1):.4f}")

    print("\n=== PRIMARY: what do NEIGHBOURS add, given Ca geometry? "
          "(within-space) ===")
    dn = {}
    for t in ("raw", "can"):
        x = (piv[(t, "ca")] - piv[(t, "ca_nbr")]).to_numpy()
        dn[t] = x
        m, lo, hi = boot_paired(x)
        _, p = stats.ttest_1samp(x, 0.0)
        print(f"  dNbr({t}) = {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]  p={p:.4f}   "
              f"TOST p(|d|<{a.margin})={tost(x, a.margin):.4f}")

    print("\n=== CONTROL: neighbours from a different window ===")
    for t in ("raw", "can"):
        x = (piv[(t, "ca")] - piv[(t, "ca_nbrshuf")]).to_numpy()
        m, lo, hi = boot_paired(x)
        print(f"  dNbr_shuffled({t}) = {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
    print("  Near zero means any real gain is about WHICH neighbours, not "
          "about extra inputs.")

    # VALIDITY GATE. dNbr is only a measure of coordination if real
    # neighbours beat shuffled ones. If they do not, the conditioning carries
    # no usable signal, every arm is just paying for extra input width, and
    # dNbr(raw) - dNbr(can) is a difference of two OVERFITTING costs that
    # says nothing about spatial coordination. Checked before interpreting,
    # because the difference is comfortably significant either way.
    print("\n=== VALIDITY GATE: do real neighbours beat shuffled ones? ===")
    usable = True
    for t in ("raw", "can"):
        real = (piv[(t, "ca")] - piv[(t, "ca_nbr")]).to_numpy()
        shuf = (piv[(t, "ca")] - piv[(t, "ca_nbrshuf")]).to_numpy()
        gap = real - shuf
        m, lo, hi = boot_paired(gap)
        ok = lo > 0
        usable &= ok
        print(f"  {t}: real - shuffled = {m:+.4f} [{lo:+.4f}, {hi:+.4f}]  "
              f"{'signal' if ok else 'NO SIGNAL'}")
    if dn["raw"].mean() < 0 and dn["can"].mean() < 0:
        print("  Both dNbr are NEGATIVE: neighbours make the model worse, so "
              "the\n  conditioning is a capacity cost, not information.")

    print("\n=== THE TEST: dNbr(raw) - dNbr(can) ===")
    diff = dn["raw"] - dn["can"]
    m, lo, hi = boot_paired(diff)
    _, p = stats.ttest_1samp(diff, 0.0)
    pe = tost(diff, a.margin)
    print(f"  {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]  p={p:.4f}   "
          f"TOST p(|d|<{a.margin})={pe:.4f}")
    if not usable:
        print("  *** NOT INTERPRETABLE. The validity gate failed: real "
              "neighbours do not\n  *** beat shuffled ones, so this number "
              "compares two overfitting costs and\n  *** must NOT be read as "
              "evidence about spatial coordination, in either\n  *** "
              "direction. The coordination hypothesis remains UNTESTED.")
    else:
        print("  > 0  the shared global frame DOES buy neighbour coordination")
        print("  ~ 0  it does not (TOST small => actively equivalent)")

    if "energy" in d.columns:
        eng = d.pivot_table(index="seed", columns=["target", "cond"],
                            values="energy")
        print("\n=== generation quality (energy distance, within-space) ===")
        for t in ("raw", "can"):
            for c in ("ca", "ca_nbr"):
                v = eng[(t, c)].to_numpy()
                print(f"  {t:4s} | {c:7s} {v.mean():.4f} +/- {v.std(ddof=1):.4f}")


if __name__ == "__main__":
    main()
