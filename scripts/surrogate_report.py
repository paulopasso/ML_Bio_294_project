"""Statistics for the surrogate learnability experiment.

The primary statistic is a difference of differences, which is what lets the
two latent spaces be compared at all:

    dR(target) = score(cond=none) - score(cond=R)

i.e. how much a surrogate flow model gains from being told the residue's
backbone frame. This is WITHIN one space, so no cross-space comparison is
needed and the incommensurable-units problem does not arise. Then

    dR(raw) - dR(can)

is the burden that frame entanglement puts on the generator. A frame-free
code gains nothing from R; a frame-entangled one gains a lot.

Reported with a paired bootstrap over seeds, and with TOST, so that
"no difference" can be concluded rather than merely failed to be rejected.

    .venv/bin/python scripts/surrogate_report.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def boot_paired(x: np.ndarray, n_boot: int = 20000, seed: int = 0):
    """Bootstrap CI of the mean of a paired difference."""
    g = np.random.default_rng(seed)
    idx = g.integers(0, len(x), (n_boot, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def tost(x: np.ndarray, margin: float) -> float:
    """Two one-sided tests: p for |mean| < margin (equivalence to zero)."""
    n = len(x)
    se = x.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return 0.0
    t1 = (x.mean() + margin) / se
    t2 = (x.mean() - margin) / se
    return float(max(stats.t.sf(t1, n - 1), stats.t.cdf(t2, n - 1)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path,
                    default=Path("results/surrogate_learnability.csv"))
    ap.add_argument("--margin", type=float, default=0.01,
                    help="equivalence margin on the dimensionless score")
    args = ap.parse_args()

    d = pd.read_csv(args.csv)
    piv = d.pivot_table(index=["seed"], columns=["target", "cond"],
                        values="score")
    stp = d.pivot_table(index=["seed"], columns=["target", "cond"],
                        values="steps_to_95pct")
    n = piv.shape[0]
    print(f"{n} seeds, {d.n_train.iloc[0]} train / {d.n_test.iloc[0]} test "
          f"residues (grouped by protein)\n")

    print("=== held-out score (fraction of the predict-the-mean baseline; "
          "lower is better) ===")
    conds = [c for c in ("none", "R", "Rshuf", "Rbil", "ss", "ssR")
             if (("raw", c) in piv.columns)]
    for tgt in ("raw", "can"):
        for c in conds:
            v = piv[(tgt, c)].to_numpy()
            print(f"  {tgt:4s} | cond={c:4s}   {v.mean():.4f} "
                  f"+/- {v.std(ddof=1):.4f}   steps_to_95pct "
                  f"{stp[(tgt, c)].mean():.0f}")

    if "energy" in d.columns:
        eng = d.pivot_table(index=["seed"], columns=["target", "cond"],
                            values="energy")
        print("\n=== generation quality: energy distance between generated "
              "and held-out samples ===")
        print("  (a proper metric, zero only if the distributions match; "
              "within-space)")
        for tgt in ("raw", "can"):
            for c in conds:
                v = eng[(tgt, c)].to_numpy()
                print(f"  {tgt:4s} | cond={c:4s}   {v.mean():.4f} "
                      f"+/- {v.std(ddof=1):.4f}")
        for tgt in ("raw", "can"):
            x = (eng[(tgt, "none")] - eng[(tgt, "R")]).to_numpy()
            m, lo, hi = boot_paired(x)
            print(f"  gain from R, {tgt}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    print("\n  NOTE on steps_to_95pct: it is measured against EACH run's own "
          "best score,\n  so a smaller number is not 'easier to learn'. The "
          "raw arms plateau early\n  BECAUSE they have less extractable "
          "signal; read it with the score, never alone.")

    print("\n=== PRIMARY: how much does knowing the frame R help? "
          "(within-space, so units cancel) ===")
    dR = {}
    for tgt in ("raw", "can"):
        x = (piv[(tgt, "none")] - piv[(tgt, "R")]).to_numpy()
        dR[tgt] = x
        m, lo, hi = boot_paired(x)
        t, p = stats.ttest_1samp(x, 0.0)
        pe = tost(x, args.margin)
        print(f"  dR({tgt}) = {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]  "
              f"t={t:+.2f} p={p:.4f}   TOST p(|d|<{args.margin})={pe:.4f}")

    if "Rshuf" in conds:
        print("\n=== CONTROL: the same 9 inputs, but other residues' frames ===")
        for tgt in ("raw", "can"):
            x = (piv[(tgt, "none")] - piv[(tgt, "Rshuf")]).to_numpy()
            m, lo, hi = boot_paired(x)
            pe = tost(x, args.margin)
            print(f"  dR_shuffled({tgt}) = {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]  "
                  f"TOST p(|d|<{args.margin})={pe:.4f}")
        print("  Near zero or negative means the real gain is about the FRAME, "
              "not input width.")

    print("\n=== THE HEADLINE: dR(raw) - dR(can) ===")
    diff = dR["raw"] - dR["can"]
    m, lo, hi = boot_paired(diff)
    t, p = stats.ttest_1samp(diff, 0.0)
    pe = tost(diff, args.margin)
    print(f"  {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]  t={t:+.2f} p={p:.4f}   "
          f"TOST p(|d|<{args.margin})={pe:.4f}")
    print("  > 0 means the raw code needs the frame more than the canonical "
          "one does,\n    i.e. frame entanglement is a real burden on the "
          "generator.")

    if "Rbil" in conds:
        print("\n=== COUNTERARGUMENT: is the raw penalty intrinsic, or just "
              "a missing inductive bias? ===")
        print("  Handing the model the x (x) R interaction explicitly is the "
              "fairest\n  possible chance for the raw space: if that closes "
              "the gap, canonicalisation\n  is a convenience, not an "
              "information bottleneck.")
        for tgt in ("raw", "can"):
            x = (piv[(tgt, "R")] - piv[(tgt, "Rbil")]).to_numpy()
            m, lo, hi = boot_paired(x)
            print(f"  {tgt}: bilinear features gain {m:+.4f} "
                  f"[{lo:+.4f}, {hi:+.4f}] over plain R")
        x = (piv[("raw", "Rbil")] - piv[("can", "none")]).to_numpy()
        m, lo, hi = boot_paired(x)
        pe = tost(x, args.margin)
        print(f"  REMAINING GAP score(raw|Rbil) - score(can|none) = {m:+.4f}  "
              f"[{lo:+.4f}, {hi:+.4f}]  TOST p(|d|<{args.margin})={pe:.4f}")

    if "ssR" in conds:
        print("\n=== CONTROL: is R just a proxy for secondary structure "
              "or burial? ===")
        for tgt in ("raw", "can"):
            g_ss = (piv[(tgt, "none")] - piv[(tgt, "ss")]).to_numpy()
            g_r_given_ss = (piv[(tgt, "ss")] - piv[(tgt, "ssR")]).to_numpy()
            m1, l1, h1 = boot_paired(g_ss)
            m2, l2, h2 = boot_paired(g_r_given_ss)
            print(f"  {tgt}: ss3+RSA alone gains {m1:+.4f} [{l1:+.4f}, {h1:+.4f}]"
                  f"   |   R ON TOP of ss3+RSA gains {m2:+.4f} "
                  f"[{l2:+.4f}, {h2:+.4f}]")
        print("  If R still gains given ss3+RSA, it is not acting as their "
              "proxy.")

    print("\n=== SECONDARY (cross-space, interpret with care) ===")
    x = (piv[("raw", "R")] - piv[("can", "none")]).to_numpy()
    m, lo, hi = boot_paired(x)
    print(f"  score(raw|R) - score(can|none) = {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
    print("  These are different target spaces. Whitening equalises scale and "
          "the\n  trivial baseline, but not higher-order structure, so this "
          "is suggestive only.")

    chk = args.csv.with_name(args.csv.stem + "_checks.csv")
    if chk.exists():
        print("\n=== counterargument checks ===")
        print(pd.read_csv(chk).to_string(index=False))


if __name__ == "__main__":
    main()
