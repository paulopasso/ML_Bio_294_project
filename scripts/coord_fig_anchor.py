#!/usr/bin/env python
"""The project's main POSITIVE result: redesign of a low-noise backbone falls
demonstrably short of natural, while the latent-noise knob alone reaches it.

This is the answer to the question the brief called essential -- whether
high-noise generation contributes anything that constrained redesign of
low-noise backbones cannot.

METHOD, and two details that decide the answer:

1. The natural anchor is LENGTH-MATCHED. Exposed apolar area per residue
   correlates with chain length at rho = -0.693 (log-log slope -0.295), so the
   full 269-crystal anchor -- mean L 202 against our L 128 -- is a precisely
   estimated irrelevance. The anchor here is the log-log regression evaluated
   at L = 128: 28.01 [27.32, 28.72].

2. Arm and anchor are bootstrapped JOINTLY. Comparing an arm's point estimate
   against the anchor's interval is the error that produced, and then reversed,
   a demotion earlier tonight. Resampling both propagates the anchor's own
   uncertainty into every deviation.

Read this as a BOUND, not a ranking. Every arm sits at or below natural, so
"closest to natural" collapses into "most exposed hydrophobicity" -- and a
permuted null wins any such monotone reading (see fig5). The claim is only that
the arms below the line are below it.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

L_TARGET, NB, SEED = 128.0, 4000, 0
ROWS = [("ld1_b0", "B0  default La-Proteina", "#4d4d4d"),
        ("mpnn_b0", "B4  redesign of a LOW-NOISE backbone", "#2166ac"),
        ("rep_full", "unprotected redesign of high-noise", "#8c8c8c"),
        ("mpnn_high", "combination  B1 + MPNN", "#1b7837"),
        ("ld1_high", "B1  latent noise $\\eta_z$=1.0  (no redesign)", "#d6604d"),
        ("rep_hyd6", "selective repair", "#9970ab")]


def main():
    a = pd.read_parquet("results/a4_anchor270.parquet")
    d = pd.read_parquet("results/a4_sulfur.parquet")
    M = "per_res_C+S"
    x, y = np.log(a.L.values.astype(float)), np.log(a[M].values.astype(float))
    rng = np.random.default_rng(SEED)
    na = len(a)

    fig, ax = plt.subplots(figsize=(9.4, 5.6))
    out = []
    for k, (arm, lbl, col) in enumerate(ROWS):
        v = (d[d.arm == arm]["area_C+S"].values.astype(float) / L_TARGET)
        nv = len(v)
        bs = np.empty(NB)
        for b in range(NB):           # JOINT: resample arm AND anchor together
            ia = rng.integers(0, na, na)
            s2, i2 = np.polyfit(x[ia], y[ia], 1)
            anch = np.exp(i2 + s2 * np.log(L_TARGET))
            bs[b] = v[rng.integers(0, nv, nv)].mean() - anch
        lo, hi = np.percentile(bs, [2.5, 97.5])
        dev = v.mean() - np.exp(np.polyfit(x, y, 1)[1] +
                                np.polyfit(x, y, 1)[0] * np.log(L_TARGET))
        out.append((arm, lbl, col, dev, lo, hi, nv))

    ys = np.arange(len(out))[::-1]
    for yy, (arm, lbl, col, dev, lo, hi, nv) in zip(ys, out):
        sig = hi < 0
        ax.errorbar(dev, yy, xerr=[[dev - lo], [hi - dev]], fmt="o", ms=12,
                    color=col, ecolor=col, elinewidth=2.1, capsize=5,
                    mec="k", mew=1.1 if sig else 0.7, zorder=5,
                    alpha=1.0 if sig else 0.85)
        ax.text(dev, yy + .30, lbl, ha="center", fontsize=9.4, zorder=6)
        tag = "BELOW NATURAL" if sig else "indistinguishable"
        ax.text(dev, yy - .36, f"{dev:+.2f}  [{lo:+.2f}, {hi:+.2f}]   {tag}",
                ha="center", fontsize=8.3, color=col,
                fontweight="bold" if sig else "normal", zorder=6)

    ax.axvline(0, color="#542788", lw=2.0, zorder=2)
    ax.axvspan(-0.35, 0.35, color="#542788", alpha=.10, zorder=0)
    ax.text(0, len(out) - 0.30, "NATURAL\n(length-matched, L=128)", ha="center",
            fontsize=9.2, color="#542788", fontweight="bold")

    ax.set_yticks([])
    ax.set_ylim(-0.95, len(out) + 0.30)
    ax.set_xlabel("deviation from the length-matched natural anchor  "
                  "(exposed apolar Å² per residue; arm and anchor "
                  "bootstrapped jointly)")
    ax.set_title("PROVISIONAL — measured on the GENERATED backbone.\n"
                 "Redesign of a low-noise backbone falls short of natural; "
                 "the knob alone reaches it.",
                 fontsize=12)
    ax.grid(axis="x", alpha=.22, zorder=0)
    for sp in ("left", "right", "top"):
        ax.spines[sp].set_visible(False)
    ax.text(0.5, -0.30, "A BOUND, NOT A RANKING: every arm sits at or below "
            "natural, so \"closest to natural\" collapses into \"most exposed "
            "hydrophobicity\" —\nand a permuted null wins any such reading "
            "(fig5). Only the arms whose interval excludes zero are claimed.\n"
            "AND SEE AMENDMENT 51: the knob\u2019s patches do NOT survive folding "
            "(largest patch +4.30, sap_max +0.238, both significant), so part of "
            "its position here\nis an artifact of scoring a structure ESMFold does "
            "not reproduce. The redesigned arms are stable under folding; the knob "
            "is not.",
            transform=ax.transAxes, ha="center", fontsize=8.2,
            color="#444444", style="italic")
    fig.subplots_adjust(left=.03, right=.97, top=.86, bottom=.30)
    fig.savefig("figures/fig6_anchor.png", dpi=200)

    print("wrote figures/fig6_anchor.png")
    for arm, lbl, _, dev, lo, hi, nv in out:
        print(f"  {arm:11s} n={nv:3d}  {dev:+.3f} [{lo:+.3f}, {hi:+.3f}]"
              f"{'   BELOW' if hi < 0 else ''}")


if __name__ == "__main__":
    main()
