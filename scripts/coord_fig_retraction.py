#!/usr/bin/env python
"""Figure: the apparent advantage dissolves under successive audits.

This is the honest headline figure. Each panel adds one correction that was
applied AFTER the first result was computed, and the gap between the
combination and the strongest baseline closes to nothing.

  (1) U1,U2,U4,U5           20 vs 14   the number first reported
  (2) + U3 geometry          10 vs 10   gate calibrated on 180 natural structures
  (3) strict hydrophobic set            metric selection reads the sequence;
                                        MPNN loads 14.3% ALA vs crystals' 7.8%

Sources: OVERNIGHT-PROTOCOL.md amendments 24 and 25; Agent 6's audit.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

C_COMB, C_B4, C_NAT = "#1b7837", "#2166ac", "#542788"


def main():
    U = pd.read_parquet("results/coord_yield_u3.parquet").set_index("arm")
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.5))

    # ---- panel 1: yield, before and after U3 ----
    ax = axes[0]
    x = np.arange(2)
    w = 0.36
    before = [U.loc["comb_i0", "usable_1245"], U.loc["b4_i0", "usable_1245"]]
    after = [U.loc["comb_i0", "usable_all"], U.loc["b4_i0", "usable_all"]]
    ax.bar(x - w/2, before, w, label="U1,U2,U4,U5\n(as first reported)",
           color=[C_COMB, C_B4], alpha=.45, edgecolor="k", lw=.8)
    ax.bar(x + w/2, after, w, label="+ U3 geometry\n(calibrated on naturals)",
           color=[C_COMB, C_B4], alpha=.95, edgecolor="k", lw=.8)
    for xi, (b, a) in enumerate(zip(before, after)):
        ax.text(xi - w/2, b + .4, f"{b}/30", ha="center", fontsize=9)
        ax.text(xi + w/2, a + .4, f"{a}/30", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(["combination\n(high noise + MPNN)", "B4\n(MPNN on default)"], fontsize=9)
    ax.set_ylabel("usable designs out of 30"); ax.set_ylim(0, 24)
    ax.set_title("1. The geometry gate closes the gap", fontsize=10.5)
    ax.legend(fontsize=7.4, loc="upper right"); ax.grid(axis="y", alpha=.2)
    ax.annotate("TIED", xy=(.5, 10.8), xytext=(.5, 16.5), ha="center",
                fontsize=11, color="#a00", fontweight="bold",
                arrowprops=dict(arrowstyle="-[, widthB=2.6", color="#a00", lw=1.4))

    # ---- panel 2: the metric reverses on the hydrophobic alphabet ----
    ax = axes[1]
    sets = ["HYD9\n(as used)", "HYD6\n(strict)"]
    gap_comb, gap_b4 = [93.7, 28.1], [None, 36.8]
    ax.bar([0, 1], gap_comb, .5, color=C_COMB, alpha=.9, edgecolor="k", lw=.8, label="combination")
    ax.bar([1.55], [36.8], .5, color=C_B4, alpha=.9, edgecolor="k", lw=.8, label="B4 baseline")
    ax.text(0, 95.5, "93.7%", ha="center", fontsize=9)
    ax.text(1, 30.1, "28.1%", ha="center", fontsize=9, fontweight="bold")
    ax.text(1.55, 38.8, "36.8%", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks([0, 1.275]); ax.set_xticklabels(
        ["HYD9 alphabet\n(as used)", "HYD6 alphabet (strict)"], fontsize=8.6)
    ax.set_ylabel("% of gap to natural closed"); ax.set_ylim(0, 108)
    ax.set_title("2. The ranking flips on the\nhydrophobic alphabet", fontsize=10.5)
    ax.legend(fontsize=7.6); ax.grid(axis="y", alpha=.2)
    ax.text(1.275, 52, "baseline\nnow wins", ha="center", fontsize=8.8, color="#a00",
            fontweight="bold")

    # ---- panel 3: the null beats everything on the raw metric ----
    ax = axes[2]
    labs = ["random\npermutation", "AFDB", "crystal", "combination", "B4"]
    vals = [16.42, 16.20, 11.10, 10.37, 6.83]
    cols = ["#b2182b", C_NAT, C_NAT, C_COMB, C_B4]
    ax.barh(np.arange(len(labs))[::-1], vals, .62, color=cols, alpha=.9, edgecolor="k", lw=.8)
    for i, v in enumerate(vals):
        ax.text(v + .3, len(labs) - 1 - i, f"{v:.2f}", va="center", fontsize=8.8)
    ax.set_yticks(np.arange(len(labs))[::-1]); ax.set_yticklabels(labs, fontsize=8.8)
    ax.set_xlabel("identity-free largest hydrophobic patch")
    ax.set_xlim(0, 21.5)
    ax.set_title("3. A random sequence wins\non the raw metric", fontsize=10.5)
    ax.grid(axis="x", alpha=.2)
    ax.text(.98, .40, "no-information point:\nsurf_ratio_free = 1.001 random vs 0.750 natural",
            transform=ax.transAxes, ha="right", fontsize=7.2, style="italic", color="#555")

    fig.suptitle("The apparent improvement does not survive audit  —  three independent corrections",
                 fontsize=12.5, y=1.005)
    fig.tight_layout()
    fig.savefig("figures/fig3_retraction.png", dpi=200, bbox_inches="tight")
    print("wrote figures/fig3_retraction.png")


if __name__ == "__main__":
    main()
