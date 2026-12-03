#!/usr/bin/env python
"""THE result figure: surface chemistry against usable yield.

The knob (B1) buys real, weighted surface hydrophobicity and pays ~33 points of
usable yield. Redesign (B4) buys the yield and gains no chemistry. The
combination sits with B4, not above it -- the two effects do not compose.

Chemistry is the Phe-equivalent WEIGHTED patch (Black & Mould, Gly=0, Phe=1),
not the retracted HYD9 count: the weighting is what removes the alanine padding
that produced the original false result. The random-permutation null is plotted
to mark where "more exposed hydrophobicity" stops meaning anything -- it beats
every real arm on chemistry precisely because it does not fold.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WP = "wpatch_0p36"
# usable = U1 & U2, as in the headline table
YIELD = {"b0": 86.7, "high": 53.3, "b4_i0": 96.7, "comb_i0": 98.3}
LBL = {"b0": "B0\ndefault La-Proteina", "high": "B1\nlatent noise $\\eta_z$=1.0",
       "b4_i0": "B4\nMPNN redesign of B0", "comb_i0": "combination\nB1 + MPNN"}
COL = {"b0": "#4d4d4d", "high": "#d6604d", "b4_i0": "#2166ac", "comb_i0": "#1b7837"}


def ci(x, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    b = [rng.choice(x, len(x), True).mean() for _ in range(n)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def main():
    d = pd.read_parquet("results/a5_b4.parquet")
    d = d[d.refiner == "faspr"] if "faspr" in set(d.refiner) else d
    nat = pd.read_parquet("results/a5_b4.parquet")
    base = d[d.arm == "b0"][WP].mean()

    fig, ax = plt.subplots(figsize=(8.2, 5.8))

    # natural + null reference bands
    for a, c, ls, lab in (("crystal", "#542788", "--", "deposited crystals"),
                          ("afdb", "#8073ac", ":", "AFDB")):
        g = nat[(nat.arm == a)]
        if len(g):
            v = g[WP].mean() - base
            ax.axhline(v, color=c, ls=ls, lw=1.3, zorder=1)
            ax.text(40.5, v + .12, f"{lab}  (+{v:.2f})", color=c, fontsize=8.3)
    try:
        nl = pd.read_parquet("results/a5_null.parquet")
        sh = nl[nl.arm == "shuf_mpnn"][WP].mean() - base
        ax.axhline(sh, color="#b2182b", ls="-.", lw=1.4, zorder=1)
        ax.text(40.5, sh + .12, f"random permutation  (+{sh:.2f})  — does not fold",
                color="#b2182b", fontsize=8.3, fontweight="bold")
    except Exception:
        pass

    for arm, y in YIELD.items():
        g = d[d.arm == arm]
        v = g[WP].mean() - base
        lo, hi = ci(g[WP].values - base) if arm != "b0" else (0, 0)
        ax.errorbar(y, v, yerr=[[v - lo], [hi - v]], fmt="o", ms=13,
                    color=COL[arm], ecolor=COL[arm], elinewidth=1.6, capsize=4,
                    mec="k", mew=1.0, zorder=4)
        dy = 0.40 if arm in ("b0", "comb_i0") else -0.62
        ax.annotate(LBL[arm], (y, v), textcoords="offset points",
                    xytext=(0, 20 if dy > 0 else -34), ha="center", fontsize=9)

    # the arrows that tell the story
    ax.annotate("", xy=(YIELD["high"], d[d.arm == "high"][WP].mean() - base),
                xytext=(YIELD["b0"], 0),
                arrowprops=dict(arrowstyle="->", color="#d6604d", lw=2.0, alpha=.75))
    ax.text(68, 1.55, "the knob:\n+chemistry, −33 pts yield", color="#d6604d",
            fontsize=8.6, ha="center", fontweight="bold")
    ax.annotate("", xy=(YIELD["comb_i0"], d[d.arm == "comb_i0"][WP].mean() - base),
                xytext=(YIELD["high"], d[d.arm == "high"][WP].mean() - base),
                arrowprops=dict(arrowstyle="->", color="#1b7837", lw=2.0, alpha=.75))
    ax.text(76, 0.15, "redesign: yield back,\nchemistry gone", color="#1b7837",
            fontsize=8.6, ha="center", fontweight="bold")

    ax.axhline(0, color="k", lw=.8, alpha=.4)
    ax.set_xlabel("usable yield — % passing both folding gates (scTM $\\geq$ 0.8, pLDDT $\\geq$ 70)")
    ax.set_ylabel("surface chemistry gain over default\n(weighted patch, Phe-equivalents)")
    ax.set_title("The two effects do not compose\n"
                 "the knob buys chemistry and costs yield; redesign buys yield and loses the chemistry",
                 fontsize=11)
    ax.set_xlim(40, 104)
    ax.grid(alpha=.22, zorder=0)
    fig.tight_layout()
    fig.savefig("figures/fig4_tradeoff.png", dpi=200)
    print("wrote figures/fig4_tradeoff.png")
    for arm in YIELD:
        g = d[d.arm == arm]
        v = g[WP].mean() - base
        lo, hi = ci(g[WP].values - base)
        print(f"  {arm:9s} yield {YIELD[arm]:5.1f}%   wpatch gain {v:+.3f} [{lo:+.3f},{hi:+.3f}]")


if __name__ == "__main__":
    main()
