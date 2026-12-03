#!/usr/bin/env python
"""THE result figure: surface chemistry against usable yield.

The knob (B1) buys surface hydrophobicity and pays ~33 points of usable yield,
reaching 87% of the deposited-crystal level. Redesign (B4) buys the yield and
has real chemistry of its own, but applied to a high-noise parent it SUBTRACTS:
knob +0.050, redesign alone +0.020, both together +0.037 -- less than the knob
alone and less than the sum. The two are sub-additive.

Chemistry is WEIGHTED SURFACE HYDROPHOBIC ENRICHMENT (`wsurf_ratio`) -- a
RATIO, and the only one of three amount metrics that survives Agent 5's
permutation-null test. `wexp_per_res` and `wexp_mass` were both ELIMINATED:
they measure how much hydrophobic material sits on the surface, which a random
sequence maximises by having no core at all -- `wexp_mass` ranks a permuted
sequence as the most natural-like object in the study. A ratio instead measures
BURIAL DISCRIMINATION, with a no-information point that is a known constant
(1.0) rather than an unbounded maximum. Agent 5's rule: a quantity whose
maximum is attained by noise cannot be read as distance-from-natural at all.
An earlier version of this figure used `wexp_per_res` and was wrong.
It is NOT a patch/contiguity measure: Agents 2, 5 and 7 ruled the whole
contiguity family inadmissible, being the family the alanine artifact inflated
and which grows under outcome-based selection. An earlier version of this
figure plotted `wpatch_0p36` and was wrong for that reason.

The metric is NON-MONOTONE: the random-permutation null scores highest of
anything measured and folds at scTM 0.188, so "more" is only better up to the
natural value. Every arm here sits below crystal, so within this range the
vertical axis reads as closeness to natural.

CAVEAT: single hydrophobicity scale (Black & Mould). Agent 4 showed binary and
weighted selections are both sign-inconsistent across three published scales,
so weighting moves the arbitrary choice from alphabet to threshold rather than
removing it. It buys an honest null, not a stable sign.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WP = "wsurf_ratio"   # the ONLY metric that survives the permutation-null test
YIELD = {"b0": 86.7, "high": 53.3, "b4_i0": 96.7, "comb_i0": 98.3}
LBL = {"b0": "B0  default", "high": "B1  latent noise $\\eta_z$=1.0",
       "b4_i0": "B4  redesign of B0", "comb_i0": "combination  B1+MPNN"}
COL = {"b0": "#4d4d4d", "high": "#d6604d", "b4_i0": "#2166ac", "comb_i0": "#1b7837"}
OFF = {"b0": (0, -30), "high": (14, 20), "b4_i0": (-6, -34), "comb_i0": (0, 20)}


def ci(x, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    b = [rng.choice(x, len(x), True).mean() for _ in range(n)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def main():
    raw = pd.read_parquet("results/a5_b4.parquet")
    # Generated arms are FASPR-packed; crystal/AFDB carry only `none` (they
    # have their own native side chains). Filtering to faspr alone silently
    # DROPS both natural references -- which it did in an earlier version of
    # this figure. Agent 6 flagged the same asymmetry as a labelling issue:
    # U5 compares FASPR-idealised side chains against native ones, which
    # slightly flatters the naturals.
    d = raw[(raw.refiner == "faspr") | (raw.arm.isin(["crystal", "afdb"]))]
    base = 0.0
    g = lambda a: d[d.arm == a][WP].mean()

    fig, ax = plt.subplots(figsize=(8.6, 6.0))

    # reference lines
    cr = d[d.arm == "crystal"][WP]
    if len(cr) and not np.isnan(cr.mean()):
        ax.axhline(cr.mean() - base, color="#542788", ls="--", lw=1.4, zorder=1)
        ax.text(41, cr.mean() + .008, "deposited crystals  0.656     |     NATURAL BAND     |     AFDB  0.784",
                color="#542788", fontsize=8.8, fontweight="bold")
    try:
        nl = pd.read_parquet("results/a5_null.parquet")
        sh = nl[nl.arm == "shuf_mpnn"][WP].mean() - base
        ax.axhline(sh, color="#b2182b", ls="-.", lw=1.4, zorder=1)
        ax.text(41, sh + .008, "random permutation — folds at scTM 0.19",
                color="#b2182b", fontsize=8.8, fontweight="bold")
    except Exception:
        sh = None

    # the two arrows, drawn before the points
    ax.annotate("", xy=(YIELD["high"], g("high")), xytext=(YIELD["b0"], 0),
                arrowprops=dict(arrowstyle="-|>", color="#d6604d", lw=2.2,
                                alpha=.8, shrinkA=11, shrinkB=11))
    ax.annotate("", xy=(YIELD["comb_i0"], g("comb_i0")),
                xytext=(YIELD["high"], g("high")),
                arrowprops=dict(arrowstyle="-|>", color="#1b7837", lw=2.2,
                                alpha=.8, shrinkA=11, shrinkB=11))
    ax.text(64, 0.735, "the knob\n+chemistry, −33 pts yield",
            color="#d6604d", fontsize=9, ha="center", fontweight="bold")
    ax.text(80, 0.47, "+ redesign\nyield back, chemistry DOWN",
            color="#1b7837", fontsize=9, ha="center", fontweight="bold")

    for arm, y in YIELD.items():
        v = g(arm)
        lo, hi = ci(d[d.arm == arm][WP].values - base)
        ax.errorbar(y, v, yerr=[[v - lo], [hi - v]], fmt="o", ms=13,
                    color=COL[arm], ecolor=COL[arm], elinewidth=1.7, capsize=4,
                    mec="k", mew=1.0, zorder=5)
        ax.annotate(LBL[arm], (y, v), textcoords="offset points",
                    xytext=OFF[arm], ha="center", fontsize=9, zorder=6)

    pass
    ax.set_xlabel("usable yield — % passing both folding gates "
                  "(scTM $\\geq$ 0.8, pLDDT $\\geq$ 70)")
    ax.set_ylabel("weighted surface hydrophobic enrichment\n"
                  "(`wsurf_ratio`; natural = 0.720, random = 1.003)")
    ax.set_title("Neither intervention reaches natural, and they are SUB-ADDITIVE\n"
                 "paired, redesign on a high-noise parent SUBTRACTS "
                 "$-$0.053 [$-$0.092, $-$0.012]", fontsize=11)
    ax.set_xlim(40, 106)
    ax.set_ylim(0.30, 1.09)
    ax.grid(alpha=.22, zorder=0)
    fig.tight_layout()
    fig.savefig("figures/fig4_tradeoff.png", dpi=200)

    print("wrote figures/fig4_tradeoff.png")
    for arm in YIELD:
        v = g(arm)
        lo, hi = ci(d[d.arm == arm][WP].values - base)
        print(f"  {arm:9s} yield {YIELD[arm]:5.1f}%   gain {v:+.4f} [{lo:+.4f},{hi:+.4f}]")
    af = d[d.arm == "afdb"][WP]
    if len(cr) and not np.isnan(cr.mean()):
        ax.axhspan(cr.mean(), af.mean(), color="#542788", alpha=.10, zorder=0)
        print(f"  NATURAL band: crystal {cr.mean():.4f} .. afdb {af.mean():.4f}")


if __name__ == "__main__":
    main()
