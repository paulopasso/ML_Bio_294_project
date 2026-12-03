#!/usr/bin/env python
"""THE headline figure: exposed hydrophobicity is a SUPPRESSED quantity.

Measured with `sap_atom_max` -- atom-level, SASA-weighted, ALPHABET-FREE. This
is the family that survives when residue counts do not: across 28 sensitivity
variants the method contrast flipped sign in 10, every flip driven by the
choice of hydrophobic alphabet, while on this family every CI excludes zero.

The point of the figure is the position of the NULL. A randomly permuted
sequence scores ABOVE natural -- and above the very protein it was made from,
paired. So "more exposed hydrophobicity" is not better at any point: real
proteins actively SUPPRESS this quantity, and permutation simply removes the
suppression. The axis must therefore be read as GAP CLOSURE toward a natural
anchor, never as a magnitude. Our generators sit BELOW natural -- they are
over-suppressed, not under-suppressed.

Ordering B0 < B4 < combination < B1 is sign-stable here. B1 -- the latent-noise
knob with NO redesign -- is closest to natural, which is the third independent
route to that same conclusion (cf. the natural HYD6 reference, and `wsurf_ratio`).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

M = "sap_atom_max"
ROWS = [("b0", "B0  default La-Proteina", "#4d4d4d"),
        ("b4_i0", "B4  MPNN redesign of B0", "#2166ac"),
        ("comb_i0", "combination  B1 + MPNN", "#1b7837"),
        ("high", "B1  latent noise $\\eta_z$=1.0  (no redesign)", "#d6604d")]


def ci(x, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    b = [rng.choice(x, len(x), True).mean() for _ in range(n)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def main():
    raw = pd.read_parquet("results/a5_b4.parquet")
    d = raw[(raw.refiner == "faspr") | (raw.arm.isin(["crystal", "afdb"]))]
    nl = pd.read_parquet("results/a5_null.parquet")

    cr, af = d[d.arm == "crystal"][M].mean(), d[d.arm == "afdb"][M].mean()
    null = nl[nl.arm == "shuf_mpnn"][M].mean()

    fig, ax = plt.subplots(figsize=(9.6, 5.4))

    ax.axvspan(cr, af, color="#542788", alpha=.13, zorder=0)
    ax.axvline(null, color="#b2182b", ls="-.", lw=2.0, zorder=2)

    ys = np.arange(len(ROWS))[::-1]
    for y, (arm, lbl, col) in zip(ys, ROWS):
        v = d[d.arm == arm][M]
        lo, hi = ci(v.values)
        ax.errorbar(v.mean(), y, xerr=[[v.mean() - lo], [hi - v.mean()]],
                    fmt="o", ms=13, color=col, ecolor=col, elinewidth=2.0,
                    capsize=5, mec="k", mew=1.0, zorder=5)
        ax.text(v.mean(), y + .30, lbl, ha="center", fontsize=9.6, zorder=6)
        ax.text(v.mean(), y - .34, f"{v.mean():.3f}", ha="center",
                fontsize=8.6, color=col, fontweight="bold", zorder=6)

    ax.annotate("", xy=(null - .01, 3.62), xytext=(cr + .01, 3.62),
                arrowprops=dict(arrowstyle="-|>", color="#b2182b", lw=1.6))
    ax.text((cr + null) / 2, 3.74, "past natural = toward nonsense",
            ha="center", fontsize=8.6, color="#b2182b", style="italic")

    # Reference labels go on ONE low line: crystal (0.866) sits only 0.06
    # from B1 (0.805), so a multi-line label at its own x collides with B1's
    # value no matter how it is anchored.
    for x, txt, col, ha in ((cr, "deposited crystals  0.866", "#542788", "right"),
                            (af, "AFDB  1.194", "#542788", "left"),
                            (null, "random permutation  1.378", "#b2182b", "left")):
        ax.text(x + (.012 if ha == "left" else -.012), -1.28, txt, ha=ha,
                fontsize=8.7, color=col, fontweight="bold")
        ax.plot([x, x], [-1.12, -0.72], color=col, lw=1.0, alpha=.55,
                clip_on=False)
    ax.text((cr + af) / 2, 1.30, "NATURAL", ha="center", fontsize=9.4,
            color="#542788", fontweight="bold", alpha=.75)
    # Honest caveat: the two natural populations STRADDLE some nulls. AFDB
    # (1.194, predicted structures) sits close to the random baseline and
    # ABOVE the permuted-LD1 null (1.102) that Agent 7 measured, so the
    # unpaired "null beats nature" claim is confounded by length and fold
    # class. The claim we actually make is the PAIRED one, which is immune:
    # a permuted sequence beats THE VERY PROTEIN IT CAME FROM, every time.
    ax.text(0.5, -0.185, "Anchor on crystals: AFDB are PREDICTED structures "
            "and sit close to the random baseline.\nThe rigorous claim is "
            "PAIRED — a permuted sequence beats the very protein it was made "
            "from (1.849 vs 0.933).",
            transform=ax.transAxes, ha="center", fontsize=8.1, color="#444444",
            style="italic")

    ax.set_yticks([])
    ax.set_ylim(-1.55, 4.15)
    ax.set_xlim(min(d[d.arm == "b0"][M].mean(), cr) - .09, null + .33)
    ax.set_xlabel("exposed hydrophobic clustering  —  "
                  "$\\mathrm{SAP}_{\\mathrm{atom}}$ max "
                  "(atom-level, SASA-weighted, alphabet-free)")
    ax.set_title("Exposed hydrophobicity is a quantity proteins SUPPRESS\n"
                 "the random null sits ABOVE nature, so \"more\" is never "
                 "better — every arm is over-suppressed", fontsize=11.5)
    ax.grid(axis="x", alpha=.25, zorder=0)
    for sp in ("left", "right", "top"):
        ax.spines[sp].set_visible(False)
    fig.subplots_adjust(left=.03, right=.97, top=.86, bottom=.235)
    fig.savefig("figures/fig5_suppression.png", dpi=200)

    print("wrote figures/fig5_suppression.png")
    for arm, lbl, _ in ROWS:
        v = d[d.arm == arm][M]
        print(f"  {arm:9s} {v.mean():.4f}   gap to crystal {cr - v.mean():+.4f}")
    print(f"  crystal {cr:.4f}  afdb {af:.4f}  NULL {null:.4f}")
    for a in ("shuf_ld1", "shuf_mpnn", "comp_nat"):
        if a in set(nl.arm):
            print(f"  null[{a}] = {nl[nl.arm == a][M].mean():.4f}")


if __name__ == "__main__":
    main()
