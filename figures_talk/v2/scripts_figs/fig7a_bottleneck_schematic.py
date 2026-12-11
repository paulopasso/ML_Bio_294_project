"""Figure 7a (talk v2): SCHEMATIC. Where is the bottleneck?

Two competing explanations for the model's side-chain chemistry deficit:
  A  the autoencoder cannot REPRESENT the desired side-chain structures
     (a capacity limit)
  B  the generative model / sampling process does not PRODUCE them
     (a sampling limit)

and the four-step test that separates them.

This panel contains NO measured data. Per the shared brief it is drawn on the
warm tint #FAF7F2, has no axes, and is marked "schematic".
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "figs"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
import style as S

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures_talk/v2"
TINT = "#FAF7F2"
A_FILL = "#F2E2D2"      # very light orange, keyed to S.ORANGE
B_FILL = "#E3EFD8"      # very light green, keyed to S.GREEN


def hyp(ax, x0, x1, tag, head, body, accent, fill):
    ax.add_patch(FancyBboxPatch(
        (x0, 0.585), x1 - x0, 0.270,
        boxstyle="round,pad=0.003,rounding_size=0.016",
        facecolor=fill, edgecolor="none", zorder=2))
    ax.text(x0 + 0.026, 0.825, tag, fontsize=25, color=accent,
            fontweight="bold", va="top", ha="left", zorder=3)
    ax.text(x0 + 0.074, 0.822, head, fontsize=21, color=S.BLACK,
            fontweight="bold", va="top", ha="left", zorder=3)
    ax.text(x0 + 0.026, 0.752, body, fontsize=17, color=S.GRAY_D,
            va="top", ha="left", linespacing=1.45, zorder=3)


def step(ax, x, n, text):
    ax.plot([x], [0.435], "o", markersize=32, color=S.GREEN_D, zorder=4,
            clip_on=False)
    ax.text(x, 0.435, str(n), fontsize=18, color="white", fontweight="bold",
            ha="center", va="center", zorder=5)
    ax.text(x, 0.375, text, fontsize=15.5, color=S.GRAY_D, ha="center",
            va="top", linespacing=1.45, zorder=3)


def main() -> None:
    S.init()
    fig, ax = plt.subplots(figsize=(14.0, 7.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # full-bleed warm tint: this panel is conceptual, not measured
    ax.add_patch(Rectangle((-0.024, -0.030), 1.050, 1.068, facecolor=TINT,
                           edgecolor="none", zorder=0, clip_on=False))

    ax.text(0.014, 0.998,
            "Can the autoencoder not represent the chemistry, "
            "or does the model just not sample it?",
            fontsize=21, color=S.BLACK, ha="left", va="top", zorder=3)
    ax.text(0.986, 0.895, "SCHEMATIC", fontsize=12.5, color=S.GRAY,
            ha="right", va="top", fontweight="bold", zorder=3)
    ax.text(0.014, 0.895, "TWO COMPETING EXPLANATIONS", fontsize=12.5,
            color=S.GRAY, ha="left", va="top", fontweight="bold", zorder=3)

    hyp(ax, 0.014, 0.478, "A", "Capacity limit",
        "The autoencoder cannot\nREPRESENT these\nside-chain arrangements.",
        S.ORANGE, A_FILL)
    hyp(ax, 0.522, 0.986, "B", "Sampling limit",
        "The generative model does\nnot PRODUCE them, though\nthey are "
        "representable.", S.GREEN_D, B_FILL)
    ax.text(0.500, 0.720, "vs", fontsize=19, color=S.GRAY, ha="center",
            va="center", style="italic", zorder=3)

    ax.text(0.014, 0.525, "THE TEST", fontsize=12.5, color=S.GRAY,
            ha="left", va="top", fontweight="bold", zorder=3)

    xs = [0.125, 0.375, 0.625, 0.875]
    texts = ["Generate\na protein",
             "Optimise its side-chain\ntorsions — sequence and\n"
             "backbone FROZEN",
             "Re-encode and decode\nboth the original and\nthe improved "
             "structure",
             "Measure how much of\nthe improvement survives\nthe round trip"]
    for x, n, t in zip(xs, range(1, 5), texts):
        step(ax, x, n, t)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        ax.add_patch(FancyArrowPatch(
            (x0 + 0.040, 0.435), (x1 - 0.040, 0.435),
            arrowstyle="-|>", color=S.GRAY, lw=2.4, shrinkA=0, shrinkB=0,
            zorder=3, mutation_scale=22))

    ax.add_patch(FancyBboxPatch(
        (0.014, 0.042), 0.972, 0.148,
        boxstyle="round,pad=0.003,rounding_size=0.016",
        facecolor=B_FILL, edgecolor="none", zorder=2))
    ax.text(0.5, 0.116,
            "If the improvement SURVIVES the round trip, the autoencoder CAN "
            "represent it:\nthe bottleneck is B, sampling — not capacity.",
            fontsize=18.5, color=S.GREEN_D, ha="center", va="center",
            fontweight="bold", linespacing=1.4, zorder=3)

    fig.tight_layout()
    paths = S.save(fig, OUT, "fig7a_bottleneck_schematic")
    for p in paths:
        print("wrote", p)


if __name__ == "__main__":
    main()
