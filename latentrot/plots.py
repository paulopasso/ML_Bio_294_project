"""T7 figures. Light and dark variants, PDF and PNG, colour-blind safe.

Colour decisions, made in the order the method requires and not by eye:

* **Form first.** Every figure here answers "how does a rate move with dose",
  which is change-over-a-continuum, so lines with direct labels. F3 is a
  density over two angles, so 2-D histograms as small multiples. F6 is a
  magnitude over a 2-D category grid, so a sequential heatmap.
* **Colour by job.** Conditions are identities -> categorical hues, assigned
  in fixed order and never cycled. Dose and density are magnitudes -> one
  hue, light to dark. Nothing here is polar, so no diverging ramp is used.
* **Validated, not eyeballed.** The four categorical hues pass the six checks
  on both the light surface (#ffffff) and the dark one (#15171a):
  lightness band, chroma floor, adjacent CVD separation (worst pair
  dE 12.6 deutan, against a target of 8), normal-vision floor (28.1), and
  contrast. On the light surface two hues land under 3:1, which obliges
  visible labels rather than colour alone -- so every series is directly
  labelled in all figures, and legends are present whenever there are two or
  more series.
* **One axis, always.** Where two quantities of different scale belong
  together (success and clash rate, geometry and dose) they get separate
  panels, never a second y-scale.

Reference levels (the T1 ceiling, native and reconstruction baselines) are
drawn as neutral dashed rules with their own labels, never as a fifth
categorical hue: they are context for the series, not another series.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Categorical: fixed order, never cycled. A 5th condition becomes a small
# multiple, not a new hue.
CAT = ["#257de0", "#f47230", "#00b894", "#8b5cf6"]

THEME = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#5c5c5c",
                  grid="#e7e7e7", axis="#c2c2c2", muted="#9a9a9a",
                  band="#257de0", seq=["#eaf2fd", "#bcd9f8", "#7eb4f1",
                                       "#4190e6", "#1f68bd", "#113f78"]),
    "dark": dict(surface="#15171a", ink="#f2f2f2", ink2="#b4b4b4",
                 grid="#2a2d31", axis="#44484d", muted="#7e8488",
                 band="#257de0", seq=["#15171a", "#15314f", "#1f68bd",
                                      "#4190e6", "#8fc2f5", "#d8e9fb"]),
}


def style(mode: str = "light"):
    t = THEME[mode]
    plt.rcParams.update({
        "figure.facecolor": t["surface"], "axes.facecolor": t["surface"],
        "savefig.facecolor": t["surface"], "savefig.bbox": "tight",
        "savefig.dpi": 200,
        "text.color": t["ink"], "axes.labelcolor": t["ink2"],
        "axes.titlecolor": t["ink"], "xtick.color": t["ink2"],
        "ytick.color": t["ink2"], "axes.edgecolor": t["axis"],
        "grid.color": t["grid"], "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 9, "axes.titlesize": 10, "legend.frameon": False,
        "figure.titlesize": 12, "lines.linewidth": 2.0,
        "lines.markersize": 5,
    })
    return t


def save(fig, out_dir, name: str, mode: str):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = out / f"{name}_{mode}.{ext}"
        fig.savefig(p)
        paths.append(p)
    plt.close(fig)
    return paths


def seq_cmap(mode: str):
    return LinearSegmentedColormap.from_list("seq", THEME[mode]["seq"])


def label_end(ax, x, y, text, color, t, dx=4, min_sep=0.045):
    """Direct label at the right end of a line, dodged to avoid collisions.

    Direct labels are mandatory here, not decorative: two of the four
    categorical hues sit under 3:1 contrast on the light surface, and the
    validator's contrast warning is discharged by visible labels. But
    several series often converge at the right edge -- four penalty weights
    all ending at zero, for instance -- and the labels then print on top of
    each other. Placements already used on this axis are remembered and later
    labels are nudged vertically by at least `min_sep` of the axis height.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if not ok.any():
        return
    k = int(np.nanargmax(np.where(ok, x, -np.inf)))
    lo, hi = ax.get_ylim()
    span = (hi - lo) or 1.0
    used = getattr(ax, "_label_slots", [])
    pos = y[k]
    while any(abs(pos - u) < min_sep * span for u in used):
        pos += min_sep * span
    used.append(pos)
    ax._label_slots = used
    ax.annotate(text, (x[k], pos), textcoords="offset points",
                xytext=(dx, 0), va="center", ha="left", fontsize=8,
                color=t["ink"])


def band(ax, x, lo, hi, t, label=None):
    """Control band: a shaded envelope, not a series."""
    ax.fill_between(x, lo, hi, color=t["band"], alpha=0.14, linewidth=0,
                    zorder=0, label=label)


def rule(ax, y, t, text, ls=(0, (4, 3)), left=False):
    """A reference level, drawn neutral so it never reads as a condition."""
    ax.axhline(y, color=t["muted"], linestyle=ls, linewidth=1.2, zorder=1)
    x, ha = ((0.015, "left") if left else (0.995, "right"))
    ax.annotate(text, (x, y), xycoords=("axes fraction", "data"),
                ha=ha, va="bottom", fontsize=7.5, color=t["ink2"])


def tidy(ax, t, xlabel=None, ylabel=None, title=None, pct=False):
    ax.grid(True, axis="y", alpha=0.9)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left")
    if pct:
        ax.set_ylim(-0.02, 1.02)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
