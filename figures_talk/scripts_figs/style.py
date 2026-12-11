"""Shared figure style. White background, #70AD47 primary, muted dark orange
secondary, gray for baselines and controls, no blue anywhere.

Every figure is exported twice from the same artist tree: a 400 dpi PNG with a
flattened white background (so PowerPoint never has to composite alpha, which
is what makes pasted matplotlib PNGs look dirty on a projector) and a vector
PDF with fonts kept as paths-free Type 42 so the text stays selectable.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------- palette
GREEN = "#70AD47"        # primary accent: the intervention / our method
GREEN_D = "#4E7A31"      # darker green, for lines over green fills
ORANGE = "#B5651D"       # muted dark orange: side-chain atoms, physical limits
ORANGE_L = "#D99A5B"
GRAY = "#8C8C8C"         # baselines, controls, nulls
GRAY_D = "#4D4D4D"       # text, axes
GRAY_L = "#C8C8C8"
BLACK = "#1A1A1A"
PLUM = "#7D4A6B"         # third categorical slot; deliberately not blue
SAND = "#C8A96E"         # fourth categorical slot

# rotamer classes get three hues that are distinguishable in grayscale too
ROT = {"m": GREEN, "t": ORANGE, "p": PLUM}

DPI_PNG = 400


def init() -> None:
    mpl.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 13,
        "axes.labelsize": 15,
        "axes.titlesize": 15,
        "axes.labelcolor": GRAY_D,
        "axes.edgecolor": GRAY_D,
        "axes.linewidth": 1.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#E8E8E8",
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "xtick.color": GRAY_D,
        "ytick.color": GRAY_D,
        "xtick.major.width": 1.1,
        "ytick.major.width": 1.1,
        "legend.fontsize": 12,
        "legend.frameon": False,
        "lines.linewidth": 2.2,
        "lines.markersize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.autolayout": False,
    })


def save(fig, outdir: Path, stem: str) -> list[Path]:
    """Write <stem>.png (400 dpi, opaque) and <stem>.pdf (vector)."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written = []
    png = outdir / f"{stem}.png"
    pdf = outdir / f"{stem}.pdf"
    fig.savefig(png, dpi=DPI_PNG, facecolor="white", edgecolor="none",
                bbox_inches="tight", pad_inches=0.08, transparent=False)
    fig.savefig(pdf, facecolor="white", edgecolor="none",
                bbox_inches="tight", pad_inches=0.08, transparent=False)
    written += [png, pdf]
    plt.close(fig)
    return written


def yonly(ax) -> None:
    """Minimal gridlines: horizontal only."""
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")


def nolegendbox(ax, **kw):
    return ax.legend(frameon=False, **kw)


# ---------------------------------------------------------------- statistics
def cluster_boot(values, clusters, stat=np.mean, n=4000, seed=0, alpha=0.05):
    """Cluster bootstrap: resample whole clusters with replacement.

    Returns (point, lo, hi). `values` and `clusters` are 1-D and aligned.
    The point estimate is the statistic on the observed data, not the
    bootstrap mean, so it matches whatever is quoted in the text.
    """
    values = np.asarray(values, float)
    clusters = np.asarray(clusters)
    ok = ~np.isnan(values)
    values, clusters = values[ok], clusters[ok]
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    uniq = np.unique(clusters)
    if len(uniq) < 2:
        return float(stat(values)), np.nan, np.nan
    idx = {c: np.flatnonzero(clusters == c) for c in uniq}
    rng = np.random.default_rng(seed)
    draws = np.empty(n)
    for b in range(n):
        pick = rng.choice(len(uniq), size=len(uniq), replace=True)
        sel = np.concatenate([idx[uniq[p]] for p in pick])
        draws[b] = stat(values[sel])
    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(stat(values)), float(lo), float(hi)


def iid_boot(values, stat=np.mean, n=4000, seed=0, alpha=0.05):
    values = np.asarray(values, float)
    values = values[~np.isnan(values)]
    if len(values) < 2:
        return (float(stat(values)) if len(values) else np.nan), np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = np.array([stat(rng.choice(values, len(values), replace=True))
                      for _ in range(n)])
    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(stat(values)), float(lo), float(hi)
