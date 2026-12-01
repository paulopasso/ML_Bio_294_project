"""Figures for the latent-space analysis.

Colour follows a validated palette: categorical slots are assigned in fixed
order and never cycled, scatter forms are capped at three hues (beyond that the
view becomes small multiples), magnitude uses one hue light-to-dark, and the
transfer matrix is diverging about chance with a neutral grey midpoint.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

SURFACE, INK, INK2 = "#ffffff", "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
CAT = ["#257de0", "#f47230", "#00b894"]          # validated for all-pairs scatter
SEQ = ["#cce3fd", "#9dc8f7", "#519ced", "#257de0", "#1b64be", "#0f4a96"]
MUTED = "#d8d8d8"
SS3_COLOR = {"H": CAT[0], "E": CAT[1], "C": CAT[2]}
ROT_COLOR = {"m": CAT[0], "t": CAT[1], "p": CAT[2]}
SEQ_CMAP = LinearSegmentedColormap.from_list("seq", SEQ)
DIV_CMAP = LinearSegmentedColormap.from_list("div", ["#1b64be", "#efefef", "#dc3c3d"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "savefig.bbox": "tight", "savefig.dpi": 150,
    "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 10, "legend.frameon": False,
    "figure.titlesize": 12,
})


def _finish(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def ramachandran(df: pd.DataFrame, out: Path):
    """phi/psi coloured by DSSP class. The biology sanity check."""
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    d = df.dropna(subset=["phi", "psi"])
    for ss in ("C", "E", "H"):   # draw coil first so helix/sheet read on top
        s = d[d.ss3 == ss]
        ax.scatter(s.phi, s.psi, s=1.2, c=SS3_COLOR[ss], alpha=0.35,
                   linewidths=0, rasterized=True, label=f"{ss} (n={len(s):,})")
    # label positions name the real basins: alpha near (-63, -42), antiparallel
    # beta near (-120, +130), left-handed alpha near (+57, +47). Each sits just
    # clear of its own cluster rather than in the sparse region between them.
    for x, y, t in [(-63, -42, "α-helix"), (-120, 130, "β-sheet"),
                    (57, 47, "left-handed α")]:
        ax.annotate(t, (x, y), color=INK, fontsize=8, fontweight="bold",
                    ha="center", va="center", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec=AXIS, lw=0.6))
    ax.set(xlim=(-180, 180), ylim=(-180, 180), xlabel="φ (°)", ylabel="ψ (°)",
           xticks=range(-180, 181, 90), yticks=range(-180, 181, 90))
    ax.set_title("Backbone torsions by secondary structure", loc="left")
    ax.grid(True, lw=0.5)
    ax.legend(markerscale=6, loc="lower right", fontsize=8)
    return _finish(fig, out)


def capacity(cap: pd.DataFrame, out: Path):
    """Per-dimension rate (bits/residue) -- which of the 8 channels are used."""
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    norm = mpl.colors.Normalize(cap.bits.min(), cap.bits.max())
    ax.bar(cap.dim, cap.bits, width=0.62, color=SEQ_CMAP(norm(cap.bits)),
           zorder=3, linewidth=0)
    for _, r in cap.iterrows():
        ax.annotate(f"{r.bits:.2f}", (r["dim"], r.bits), ha="center", va="bottom",
                    fontsize=8, color=INK, xytext=(0, 2), textcoords="offset points")
    ax.axhline(0.1 / np.log(2), color=AXIS, lw=1, ls="--", zorder=2)
    ax.annotate("collapse threshold", (7.4, 0.1 / np.log(2)), fontsize=7,
                color=INK2, ha="right", va="bottom")
    ax.set(xlabel="latent dimension", ylabel="bits / residue", xticks=cap.dim)
    ax.set_title("How much each latent dimension actually carries", loc="left")
    ax.grid(True, axis="y", lw=0.5, zorder=0)
    return _finish(fig, out)


def variance_split(vd: pd.DataFrame, out: Path):
    """Between- vs within-residue-type variance per dimension."""
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    w = 0.38
    ax.bar(vd.dim - w / 2 - 0.01, vd.eta2_between, w, label="between residue types",
           color=CAT[0], zorder=3, linewidth=0)
    ax.bar(vd.dim + w / 2 + 0.01, vd.eta2_within, w, label="within residue type",
           color=CAT[1], zorder=3, linewidth=0)
    ax.set(xlabel="latent dimension", ylabel="fraction of variance",
           xticks=vd.dim, ylim=(0, 1))
    ax.set_title("Identity vs everything else, per dimension", loc="left")
    ax.grid(True, axis="y", lw=0.5, zorder=0)
    ax.legend(fontsize=8)
    return _finish(fig, out)


def latent_facets(emb: np.ndarray, labels: np.ndarray, out: Path, title: str,
                  ncols: int = 5, order=None):
    """Small multiples: one panel per category, highlighted against all points.

    Twenty categories cannot be told apart by hue in a scatter, so identity is
    carried by position in the grid and by the panel label instead.
    """
    cats = list(order) if order is not None else sorted(pd.unique(labels))
    nrows = int(np.ceil(len(cats) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.0 * ncols, 2.0 * nrows),
                             sharex=True, sharey=True)
    for ax, cat in zip(np.ravel(axes), cats):
        m = labels == cat
        ax.scatter(emb[:, 0], emb[:, 1], s=0.6, c=MUTED, linewidths=0, rasterized=True)
        ax.scatter(emb[m, 0], emb[m, 1], s=1.4, c=CAT[0], linewidths=0, rasterized=True)
        ax.set_title(f"{cat}  ({m.sum():,})", fontsize=8, loc="left", color=INK)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in np.ravel(axes)[len(cats):]:
        ax.axis("off")
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    return _finish(fig, out)


def within_type_rotamer(df: pd.DataFrame, embed_fn, out: Path, types, title: str):
    """Per-residue-type latent view coloured by chi1 rotamer state (3 hues)."""
    types = [t for t in types if (df.aa3 == t).sum() > 50]
    fig, axes = plt.subplots(1, len(types), figsize=(2.5 * len(types), 2.8),
                             squeeze=False)
    for ax, aa in zip(axes[0], types):
        d = df[(df.aa3 == aa) & df.rotamer.isin(list(ROT_COLOR))]
        e = embed_fn(d)
        for st in ("m", "t", "p"):
            m = (d.rotamer == st).to_numpy()
            ax.scatter(e[m, 0], e[m, 1], s=3, c=ROT_COLOR[st], linewidths=0,
                       alpha=0.65, rasterized=True, label=f"{st} (n={m.sum():,})")
        ax.set_title(aa, loc="left")
        ax.set_xticks([]); ax.set_yticks([])
        ax.legend(markerscale=3, fontsize=7, loc="upper center",
                  bbox_to_anchor=(0.5, -0.02), ncol=3, handletextpad=0.3,
                  columnspacing=0.8)
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    return _finish(fig, out)


def transfer_heatmap(M: pd.DataFrame, out: Path, title: str):
    """AUROC matrix, diverging about chance (0.5) with a neutral midpoint."""
    fig, ax = plt.subplots(figsize=(0.46 * len(M) + 2.4, 0.42 * len(M) + 2.0))
    v = M.to_numpy(float)
    lim = max(abs(np.nanmin(v) - 0.5), abs(np.nanmax(v) - 0.5), 0.05)
    im = ax.imshow(v, cmap=DIV_CMAP,
                   norm=TwoSlopeNorm(vcenter=0.5, vmin=0.5 - lim, vmax=0.5 + lim))
    ax.set(xticks=range(len(M.columns)), yticks=range(len(M.index)))
    ax.set_xticklabels(M.columns, rotation=90, fontsize=7)
    ax.set_yticklabels(M.index, fontsize=7)
    ax.set_xlabel("evaluated on", color=INK2)
    ax.set_ylabel("direction fitted on", color=INK2)
    for i in range(len(M.index)):
        for j in range(len(M.columns)):
            if np.isfinite(v[i, j]):
                ax.text(j, i, f"{v[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                        color="#ffffff" if abs(v[i, j] - 0.5) > lim * 0.55 else INK)
    ax.set_title(title, loc="left")
    fig.colorbar(im, ax=ax, shrink=0.75, label="AUROC")
    return _finish(fig, out)


def embedding_by_property(emb, df, out: Path, title: str):
    """One embedding, three colourings: identity-free biophysical properties."""
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.0))
    panels = [
        ("ss3", {"H": CAT[0], "E": CAT[1], "C": CAT[2]}, "DSSP 3-state"),
        ("rotamer", ROT_COLOR, "chi1 rotamer"),
    ]
    for ax, (col, cmap, name) in zip(axes, panels):
        d = df[col].to_numpy()
        for lab, c in cmap.items():
            m = d == lab
            if m.any():
                ax.scatter(emb[m, 0], emb[m, 1], s=1.0, c=c, linewidths=0,
                           alpha=0.4, rasterized=True, label=f"{lab} ({m.sum():,})")
        ax.set_title(name, loc="left")
        ax.set_xticks([]); ax.set_yticks([])
        ax.legend(markerscale=7, fontsize=7, loc="upper right")

    ax = axes[2]
    rsa = np.clip(df.rsa.to_numpy(float), 0, 1)
    sc = ax.scatter(emb[:, 0], emb[:, 1], s=1.0, c=rsa, cmap=SEQ_CMAP,
                    linewidths=0, alpha=0.6, rasterized=True)
    ax.set_title("relative solvent accessibility", loc="left")
    ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(sc, ax=ax, shrink=0.8, label="RSA")

    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    return _finish(fig, out)


def steering_curves(pooled, out: Path, title: str):
    """Dose-response for a latent edit against its matched-norm random control."""
    panels = [("reached_target", "reached target rotamer", (0, 1.02)),
              ("identity_kept", "residue identity preserved", (0, 1.02)),
              ("any_clash", "introduced a steric clash", (0, 1.02))]
    arms = [("direction", CAT[0], "fitted direction"),
            ("random", CAT[1], "random, matched norm")]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.0 * len(panels), 3.3),
                             sharex=True)
    for ax, (col, name, ylim) in zip(axes, panels):
        for arm, colour, label in arms:
            d = pooled[pooled.arm == arm].sort_values("dose")
            ax.plot(d.dose, d[col], color=colour, lw=2, marker="o", ms=5,
                    label=label, zorder=3)
            # direct-label the final point rather than relying on colour alone
            if len(d):
                ax.annotate(f"{d[col].iloc[-1]:.2f}", (d.dose.iloc[-1], d[col].iloc[-1]),
                            xytext=(4, 0), textcoords="offset points", fontsize=8,
                            color=INK, va="center")
        ax.set(xlabel="dose (source-cloud SD along the direction)", ylim=ylim)
        ax.set_title(name, loc="left")
        ax.grid(True, lw=0.5, zorder=0)
    axes[0].set_ylabel("fraction of residues")
    axes[0].legend(fontsize=8, loc="upper left", framealpha=0.95)
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    return _finish(fig, out)
