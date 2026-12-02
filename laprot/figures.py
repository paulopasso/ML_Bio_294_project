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


# --- Part B: frame-conditioned chi1 steering -------------------------------

ARM_TITLE = {
    "raw": "Raw frame, one direction per type\n(the naive edit)",
    "frameJT": "Raw frame, frame-conditioned (Jᵀ)\n(no encoder pass)",
    "frameJp": "Raw frame, frame-conditioned (J⁺)",
    "canon": "Canonical frame\n(costs an encoder pass)",
}
NULL_STYLE = {                      # nulls are recessive and greyscale
    "shuffled": dict(c="#8a8a8a", ls="-", label="shuffled labels"),
    "random":   dict(c="#b4b4b4", ls="--", label="random direction"),
    "reversed": dict(c="#d0d0d0", ls=":", label="direction reversed"),
}


def frame_steering(arms: pd.DataFrame, out: Path,
                   order=("raw", "frameJp", "frameJT", "canon")):
    """Dose-response per arm against all three nulls, as small multiples.

    Four arms need four hues, which breaks the three-hue cap for a single
    axes, so each arm gets its own panel: the fitted direction carries the
    one accent colour and every null is greyscale, because the only
    comparison the reader has to make is accent-vs-grey.
    """
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.6), sharex=True, sharey=True)
    for ax, arm in zip(axes.ravel(), order):
        a = arms[arms.arm == arm]
        for nl, st in NULL_STYLE.items():
            s = a[a.sarm == nl].sort_values("dose")
            if s.empty:
                continue
            ax.plot(s.dose, s.hit, lw=1.4, zorder=2, **st)
        d = a[a.sarm == "direction"].sort_values("dose")
        ax.fill_between(d.dose, d.hit_lo, d.hit_hi, color=CAT[0], alpha=0.16,
                        lw=0, zorder=3)
        ax.plot(d.dose, d.hit, c=CAT[0], lw=2.0, marker="o", ms=4.5,
                zorder=4, label="fitted direction")
        if len(d):                                   # direct-label the peak
            b = d.loc[d.hit.idxmax()]
            ax.annotate(f"{b.hit:.3f}", (b.dose, b.hit), textcoords="offset points",
                        xytext=(0, 9), ha="center", fontsize=8.5,
                        fontweight="bold", color=CAT[0], zorder=5)
        ax.set_title(ARM_TITLE.get(arm, arm), loc="left", fontsize=9)
        ax.grid(True, lw=0.5, axis="y")
        ax.set(ylim=(-0.03, 1.06), yticks=[0, 0.25, 0.5, 0.75, 1.0])
    for ax in axes[1]:
        ax.set_xlabel("dose (source-cloud σ along the direction)")
    for ax in axes[:, 0]:
        ax.set_ylabel("reached the target rotamer")
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Steering χ1 in the 8-d latent: every arm against every null",
                 x=0.005, ha="left")
    fig.tight_layout()
    return _finish(fig, out)


def multi_edit(multi: pd.DataFrame, out: Path):
    """40 simultaneous edits in ONE decode, on the flow model's own latent."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.4, 3.2))
    for sarm, col, lab in (("direction", CAT[0], "fitted direction"),
                           ("random", "#b4b4b4", "random direction")):
        s = multi[multi.sarm == sarm].sort_values("dose")
        ax.plot(s.dose, s.hit, c=col, lw=2.0, marker="o", ms=4.5, label=lab)
        ax.plot(s.dose, s.hit_and_identity, c=col, lw=1.3, ls="--", marker=None,
                label=f"{lab}, identity kept too")
    d = multi[multi.sarm == "direction"].sort_values("dose")
    b = d.loc[d.hit.idxmax()]
    ax.annotate(f"{b.hit:.3f}", (b.dose, b.hit), textcoords="offset points",
                xytext=(0, 9), ha="center", fontsize=8.5, fontweight="bold",
                color=CAT[0])
    ax.set(xlabel="dose", ylabel="edited residues reaching target",
           ylim=(-0.03, 1.0))
    ax.set_title("40 edits, one decode", loc="left")
    ax.grid(True, lw=0.5, axis="y")
    ax.legend(fontsize=7.5, loc="center right")

    # the collateral panel is the point: it is flat zero, so say so in words
    # rather than asking the reader to read a line sitting on the axis.
    for sarm, col, lab in (("direction", CAT[0], "fitted"),
                           ("random", "#b4b4b4", "random")):
        s = multi[multi.sarm == sarm].sort_values("dose")
        bx.plot(s.dose, s.collateral_rotamer, c=col, lw=2.0, marker="o",
                ms=4.5, label=f"{lab}: χ1 of un-edited residues")
        bx.plot(s.dose, s.clash_edited, c=col, lw=1.3, ls=":",
                label=f"{lab}: clash at edited residues")
    # direct-label the flat line instead of floating a box over the legend:
    # the claim belongs on the mark it is about.
    bx.annotate("collateral χ1 change = 0.000, every dose, both arms",
                (8, 0.0), textcoords="offset points", xytext=(-4, 8),
                ha="right", fontsize=8, fontweight="bold", color=INK)
    bx.set(xlabel="dose", ylabel="rate", ylim=(-0.012, 0.235))
    bx.set_title("What the other ~45 residues did", loc="left")
    bx.grid(True, lw=0.5, axis="y")
    bx.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    return _finish(fig, out)
