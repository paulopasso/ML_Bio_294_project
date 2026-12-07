"""Figure 3 (talk v2): "Why does canonicalization help?"

LEFT HALF  — SCHEMATIC. Two copies of the same local residue conformation
sitting in two differently oriented global protein contexts: identical local
geometry, different coordinates. Below, the same two after being rotated into
their own N-CA-C local frames: now identical. Nothing in the left half is a
measurement; the protein outlines are invented blobs.

RIGHT HALF — MEASURED. Our actual before/after PCA of the per-residue latent,
for serine. This reuses the data pipeline and the documented selection rule of
figs/fig1_latent_organisation.py verbatim:
  * data: results/canonicalised.parquet, the 375-protein AFDB DIRECTION-FITTING
    set; the 80 evaluation proteins in results/steering.parquet are asserted
    disjoint, exactly as fig1 does;
  * representative amino acid chosen by argmax over residue types of
    min(count(p), count(t), count(m)) -> SER;
  * plain PCA (SVD on centred data) of the 8-dim latent, raw vs canonicalised;
  * the quoted "separation" is the Euclidean distance between the m and t class
    centroids in the 2-D PCA plane of that panel, as in fig1.

Usage:  python figs2/fig3_canonicalisation.py [outdir]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "figs"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import style as S  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures_talk/v2"

RAW = [f"raw{k}" for k in range(8)]
CAN = [f"can{k}" for k in range(8)]
STATES = ["m", "t", "p"]
TINT = "#FAF7F2"
XDIV = 0.498            # figure-x of the divider between the two halves


# --------------------------------------------------------------- measured
def pca2(X):
    """Plain PCA on centred data. Returns scores, explained-variance ratio."""
    Xc = X - X.mean(0)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    evr = s ** 2 / (s ** 2).sum()
    return Xc @ Vt[:2].T, evr[:2]


def measured_panel(ax, g, cols, counts, title, show_legend):
    Z = g[cols].to_numpy(float)
    P, evr = pca2(Z)
    for s in STATES:
        m = (g.rotamer == s).to_numpy()
        ax.scatter(P[m, 0], P[m, 1], s=18, alpha=0.55, color=S.ROT[s],
                   edgecolors="none", zorder=2,
                   label=f"$\\chi_1$ = {s}  (n={counts[s]})")
    cents = {}
    for s in STATES:
        m = (g.rotamer == s).to_numpy()
        c = P[m].mean(0)
        cents[s] = c
        ax.scatter(*c, s=250, marker="o", facecolor=S.ROT[s],
                   edgecolor="white", linewidth=2.4, zorder=5)
        ax.scatter(*c, s=250, marker="o", facecolor="none",
                   edgecolor=S.GRAY_D, linewidth=1.3, zorder=6)
    d = cents["t"] - cents["m"]
    sep = float(np.linalg.norm(d))
    ax.set_xlabel(f"PC1  ({100 * evr[0]:.1f}% var.)", fontsize=14)
    ax.set_ylabel(f"PC2  ({100 * evr[1]:.1f}% var.)", fontsize=14)
    ax.set_title(title, color=S.BLACK, fontsize=16.5,
                 pad=34 if show_legend else 8)
    ax.grid(True, color="#EDEDED")
    ax.set_aspect("equal", adjustable="datalim")
    if show_legend:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
                  frameon=False, markerscale=1.9, handletextpad=0.25,
                  borderpad=0.0, fontsize=13.5, columnspacing=1.6)
    return dict(pc1_evr=float(evr[0]), pc2_evr=float(evr[1]),
                centroid_sep_m_to_t=sep,
                centroids={s: cents[s].tolist() for s in STATES})


# -------------------------------------------------------------- schematic
# a generic residue, drawn from hand-set 2-D coordinates: SCHEMATIC, not data
RES = {"N": (-0.95, 0.55), "CA": (0.0, 0.0), "C": (0.95, 0.55),
       "CB": (0.12, -1.05), "CG": (1.12, -1.62)}
RES_BB = [("N", "CA"), ("CA", "C")]
RES_SC = [("CA", "CB"), ("CB", "CG")]


def rot2(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[c, -s], [s, c]])


def place(angle, origin, scale=1.0):
    R = rot2(angle) * scale
    return {k: R @ np.array(v) + np.asarray(origin) for k, v in RES.items()}


def draw_residue(ax, pos, colour=S.ORANGE, lw=5.0, dot=90, z=4, alpha=1.0):
    for a, b in RES_BB:
        ax.plot(*zip(pos[a], pos[b]), "-", color=S.GRAY, lw=lw, alpha=alpha,
                solid_capstyle="round", zorder=z)
    for a, b in RES_SC:
        ax.plot(*zip(pos[a], pos[b]), "-", color=colour, lw=lw, alpha=alpha,
                solid_capstyle="round", zorder=z)
    P = np.array([pos[k] for k in ("CB", "CG")])
    ax.scatter(P[:, 0], P[:, 1], s=dot, color=colour, edgecolors="white",
               linewidths=1.4, zorder=z + 1, alpha=alpha)
    Q = np.array([pos[k] for k in ("N", "CA", "C")])
    ax.scatter(Q[:, 0], Q[:, 1], s=dot * 0.7, color=S.GRAY_D,
               edgecolors="white", linewidths=1.2, zorder=z + 1, alpha=alpha)


def blob(ax, centre, radius, seed, angle):
    rng = np.random.default_rng(seed)
    phi = np.linspace(0, 2 * np.pi, 400)
    r = radius * (1.0 + 0.17 * np.sin(3 * phi + rng.uniform(0, 6))
                  + 0.11 * np.cos(5 * phi + rng.uniform(0, 6))
                  + 0.07 * np.sin(7 * phi + rng.uniform(0, 6)))
    xy = np.stack([r * np.cos(phi + np.radians(angle)),
                   r * np.sin(phi + np.radians(angle))], 1) + np.asarray(centre)
    ax.fill(xy[:, 0], xy[:, 1], color="#E6E2DA", zorder=0)
    ax.plot(xy[:, 0], xy[:, 1], "-", color=S.GRAY_L, lw=1.8, zorder=1)


def frame_axes(ax, origin, angle, length=1.25, colour=S.GRAY, lw=2.0,
               labels=None, fs=12):
    R = rot2(angle)
    for k, (vec, lab) in enumerate(zip((np.array([1.0, 0.0]),
                                        np.array([0.0, 1.0])),
                                       labels or ("", ""))):
        v = R @ vec * length
        ax.annotate("", xy=np.asarray(origin) + v, xytext=origin,
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.5",
                                    color=colour, lw=lw, shrinkA=0, shrinkB=0),
                    zorder=6)
        if lab:
            p = np.asarray(origin) + v * 1.22
            ax.text(p[0], p[1], lab, fontsize=fs, color=colour,
                    ha="center", va="center", zorder=6)


def schematic(ax):
    """Both halves of the conceptual story in one tall axes."""
    ax.set_facecolor("none")
    ax.set_axis_off()
    ax.set_xlim(-6.4, 6.4)
    ax.set_ylim(-6.6, 6.2)
    ax.set_aspect("equal")

    # ---- scene 1: the same residue in two differently oriented proteins
    for cx, ang, seed, lab in ((-3.2, 0, 3, "protein A"), (3.2, 118, 11, "protein B")):
        blob(ax, (cx, 3.3), 1.95, seed, ang)
        draw_residue(ax, place(ang, (cx, 3.2), 0.95))
        ax.text(cx, 5.55, lab, ha="center", va="bottom", fontsize=15,
                color=S.GRAY_D, fontweight="bold")
    ax.annotate("", xy=(0.8, 3.3), xytext=(-0.8, 3.3),
                arrowprops=dict(arrowstyle="<|-|>,head_width=0.26,head_length=0.55",
                                color=S.GRAY_D, lw=2.0, shrinkA=0, shrinkB=0))
    ax.text(0.0, 3.7, "same local\nconformation", ha="center", va="bottom",
            fontsize=13.5, color=S.GRAY_D)
    frame_axes(ax, (-5.95, 0.75), 0.0, length=0.8, colour=S.GRAY_L,
               labels=("x", "y"), fs=11)
    ax.text(-5.95, 0.25, "one global frame", ha="left", va="top",
            fontsize=11.5, color=S.GRAY)
    ax.text(0.9, 1.0, "$\\Rightarrow$ the same side chain\n"
                      "     gets different coordinates",
            ha="center", va="center", fontsize=15, color=S.BLACK)

    # ---- the operation
    ax.annotate("", xy=(0.0, -1.55), xytext=(0.0, -0.35),
                arrowprops=dict(arrowstyle="-|>,head_width=0.34,head_length=0.75",
                                color=S.GREEN_D, lw=3.0, shrinkA=0, shrinkB=0))
    ax.text(0.35, -0.95, "rotate every residue into\nits own N–C$\\alpha$–C frame",
            ha="left", va="center", fontsize=14.5, color=S.GREEN_D)

    # ---- scene 2: both copies, superimposed, in the local frame
    p = place(0, (1.9, -4.1), 1.4)
    draw_residue(ax, p, colour=S.GRAY_L, lw=13.0, dot=0, z=2)
    draw_residue(ax, p, colour=S.ORANGE, lw=5.0, dot=115, z=4)
    frame_axes(ax, p["CA"], 0, length=1.55, colour=S.GREEN_D, lw=2.2,
               labels=("", ""))
    ax.text(p["CA"][0] + 1.85, p["CA"][1] + 0.15, "N–C$\\alpha$–C\nlocal frame",
            fontsize=13, color=S.GREEN_D, ha="left", va="center")
    ax.text(-6.2, -4.0, "copy from A and copy\nfrom B now land on\n"
                        "exactly the same\ncoordinates — then\nwe re-encode",
            fontsize=14, color=S.GRAY_D, ha="left", va="center")


# ------------------------------------------------------------------- main
def main():
    S.init()
    fit = pd.read_parquet(ROOT / "results/canonicalised.parquet")
    ev = pd.read_parquet(ROOT / "results/steering.parquet")
    assert not (set(fit.pid) & set(ev.pid)), "fitting and evaluation sets overlap"

    tab = fit.groupby(["aa3", "rotamer"]).size().unstack(fill_value=0)
    for s in STATES:
        if s not in tab:
            tab[s] = 0
    tab["min3"] = tab[STATES].min(axis=1)
    aa = str(tab["min3"].idxmax())
    g = fit[fit.aa3 == aa]
    counts = {s: int((g.rotamer == s).sum()) for s in STATES}

    fig = plt.figure(figsize=(15.4, 9.0))
    fig.add_artist(Rectangle((0.0, 0.0), XDIV, 1.0, transform=fig.transFigure,
                             facecolor=TINT, edgecolor="none", zorder=-10))
    fig.add_artist(Line2D([XDIV, XDIV], [0.015, 0.985],
                          transform=fig.transFigure, color=S.GRAY,
                          lw=1.8, zorder=10))

    gs = fig.add_gridspec(2, 2, left=0.02, right=0.975, top=0.845,
                          bottom=0.145, wspace=0.26, hspace=0.42,
                          width_ratios=[1.0, 0.92])
    ax_s = fig.add_subplot(gs[:, 0])
    ax_mt = fig.add_subplot(gs[0, 1])
    ax_mb = fig.add_subplot(gs[1, 1])

    schematic(ax_s)
    meta_raw = measured_panel(ax_mt, g, RAW, counts,
                              "Raw latent — the three classes overlap", True)
    meta_can = measured_panel(ax_mb, g, CAN, counts,
                              "After canonicalisation — they separate", False)
    for ax, m in ((ax_mt, meta_raw), (ax_mb, meta_can)):
        ax.text(0.98, 0.04,
                f"m $\\rightarrow$ t centroid separation = "
                f"{m['centroid_sep_m_to_t']:.3f}",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=14, color=S.BLACK, fontweight="bold")

    # half headers
    fig.text(0.25, 0.985, "What canonicalisation does",
             ha="center", va="top", fontsize=18.5, color=S.BLACK,
             fontweight="bold")
    fig.text(0.75, 0.985, f"What it buys us  ({aa}, n = {len(g)})",
             ha="center", va="top", fontsize=18.5, color=S.BLACK,
             fontweight="bold")
    fig.text(0.012, 0.014, "SCHEMATIC", ha="left", va="bottom",
             fontsize=11, color=S.GRAY, fontweight="bold")
    fig.text(0.75, 0.058,
             f"Measured. {aa} residues of {fit.pid.nunique()} AFDB "
             f"direction-fitting proteins (m {counts['m']} / t {counts['t']} / "
             f"p {counts['p']}); the 80\nevaluation proteins are disjoint. "
             f"{aa} chosen by argmax of min(n$_p$, n$_t$, n$_m$).",
             ha="center", va="top", fontsize=11.5, color=S.GRAY)

    paths = S.save(fig, OUT, "fig3_canonicalisation")
    meta = dict(
        amino_acid=aa, counts=counts, n_residues=int(len(g)),
        n_fitting_proteins=int(fit.pid.nunique()),
        n_evaluation_proteins=int(ev.pid.nunique()),
        selection_rule="argmax over aa3 of min(count(p), count(t), count(m))",
        disjointness_asserted=True,
        panels={"raw": meta_raw, "canonicalised": meta_can},
        left_half="schematic, no data")
    (OUT / "fig3_canonicalisation.json").write_text(json.dumps(meta, indent=2))
    for p in paths:
        print("wrote", p)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
