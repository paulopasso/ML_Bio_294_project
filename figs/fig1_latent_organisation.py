"""Figure 1: rotamer organisation in latent space, before vs after
residue-local canonicalisation.

Source: results/canonicalised.parquet (375 AFDB proteins, the DIRECTION-FITTING
set). The 80 evaluation proteins in results/steering.parquet are disjoint from
these by construction and are asserted disjoint here.

Representative amino acid is chosen by a fixed rule stated in the caption:
maximise the minimum per-class count over the three chi1 rotamer classes
(p/t/m), so the PCA is not dominated by one class. On this set that is SER.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import style as S

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures_talk"

RAW = [f"raw{k}" for k in range(8)]
CAN = [f"can{k}" for k in range(8)]
STATES = ["m", "t", "p"]


def pca2(X):
    """Plain PCA on centred data. Returns scores, explained-variance ratio."""
    Xc = X - X.mean(0)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    evr = s ** 2 / (s ** 2).sum()
    return Xc @ Vt[:2].T, evr[:2], Vt


def main() -> None:
    S.init()
    fit = pd.read_parquet(ROOT / "results/canonicalised.parquet")
    ev = pd.read_parquet(ROOT / "results/steering.parquet")
    assert not (set(fit.pid) & set(ev.pid)), "fitting and evaluation sets overlap"

    # ---- representative amino-acid selection rule
    tab = fit.groupby(["aa3", "rotamer"]).size().unstack(fill_value=0)
    for s in STATES:
        if s not in tab:
            tab[s] = 0
    tab["min3"] = tab[STATES].min(axis=1)
    aa = str(tab["min3"].idxmax())
    g = fit[fit.aa3 == aa]
    counts = {s: int((g.rotamer == s).sum()) for s in STATES}

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.5))
    meta = {"amino_acid": aa, "counts": counts,
            "n_fitting_proteins": int(fit.pid.nunique()),
            "n_residues_plotted": int(len(g)),
            "selection_rule": "argmax over aa3 of min(count(p), count(t), count(m))",
            "panels": {}}

    for ax, cols, label in ((axes[0], RAW, "Before canonicalisation"),
                            (axes[1], CAN, "After canonicalisation")):
        Z = g[cols].to_numpy(float)
        P, evr, _ = pca2(Z)
        for s in STATES:
            m = (g.rotamer == s).to_numpy()
            ax.scatter(P[m, 0], P[m, 1], s=16, alpha=0.55,
                       color=S.ROT[s], edgecolors="none",
                       label=f"$\\chi_1$ = {s}  (n={counts[s]})", zorder=2)
        # class centroids
        cents = {}
        for s in STATES:
            m = (g.rotamer == s).to_numpy()
            c = P[m].mean(0)
            cents[s] = c
            ax.scatter(*c, s=230, marker="o", facecolor=S.ROT[s],
                       edgecolor="white", linewidth=2.4, zorder=5)
            ax.scatter(*c, s=230, marker="o", facecolor="none",
                       edgecolor=S.GRAY_D, linewidth=1.3, zorder=6)

        # difference-of-means steering direction m -> t, drawn in the PCA plane
        d = cents["t"] - cents["m"]
        ax.annotate("", xy=cents["m"] + d, xytext=cents["m"],
                    arrowprops=dict(arrowstyle="-|>,head_width=0.38,head_length=0.8",
                                    color=S.GRAY_D, linewidth=2.6,
                                    shrinkA=0, shrinkB=0), zorder=7)
        sep = float(np.linalg.norm(d))
        ax.text(0.5, 0.045,
                f"m $\\rightarrow$ t centroid separation = {sep:.3f}",
                transform=ax.transAxes, color=S.GRAY_D, fontsize=12.5,
                ha="center", va="bottom", fontweight="bold")

        ax.set_xlabel(f"PC1  ({100*evr[0]:.1f}% var.)")
        ax.set_ylabel(f"PC2  ({100*evr[1]:.1f}% var.)")
        ax.set_title(label, color=S.GRAY_D, pad=10)
        ax.grid(True, color="#EDEDED")
        ax.set_aspect("equal", adjustable="datalim")
        meta["panels"][label] = {
            "pc1_evr": float(evr[0]), "pc2_evr": float(evr[1]),
            "pc1_2_cumulative": float(evr[:2].sum()),
            "centroids": {s: cents[s].tolist() for s in STATES},
            "centroid_sep_m_to_t": float(np.linalg.norm(d)),
        }

    axes[0].legend(loc="best", frameon=False, markerscale=1.6,
                   handletextpad=0.3, borderpad=0.2)
    fig.text(0.5, -0.035,
             f"{aa} residues from {fit.pid.nunique()} AFDB direction-fitting "
             f"proteins (n = {len(g)}); the 80 evaluation proteins are disjoint. "
             f"$\\chi_1$ classes: m = $-60°$, t = $180°$, p = $+60°$ (Dunbrack bins, "
             f"nearest-bin assignment).",
             ha="center", va="top", fontsize=11.5, color=S.GRAY)

    fig.tight_layout()
    paths = S.save(fig, OUT, "fig1_latent_rotamer_organisation")
    (OUT / "fig1_latent_rotamer_organisation.json").write_text(
        json.dumps(meta, indent=2))
    for p in paths:
        print("wrote", p)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
