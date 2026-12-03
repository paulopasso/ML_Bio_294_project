#!/usr/bin/env python
"""Publication figures for the quality-diversity frontier.

Fig 1  the frontier: designability (scTM) vs identity-free chemical diversity,
       with natural references and the joint usable-design rate as marker size.
Fig 2  the joint usable-design rate with protein-level bootstrap CIs, against
       the deposited-crystal reference.

Reads results/coord_joint_yield{,_rows}.parquet. U3 is NOT yet applied; the
figure says so on its face so a reader cannot mistake it for the final number.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from pathlib import Path

LBL = {"comb_i0": "high-noise + MPNN\n(combination)", "comb_i1": "combination (seq 2)",
       "b4_i0": "MPNN on default\n(strongest baseline)", "b4_i1": "MPNN default (seq 2)",
       "high": "high latent noise\n(no redesign)", "b0": "default La-Proteina"}
COL = {"comb_i0": "#1b7837", "comb_i1": "#7fbf7b", "b4_i0": "#2166ac",
       "b4_i1": "#92c5de", "high": "#d6604d", "b0": "#4d4d4d"}


def main():
    T = pd.read_parquet("results/coord_joint_yield.parquet")
    M = pd.read_parquet("results/coord_joint_yield_rows.parquet")
    Path("figures").mkdir(exist_ok=True)
    gen = T[T.arm.isin(LBL)].copy()

    # ---- Fig 1: the frontier ----
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    for _, r in gen.iterrows():
        a = r.arm
        ax.scatter(r.patch_free, r.scTM, s=90 + 1500 * r.usable,
                   color=COL[a], alpha=.82, edgecolor="k", lw=.9, zorder=3)
        dy = -.016 if a in ("comb_i1", "b4_i1") else .012
        ax.annotate(f"{LBL[a]}\n{r.usable_n:.0f}/{r.n:.0f} usable",
                    (r.patch_free, r.scTM), textcoords="offset points",
                    xytext=(0, 14 if dy > 0 else -30), ha="center", fontsize=8.1)
    for ref, c, ls in (("crystal", "#542788", "--"), ("afdb", "#8073ac", ":")):
        row = T[T.arm.str.startswith(ref)]
        if len(row):
            ax.axvline(row.patch_free.iloc[0], color=c, ls=ls, lw=1.3, zorder=1)
            ax.text(row.patch_free.iloc[0], .60, f" {ref} = {row.patch_free.iloc[0]:.1f}",
                    color=c, rotation=90, va="bottom", fontsize=8.4)
    ax.axhline(.8, color="grey", ls="-.", lw=1, zorder=1)
    ax.text(.3, .807, "U1 threshold: scTM = 0.8", color="grey", fontsize=8)
    ax.set_xlabel("chemical diversity: identity-free largest hydrophobic patch\n"
                  "(virtual-CB burial; relabelling cannot move it)")
    ax.set_ylabel("designability: ESMFold scTM (residue-indexed)")
    ax.set_title("La-Proteina quality-diversity frontier\n"
                 "marker area $\\propto$ joint usable-design rate", fontsize=11.5)
    ax.set_xlim(2.5, 17.5); ax.set_ylim(.58, 1.02)
    ax.grid(alpha=.22, zorder=0)
    ax.text(.99, .015, "U3 (per-protein geometry) not yet applied — counts can only fall",
            transform=ax.transAxes, ha="right", fontsize=7.4, style="italic", color="#555")
    fig.text(0.5, 0.965, "SUPERSEDED — this figure shows the RETRACTED framing. "
              "Kept as the record; see fig5_suppression.png.",
              ha="center", fontsize=9.2, color="#b2182b", fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.35", fc="#fdeaea", ec="#b2182b", lw=1.0))
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig("figures/fig1_frontier.png", dpi=200)

    # ---- Fig 2: usable rate with CIs ----
    order = gen.sort_values("usable")
    fig2, ax2 = plt.subplots(figsize=(7.0, 4.2))
    y = np.arange(len(order))
    ax2.barh(y, order.usable, color=[COL[a] for a in order.arm],
             alpha=.85, edgecolor="k", lw=.8)
    ax2.errorbar(order.usable, y,
                 xerr=[order.usable - order.lo, order.hi - order.usable],
                 fmt="none", ecolor="k", capsize=3.5, lw=1.1)
    for i, (_, r) in enumerate(order.iterrows()):
        ax2.text(r.hi + .015, i, f"{r.usable_n:.0f}/{r.n:.0f}", va="center", fontsize=8.6)
    cr = T[T.arm.str.startswith("crystal")]
    if len(cr):
        ax2.axvline(cr.usable.iloc[0], color="#542788", ls="--", lw=1.4)
        ax2.text(cr.usable.iloc[0], len(order) - .35,
                 f" deposited crystals = {cr.usable.iloc[0]:.2f}",
                 color="#542788", fontsize=8.4)
    ax2.set_yticks(y)
    ax2.set_yticklabels([LBL[a].replace("\n", " ") for a in order.arm], fontsize=8.6)
    ax2.set_xlabel("joint usable-design rate  (U1 scTM$\\geq$0.8, U2 pLDDT$\\geq$70,\n"
                   "U4 identity-free patch$\\geq$6, U5 SAP in natural range)")
    ax2.set_title("Joint usable-design yield, protein-level bootstrap 95% CI", fontsize=11)
    ax2.set_xlim(0, 1.05); ax2.grid(axis="x", alpha=.22)
    ax2.text(.99, -.30, "combination vs strongest baseline: Fisher p = 0.19 at n=30 — NOT significant",
             transform=ax2.transAxes, ha="right", fontsize=7.6, style="italic", color="#a00")
    fig2.text(0.5, 0.965, "SUPERSEDED — this figure shows the RETRACTED framing. "
              "Kept as the record; see fig5_suppression.png.",
              ha="center", fontsize=9.2, color="#b2182b", fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.35", fc="#fdeaea", ec="#b2182b", lw=1.0))
    fig2.tight_layout(rect=[0, 0, 1, 0.945])
    fig2.savefig("figures/fig2_usable_yield.png", dpi=200)
    print("wrote figures/fig1_frontier.png, figures/fig2_usable_yield.png")


if __name__ == "__main__":
    main()
