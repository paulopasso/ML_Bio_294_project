"""Figure 6a (talk v2): the chemistry / foldability trade-off, stripped.

Three latent sampling temperatures, each one point. x = surface hydrophobic
enrichment (chemical realism, measured on GENERATED structures). y =
computational co-designability (PREDICTED folding quality: scTM_indexed >= 0.80
AND mean pLDDT >= 70, on the model's own co-generated sequence refolded with
facebook/esmfold_v1).

Simplification of figs/fig5_tradeoff.py (left panel), but the chemistry
selection is CORRECTED. The old filter was

    bb_noise == 0.1 and not arm.contains("PILOT|FINAL")

which (a) does not exclude `stage == "exploratory"`, so it pooled the canonical
bank with single-seed tuning runs, (b) does not restrict length, so the
eta_z = 1.5 point mixed L = 128 with L = 200, and (c) excluded the arm
`bb0.1_lat1.5_FINAL` -- which scripts/a3_parents.py aliases to
`etaz1.5_a3bank`, i.e. it is the SAME 30 structures whose co-designability is
plotted on the y axis. a3_parents.py states that no arm's proteins may be
pooled across stages.

Corrected selection: one stage, one length, matched n and seeds for all three
points.

    eta_z 0.1  bb0.1_lat0.1        stage canonical  L 128  n 30  seeds 0,1,2
    eta_z 1.0  bb0.1_lat1          stage canonical  L 128  n 30  seeds 0,1,2
    eta_z 1.5  bb0.1_lat1.5_FINAL  stage final      L 128  n 30  seeds 0,1,2

There is NO canonical eta_z = 1.5 arm; `final` is a3_gen.py's frozen-config run
at canonical footing (same L, nsteps and n per seed), and it is the bank the
co-designability point was measured on, so it is the matched choice.

Old vs new: 0.1547 -> 0.1607, 0.4890 -> 0.4871, 0.6691 -> 0.5792. The eta_z 1.5
point moves materially, from above the AFDB reference to just below the crystal
reference.

DIRECTION, which several repo write-ups state backwards: surf_ratio is
NON-MONOTONE. Natural proteins sit at 0.59 (crystal) / 0.65 (AFDB); the default
model sits LOW at 0.16, i.e. it UNDER-exposes hydrophobics. More latent noise
pushes exposure UP toward nature, and costs predicted foldability.

Natural references are the n = 90 crystal / n = 90 AFDB pair from
results/a6_reproduce.parquet (`sr_rsa`, the project surf_ratio definition,
RSA > 0.5), the same pair figure 4 uses. The n = 30 set in
results/a5_proteins.parquet gives 0.5946 / 0.6457, which agrees.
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

import matplotlib.pyplot as plt
import style as S

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures_talk/v2"
U1, U2 = 0.80, 70.0

# eta_z -> (designability arm, chemistry arm, chemistry stage)
ARMS = {0.1: ("B0_default", "bb0.1_lat0.1", "canonical"),
        1.0: ("highnoise_global_1.0", "bb0.1_lat1", "canonical"),
        1.5: ("etaz1.5_a3bank", "bb0.1_lat1.5_FINAL", "final")}
LEN = 128


def main() -> None:
    S.init()
    meta = {
        "script": "figs2/fig6a_tradeoff.py",
        "derived_from": "figs/fig5_tradeoff.py (left panel), chemistry "
                        "selection corrected",
        "codesignability_definition":
            f"scTM_indexed >= {U1} AND mean pLDDT >= {U2:.0f} (both required), "
            f"model's own co-generated sequence refolded with "
            f"facebook/esmfold_v1. PREDICTED, not experimental.",
        "chemistry_metric": "surf_ratio, RSA > 0.5, on GENERATED structures",
        "chemistry_selection": f"one stage, L = {LEN}, seeds 0/1/2, n = 30 per "
                               f"point; see module docstring for the bug in "
                               f"the old filter",
        "yield_side": "REFOLDED ESMFold predictions "
                      "(results/a2_designability.parquet)",
        "excluded": "MPNN-redesigned arms (B4_mpnn, mpnn_highnoise, "
                    "mpnn_etaz1.5) and rep_hyd6: these change the sequence.",
        "superseded_values": {"old_surf_ratio": [0.1547, 0.4890, 0.6691],
                              "old_n_chem": [46, 38, 16]},
    }

    des = pd.read_parquet(ROOT / "results/a2_designability.parquet")
    des["usable"] = (des.scTM_indexed >= U1) & (des.plddt_mean >= U2)
    sweep = pd.read_parquet(ROOT / "results/a3_noise_sweep.parquet")

    pts = []
    for t, (darm, carm, stage) in ARMS.items():
        d = des[des.arm == darm]
        cod, clo, chi = S.cluster_boot(d.usable.to_numpy(float),
                                       d.seed.to_numpy(), seed=5)
        ch = sweep[(sweep.arm == carm) & (sweep.stage == stage)
                   & (sweep.L == LEN)]
        sr, slo, shi = S.iid_boot(ch.surf_ratio.to_numpy(float), seed=5)
        pts.append(dict(eta=t, des_arm=darm, chem_arm=carm, chem_stage=stage,
                        cod=cod, cod_lo=clo, cod_hi=chi,
                        n_structures=int(len(d)), n_seeds=int(d.seed.nunique()),
                        sr=sr, sr_lo=slo, sr_hi=shi, n_chem=int(len(ch)),
                        chem_seeds=sorted(int(s) for s in set(ch.seed))))
    P = pd.DataFrame(pts).sort_values("eta").reset_index(drop=True)
    meta["points"] = P.round(4).to_dict("records")

    fig, ax = plt.subplots(figsize=(11.0, 7.8))

    ax.plot(P.sr, P.cod, "-", color=S.GRAY, lw=2.4, zorder=2)
    ax.errorbar(P.sr, P.cod, xerr=[P.sr - P.sr_lo, P.sr_hi - P.sr],
                yerr=[P.cod - P.cod_lo, P.cod_hi - P.cod], fmt="o",
                color=S.GREEN, markersize=16, markerfacecolor="white",
                markeredgewidth=3.2, capsize=6, lw=2.2, zorder=4)

    # one label per point, in data coordinates BEYOND the error-bar cap
    lab = {0.1: (P.sr_hi[0] + 0.022, 0.955, "left", "center"),
           1.0: (P.sr_lo[1] - 0.025, 0.470, "right", "top"),
           1.5: (P.sr_hi[2] + 0.028, 0.200, "left", "center")}
    for _, r in P.iterrows():
        x, y, ha, va = lab[r.eta]
        ax.text(x, y, f"$\\eta_z$ = {r.eta:g}\n{r.cod:.0%}", ha=ha, va=va,
                fontsize=20, color=S.BLACK, fontweight="bold",
                linespacing=1.35, zorder=5)

    # natural references: the n = 90 pair, as in figure 4
    a6 = pd.read_parquet(ROOT / "results/a6_reproduce.parquet")
    for name, arm, c, ls, ha in (("crystal", "experimental", S.GRAY_D, "--",
                                  "right"),
                                 ("AFDB", "afdb", S.ORANGE, ":", "left")):
        g = a6[a6.arm == arm]
        v = float(g.sr_rsa.mean())
        ax.axvline(v, color=c, ls=ls, lw=2.2, zorder=1)
        ax.text(v, 0.72, f"{name}  " if ha == "right" else f"  {name}",
                color=c, fontsize=15, ha=ha, va="center", rotation=90,
                transform=ax.get_xaxis_transform())
        meta[f"natural_{arm}_sr_rsa"] = round(v, 4)
        meta[f"natural_{arm}_n"] = int(len(g))
    ax.text(float(a6[a6.arm == "afdb"].sr_rsa.mean()), 0.955,
            "  natural proteins", color=S.GRAY_D, fontsize=16, ha="left",
            va="center", transform=ax.get_xaxis_transform())

    # direction of travel, drawn clear of the curve and of every label
    ax.annotate("", xy=(0.335, 0.150), xytext=(0.115, 0.470),
                arrowprops=dict(arrowstyle="-|>,head_width=0.34,head_length=0.7",
                                color=S.ORANGE, lw=3.2, shrinkA=0, shrinkB=0,
                                connectionstyle="arc3,rad=0.17"))
    ax.text(0.075, 0.060, "more latent noise", fontsize=19, color=S.ORANGE,
            ha="left", va="center", fontweight="bold")

    ax.set_xlabel("Surface hydrophobic enrichment  (RSA > 0.5)\n"
                  "generated structures, n = 30 per point", fontsize=17)
    ax.set_ylabel("Computational co-designability\n"
                  f"scTM$_{{indexed}}\\geq${U1} AND pLDDT$\\geq${U2:.0f}",
                  fontsize=17)
    ax.set_xlim(0.045, 0.90)
    ax.set_ylim(0.0, 1.08)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.tick_params(labelsize=15)
    S.yonly(ax)
    ax.set_title("Chemical realism is bought with predicted foldability",
                 loc="left", color=S.BLACK, fontsize=20, pad=16)

    ax.text(0.0, -0.215,
            "ESMFold refold of the model's own sequence — predicted, not "
            "measured.  n = 100 / 100 / 30 structures over 10 / 10 / 3 seeds.",
            transform=ax.transAxes, fontsize=13, color=S.GRAY, va="top")

    fig.tight_layout(rect=(0, 0.055, 1, 1))
    paths = S.save(fig, OUT, "fig6a_tradeoff")
    (OUT / "fig6a_tradeoff.json").write_text(
        json.dumps(meta, indent=2, default=float))
    for p in paths:
        print("wrote", p)
    print(P.round(4).to_string())


if __name__ == "__main__":
    main()
