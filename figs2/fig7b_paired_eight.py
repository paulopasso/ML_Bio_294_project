"""Figure 7b (talk v2): the targeted rotamer search, eight proteins, paired.

Simplification of figs/fig6_sidechain.py panel A: one before/after plot, bigger
type, nothing else.

Data: results/cf/cf8_phaseB2.parquet, arms P0 (generated baseline, eta_z = 1.0
bank) and T (target-directed rotamer search, SR_TARGET = 0.649). Metric
surf_ratio. Crystal reference: results/cf/cf7_cycle.parquet arm "nat"
(8 natural proteins).

THE EXPERIMENTAL UNIT IS THE PROTEIN, ONE ROW PER PROTEIN. Arm T has TWO rows
per protein (two search initialisations, init = 0 and 1); arm P0 has one. The
PREREGISTERED reduction is scripts/cf9_phaseB2_analyse.py `pick()`, which takes
one row per protein by `groupby("prot").obj_score.idxmax()`. This figure uses
that reduction.

  +0.1950, 7 of 8 improved   <- pick(), preregistered.  PLOTTED.
  +0.2061, 8 of 8 improved   <- both inits averaged. This is what the old
                                figs/fig6_sidechain.py:66 produced, because
                                `pivot_table` silently applied aggfunc="mean"
                                over the two inits.
  +0.1950 / +0.2171          <- init 0 alone / init 1 alone.
  +0.2061, 15 of 16 ROWS     <- pooled over rows. Identical to the both-inits
                                mean, because the design is balanced (2 T rows
                                and 1 P0 row per protein). So the 0.195/0.206
                                split is NOT per-protein-means vs pooled-rows.

The whole +0.0111 gap is protein 4. Its P0 value is 0.6957, already ABOVE arm
T's own target cap SR_TARGET = 0.649, so under init 0 the search correctly made
no move: delta exactly 0.0, which is why 7 of 8 and not 8 of 8. Init 1 moved it
to 0.8182, overshooting the target by +0.1225; averaging the two inits
manufactures an eighth "improvement" out of that overshoot.

A CAVEAT ON pick() ITSELF: for arm T, obj_score is saturated at 0.649 in all 16
rows, so idxmax is a pure tie-break and always returns init 0. The T numbers
are therefore "init 0", not "best of two". That is fine here -- selection is on
the search objective, never on the evaluation metric -- but it should not be
described as a best-of-two search.

THE MEAN IS PULLED BY ONE PROTEIN: protein 2 goes 0.170 -> 0.756. The median
paired gain is +0.133. Both are on the figure.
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
NB = 20000


def paired_boot(d, n=NB, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    bs = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), *np.percentile(bs, [2.5, 97.5])


def main() -> None:
    S.init()
    b2 = pd.read_parquet(ROOT / "results/cf/cf8_phaseB2.parquet")
    cyc = pd.read_parquet(ROOT / "results/cf/cf7_cycle.parquet")

    sel = b2[b2.arm.isin(["P0", "T"])]
    p0 = sel[sel.arm == "P0"].set_index("prot").surf_ratio.sort_index()

    # the preregistered reduction, scripts/cf9_phaseB2_analyse.py pick()
    tg = sel[sel.arm == "T"]
    tpick = tg.loc[tg.groupby("prot").obj_score.idxmax()]
    picked_init = sorted(set(int(i) for i in tpick.init))
    tsr = tpick.set_index("prot").surf_ratio.sort_index()
    piv = pd.DataFrame({"P0": p0, "T": tsr})
    d = (piv["T"] - piv["P0"]).to_numpy(float)
    m, lo, hi = paired_boot(d)
    med = float(np.median(d))
    nat = float(cyc[cyc.arm == "nat"].surf_ratio.mean())

    # the audited alternatives, recorded in the sidecar, not plotted
    alt = {}
    both = sel.pivot_table(index="prot", columns="arm", values="surf_ratio")
    db = (both["T"] - both["P0"])
    alt["both_inits_averaged"] = dict(
        delta=round(float(db.mean()), 4), n_improved=int((db > 0).sum()), n=8,
        note="what figs/fig6_sidechain.py produced via pivot_table's default "
             "aggfunc='mean'")
    for i in (0, 1):
        ti = sel[(sel.arm == "T") & (sel.init == i)].set_index("prot").surf_ratio
        di = (ti.sort_index() - p0)
        alt[f"init_{i}_only"] = dict(delta=round(float(di.mean()), 4),
                                     n_improved=int((di > 0).sum()), n=len(di))
    drow = tg.surf_ratio.to_numpy(float) - p0.loc[tg.prot].to_numpy(float)
    alt["pooled_rows"] = dict(delta=round(float(drow.mean()), 4),
                              n_rows_improved=int((drow > 0).sum()),
                              n_rows=int(len(drow)),
                              note="identical to both_inits_averaged: the "
                                   "design is balanced")
    alt["protein_4"] = dict(
        P0=round(float(p0.loc[4]), 4), SR_TARGET=0.649,
        T_init0=round(float(sel[(sel.arm == "T") & (sel.init == 0)
                                & (sel.prot == 4)].surf_ratio.iloc[0]), 4),
        T_init1=round(float(sel[(sel.arm == "T") & (sel.init == 1)
                                & (sel.prot == 4)].surf_ratio.iloc[0]), 4),
        note="P0 already above arm T's own target cap, so making no move under "
             "init 0 was correct; init 1 overshoots the cap by +0.1225")

    meta = {
        "script": "figs2/fig7b_paired_eight.py",
        "derived_from": "figs/fig6_sidechain.py panel A",
        "sources": ["results/cf/cf8_phaseB2.parquet",
                    "results/cf/cf7_cycle.parquet"],
        "arms": {"P0": "generated baseline, eta_z = 1.0 bank, 1 row/protein",
                 "T": "target-directed rotamer search, SR_TARGET = 0.649, "
                      "2 rows/protein (init 0 and 1)"},
        "metric": "surf_ratio (surface hydrophobic enrichment)",
        "experimental_unit": "protein (n = 8); one row per protein via the "
                             "preregistered cf9_phaseB2_analyse.pick()",
        "reduction": f"cf9_phaseB2_analyse.pick(): groupby('prot')."
                     f"obj_score.idxmax(). For arm T obj_score is saturated at "
                     f"0.649 in all 16 rows, so this is a pure tie-break and "
                     f"always returns init {picked_init}.",
        "plotted": dict(paired_delta=round(m, 4), ci=[round(lo, 4),
                                                      round(hi, 4)],
                        median_paired_delta=round(med, 4),
                        n_improved=int((d > 0).sum()), n=int(len(d)),
                        per_protein_delta=[round(float(v), 4) for v in d],
                        per_protein={int(k): [round(v["P0"], 4),
                                              round(v["T"], 4)]
                                     for k, v in piv.to_dict("index").items()},
                        crystal_reference=round(nat, 4)),
        "audit_alternatives_not_plotted": alt,
        "backbone": f"frozen by construction; mean backbone RMSD "
                    f"{b2[b2.arm == 'T'].rmsd_bb.mean():.4f} A",
        "sequence": "unchanged; only chi angles move",
        "side_chain_rmsd": dict(
            plotted_arm_init0=round(float(tpick.rmsd_sc.mean()), 4),
            init1=round(float(tg[tg.init == 1].rmsd_sc.mean()), 4),
            all_16_rows=round(float(tg.rmsd_sc.mean()), 4),
            note="1.23 A is the mean over both inits and is an artefact of "
                 "init 1 (2.05 A). The rotamer search as reduced here moves "
                 "side chains 0.41 A. The encode/decode round trip is a "
                 "different and much smaller quantity, 0.066 A "
                 "(cf7_cycle.parquet arm cycle1)."),
        "statistics": f"paired i.i.d. bootstrap over the 8 proteins, "
                      f"{NB} resamples, seed 0",
    }

    # ---------------------------------------------------------------- plot
    fig, ax = plt.subplots(figsize=(9.6, 7.8))
    for _, r in piv.iterrows():
        ax.plot([0, 1], [r["P0"], r["T"]], "-", color=S.GRAY_L, lw=2.4,
                zorder=2)
    ax.plot(np.zeros(len(piv)), piv["P0"], "o", color=S.GRAY, markersize=15,
            markerfacecolor="white", markeredgewidth=3.0, zorder=4)
    ax.plot(np.ones(len(piv)), piv["T"], "o", color=S.GREEN, markersize=15,
            markerfacecolor="white", markeredgewidth=3.0, zorder=4)

    ax.axhline(nat, color=S.ORANGE, ls="--", lw=2.4, zorder=1)
    ax.text(1.40, nat + 0.012, f"crystal, same\n8 proteins\n{nat:.3f}",
            color=S.ORANGE, fontsize=15, va="bottom", ha="left",
            linespacing=1.3, fontweight="bold")

    ax.set_xlim(-0.40, 1.86)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["generated", "after rotamer\nsearch"], fontsize=18)
    ax.set_ylim(0.10, 1.00)
    ax.tick_params(axis="y", labelsize=15)
    ax.set_ylabel("Surface hydrophobic enrichment", fontsize=18)
    S.yonly(ax)
    ax.grid(False, axis="x")
    ax.set_title("The side chains CAN be fixed, in place",
                 loc="left", color=S.BLACK, fontsize=21, pad=16)

    ax.text(0.02, 0.978,
            f"+{m:.3f}  [{lo:.3f}, {hi:.3f}]\n"
            f"median +{med:.3f}\n"
            f"{int((d > 0).sum())} of 8 proteins improved",
            transform=ax.transAxes, fontsize=18, color=S.GREEN_D,
            va="top", ha="left", fontweight="bold", linespacing=1.4)

    ax.text(0.0, -0.185,
            "Backbone frozen by construction (RMSD 0.000 Å), sequence "
            "unchanged — only $\\chi$ torsions move, by 0.41 Å.\n"
            "One row per protein (preregistered reduction); paired bootstrap "
            "over the 8 proteins. The one flat protein already\n"
            "exceeded the search's own target, so not moving it was correct. "
            "The mean is pulled by one protein, 0.17 $\\rightarrow$ 0.76.",
            transform=ax.transAxes, fontsize=13, color=S.GRAY, va="top")

    fig.tight_layout(rect=(0, 0.105, 1, 1))
    paths = S.save(fig, OUT, "fig7b_paired_eight")
    (OUT / "fig7b_paired_eight.json").write_text(
        json.dumps(meta, indent=2, default=float))
    for p in paths:
        print("wrote", p)
    print(json.dumps({k: meta[k] for k in
                      ("plotted", "audit_alternatives_not_plotted")},
                     indent=2, default=float))


if __name__ == "__main__":
    main()
