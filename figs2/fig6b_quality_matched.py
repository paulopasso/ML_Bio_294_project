"""Figure 6b (talk v2): does the chemistry gain survive folding-quality
matching?  One number, its interval, and the n it rests on.

Simplification of figs/fig5_tradeoff.py (right panel), which showed four
populations. Two are enough for a 12-minute talk: the LOOSEST contrast
(all refolded, nothing conditioned on) in gray, and the MATCHED one
(1-to-1 pairs matched on folding quality) in green as the headline.
The two intermediate populations (usable-only, and each arm cut to its own
top 53%) are dropped; they are in the doc.

Everything here is measured on ESMFold-REFOLDED structures. The statistic is
`apolar_pr`: per-residue exposed apolar (C+S) area in A^2, hpatch atom SASA.
Contrast is eta_z 1.0 minus eta_z 0.1.

load(), pop_masks() and quality_matched() are IMPORTED from
scripts/a5_chemgain.py, not reimplemented.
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
import a5_chemgain as CG

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures_talk/v2"
LOOSEST = "all refolded"


def main() -> None:
    S.init()
    rng = np.random.default_rng(0)
    df = CG.load()
    f = df[df.side == "refold"]
    masks = CG.pop_masks(df)

    # --- the loosest, unconditioned contrast -----------------------------
    sub = f.loc[masks[LOOSEST]]
    a = sub[sub.arm == CG.B0][CG.STAT].to_numpy(float)
    b = sub[sub.arm == CG.B1][CG.STAT].to_numpy(float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    d_loose = b.mean() - a.mean()
    bs = np.array([rng.choice(b, len(b)).mean() - rng.choice(a, len(a)).mean()
                   for _ in range(4000)])
    lo_loose, hi_loose = np.percentile(bs, [2.5, 97.5])

    # --- the quality-matched pairs ---------------------------------------
    qm = CG.quality_matched(df, np.random.default_rng(0))
    u = f[f.usable.fillna(False) & f.arm.isin([CG.B0, CG.B1])]
    u = u.dropna(subset=["scTM_indexed", "plddt_mean", CG.STAT])
    n_usable_b1 = int((u.arm == CG.B1).sum())
    n_usable_b0 = int((u.arm == CG.B0).sum())

    meta = {
        "script": "figs2/fig6b_quality_matched.py",
        "derived_from": "figs/fig5_tradeoff.py (right panel), simplified "
                        "from four populations to two",
        "statistic": CG.STAT,
        "statistic_definition":
            "apolar_pr = hpatch_total / L: per-residue exposed apolar (C+S) "
            "ATOM area, A^2. Exposure is per-ATOM SASA > 0 "
            "(scripts/a5_hpatch.py hpatch_from_atoms, min_atom_sasa = 0.0); "
            "there is NO RSA threshold in this statistic. It is therefore not "
            "comparable to the RSA > 0.5 surf_ratio of figure 6a, nor to the "
            "RSA >= 0.25 columns (exp_hyd_sasa, n_exposed_hyd, largest_patch, "
            "n_patches_ge3). Only one metric is shown in this panel.",
        "side": "refold (ESMFold-refolded structures)",
        "contrast": "highnoise_global_1.0 (eta_z 1.0) minus B0_default "
                    "(eta_z 0.1)",
        "rows_plotted": {
            "quality-matched pairs": dict(
                delta=round(qm["mean"], 4), lo=round(qm["lo"], 4),
                hi=round(qm["hi"], 4), n_pairs=int(qm["n"]),
                max_distance_used=round(qm["maxdist"], 4), caliper=0.5,
                balance_scTM_B0_B1=[round(qm["bal"][0], 4),
                                    round(qm["bal"][1], 4)],
                balance_pLDDT_B0_B1=[round(qm["bal"][2], 4),
                                     round(qm["bal"][3], 4)]),
            LOOSEST: dict(delta=round(float(d_loose), 4),
                          lo=round(float(lo_loose), 4),
                          hi=round(float(hi_loose), 4),
                          n_B0=int(len(a)), n_B1=int(len(b))),
        },
        "usable_pool_for_matching": {"B0_default": n_usable_b0,
                                     "highnoise_global_1.0": n_usable_b1},
        "dropped_populations": ["usable only (U1&U2)",
                                "matched top 53% by quality"],
        "method": "1-to-1 greedy nearest-neighbour matching on "
                  "(scTM_indexed, pLDDT) standardised over the pooled usable "
                  "set, ascending distance, no reuse, caliper 0.5 sd; paired "
                  "i.i.d. bootstrap over the 24 pairs. The loose row is an "
                  "unpaired two-sample i.i.d. bootstrap over proteins.",
    }

    # ---------------------------------------------------------------- plot
    rows = [("matched on\nfolding quality", qm["mean"], qm["lo"], qm["hi"],
             S.GREEN, f"{qm['n']} matched pairs", True),
            ("no conditioning\n(all refolded)", d_loose, lo_loose, hi_loose,
             S.GRAY, f"{len(a)} vs {len(b)} proteins", False)]

    fig, ax = plt.subplots(figsize=(13.2, 6.2))
    y = np.array([1.0, 0.0])
    ax.axvline(0, color=S.GRAY_D, lw=1.6, zorder=1)
    for yy, (lab, v, lo, hi, c, note, head) in zip(y, rows):
        ax.plot([lo, hi], [yy, yy], "-", color=c, lw=7.0,
                solid_capstyle="round", zorder=3)
        ax.plot([v], [yy], "o", color=c, markersize=19,
                markerfacecolor="white", markeredgewidth=4.0, zorder=4)
        ax.text(v, yy + 0.20, f"+{v:.2f}  [{lo:.2f}, {hi:.2f}]",
                ha="center", va="bottom", fontsize=21 if head else 17,
                color=S.GREEN_D if head else S.GRAY_D,
                fontweight="bold" if head else "normal")
        ax.text(v, yy - 0.22, note, ha="center", va="top", fontsize=15,
                color=S.GRAY_D)

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=18)
    for t, r in zip(ax.get_yticklabels(), rows):
        t.set_color(S.GREEN_D if r[6] else S.GRAY_D)
        if r[6]:
            t.set_fontweight("bold")
    ax.set_ylim(-0.75, 1.75)
    ax.set_xlim(-0.55, 9.2)
    ax.set_xticks([0, 2, 4, 6, 8])
    ax.tick_params(axis="x", labelsize=15)
    ax.grid(True, axis="x"); ax.grid(False, axis="y")
    ax.set_xlabel("Gain in exposed apolar (C+S) atom area per residue  "
                  "(Å$^2$)\n$\\eta_z$ 1.0 − 0.1, measured on "
                  "ESMFold-REFOLDED structures", fontsize=17)
    ax.set_title("The chemistry gain survives folding-quality matching",
                 loc="left", color=S.BLACK, fontsize=21, pad=16)

    ax.text(0.0, -0.40,
            f"Caliper 0.5 sd was binding (largest distance used "
            f"{qm['maxdist']:.4f} sd); {qm['n']} of {n_usable_b1} usable "
            f"$\\eta_z$ 1.0 proteins matched — the matched set is the "
            f"better-folding tail.\n"
            f"Exposure here is per-atom SASA > 0, not an RSA cut-off — a "
            f"different definition from the RSA > 0.5 enrichment in 6a.",
            transform=ax.transAxes, fontsize=13, color=S.GRAY, va="top")

    fig.tight_layout(rect=(0, 0.085, 1, 1))
    paths = S.save(fig, OUT, "fig6b_quality_matched")
    (OUT / "fig6b_quality_matched.json").write_text(
        json.dumps(meta, indent=2, default=float))
    for p in paths:
        print("wrote", p)
    print(json.dumps(meta["rows_plotted"], indent=2, default=float))


if __name__ == "__main__":
    main()
