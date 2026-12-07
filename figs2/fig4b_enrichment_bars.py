"""Figure 4b (talk v2): surface hydrophobic enrichment, measured.

THREE bars -- default La-Proteina, experimental crystal structures, AFDB
structures -- plus the random-placement null as a gray reference line.

ONE SOURCE, ONE CODE PATH, ONE THRESHOLD. Everything plotted comes from
`results/a6_reproduce.parquet`, column `sr_rsa`: the only saved table that
holds all three arms' surface enrichment measured by a single function.

    scripts/a6_reproduce.py::main    (metric), scripts/a6_lib.py (SASA)
        hyd  = residue name in {ALA VAL LEU ILE MET PHE TRP PRO CYS}
        rsa  = Bio.PDB.SASA.ShrakeRupley(probe 1.40 A) / Tien-2013 maxima
        expo = rsa > 0.50                       <-- the only threshold here
        sr_rsa = hyd[expo].mean() / hyd.mean()

That is exactly `hyd[exposed].mean() / hyd.mean()`, i.e. the fraction of
EXPOSED residues that are hydrophobic divided by the protein's own overall
hydrophobic fraction. Verified against the source, not against prose.

THE NULL IS COMPUTED HERE, on the same 260 proteins and the same code path:
permute the residue labels within each protein, holding the geometry and the
composition fixed, and recompute. `results/a6_residues.parquet` carries the
per-residue (name, rsa, hyd) that a6_reproduce used -- recomputing sr_rsa from
it reproduces `a6_reproduce.sr_rsa` to 0.0, asserted below -- so the null needs
no new structure calculation and borrows nothing from another pipeline.

DIRECTION. sr_rsa is NON-MONOTONE. Random placement of the same composition
drives it to 1.0, real proteins sit BELOW that at 0.59 / 0.65 because
hydrophobics are preferentially buried, and the default model sits far below
everything at 0.19. So "higher" is NOT "better": the model's failure is that
it buries TOO MUCH and leaves its surface too polar. The null line is on the
figure precisely so the audience cannot read the axis as a quality scale.

Experimental unit: the PROTEIN. The bootstrap resamples proteins.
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

RSA_CUT = 0.50
HYD9 = ("ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "CYS")
N_PERM = 20          # label permutations per protein for the null

BARS = [
    ("generated", "La-Proteina\ndefault", S.ORANGE,
     "knob_samples.npz, stock LD1, 400 steps, no noise knob, L 64-300"),
    ("experimental", "crystal\nstructures", S.GRAY, "data/crystal (PDB)"),
    ("afdb", "AFDB\nstructures", S.GRAY,
     "data/structures (AlphaFold DB), mean pLDDT >= 80"),
]


def sr(h, rsa):
    e = rsa > RSA_CUT
    if e.sum() < 10 or h.mean() <= 0:
        return np.nan
    return float(h[e].mean() / h.mean())


def main() -> None:
    S.init()
    rep = pd.read_parquet(ROOT / "results/a6_reproduce.parquet")
    res = pd.read_parquet(ROOT / "results/a6_residues.parquet")

    # the per-residue table must reproduce the published column exactly,
    # otherwise the null below would be measuring something else
    chk = (res.groupby(["arm", "tag"])
              .apply(lambda g: sr(g.hyd.to_numpy(bool), g.rsa.to_numpy(float)),
                     include_groups=False)
              .rename("sr").reset_index())
    mg = rep[["arm", "tag", "sr_rsa"]].merge(chk, on=["arm", "tag"])
    assert len(mg) == len(rep) and np.nanmax(np.abs(mg.sr_rsa - mg.sr)) == 0.0

    rows = []
    for arm, label, colour, origin in BARS:
        g = rep[rep.arm == arm]
        m, lo, hi = S.iid_boot(g.sr_rsa.to_numpy(float), n=20000, seed=0)
        rows.append(dict(arm=arm, label=label.replace("\n", " "),
                         origin=origin, colour=colour,
                         sr_rsa=round(float(m), 4),
                         ci_lo=round(float(lo), 4), ci_hi=round(float(hi), 4),
                         n_proteins=int(g.tag.nunique()),
                         hyd_frac=round(float(g.hyd_frac.mean()), 4),
                         L_mean=round(float(g.L.mean()), 1)))

    # ---- the random-placement null, same proteins, same code path --------
    rng = np.random.default_rng(0)
    per_protein, by_arm = [], {}
    for (arm, _tag), g in res.groupby(["arm", "tag"]):
        h, rsa = g.hyd.to_numpy(bool), g.rsa.to_numpy(float)
        if (rsa > RSA_CUT).sum() < 10 or h.mean() <= 0:
            continue
        v = np.mean([sr(rng.permutation(h), rsa) for _ in range(N_PERM)])
        per_protein.append(v)
        by_arm.setdefault(arm, []).append(v)
    nm, nlo, nhi = S.iid_boot(np.array(per_protein), n=20000, seed=0)

    # ----------------------------------------------------------------- draw
    fig, ax = plt.subplots(figsize=(8.8, 6.6))
    x = np.arange(len(rows))

    ax.bar(x, [r["sr_rsa"] for r in rows], width=0.6,
           color=[r["colour"] for r in rows], edgecolor="none", zorder=3)
    ax.errorbar(x, [r["sr_rsa"] for r in rows],
                yerr=[[r["sr_rsa"] - r["ci_lo"] for r in rows],
                      [r["ci_hi"] - r["sr_rsa"] for r in rows]],
                fmt="none", ecolor=S.GRAY_D, elinewidth=1.8, capsize=7,
                capthick=1.8, zorder=4)

    for xi, r in zip(x, rows):
        ax.text(xi, r["ci_hi"] + 0.030, f"{r['sr_rsa']:.2f}",
                ha="center", va="bottom", fontsize=20, color=S.GRAY_D,
                fontweight="bold", zorder=5)

    # the null: a reference line, labelled so nobody reads the axis as quality
    ax.axhline(nm, color=S.GRAY, ls=(0, (5, 4)), lw=2.0, zorder=2)
    ax.text(len(rows) - 0.42, nm + 0.022,
            f"random placement = {nm:.2f}", ha="right", va="bottom",
            fontsize=14, color=S.GRAY_D)
    ax.text(len(rows) - 0.42, nm - 0.028,
            "even real proteins sit BELOW this, so higher is not better",
            ha="right", va="top", fontsize=12.5, color=S.GRAY,
            style="italic")

    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab, _, _ in BARS], fontsize=16)
    ax.set_ylabel("surface hydrophobic enrichment", fontsize=16)
    ax.set_ylim(0, 1.22)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
    ax.set_xlim(-0.62, len(rows) - 0.38)
    S.yonly(ax)
    ax.tick_params(axis="x", length=0)

    fig.text(0.015, 0.975,
             "The model's surface is far less greasy than any real protein's",
             fontsize=18.5, color=S.BLACK, fontweight="bold",
             ha="left", va="top")
    fig.text(0.015, 0.916,
             "enrichment = fraction of EXPOSED residues that are hydrophobic "
             "$\\div$ overall hydrophobic fraction",
             fontsize=13.5, color=S.GRAY_D, ha="left", va="top")

    fig.text(0.015, 0.012,
             f"exposed = relative solvent accessibility > {RSA_CUT:.1f} "
             "(Shrake-Rupley, Tien 2013 maxima); hydrophobic = A V L I M F W "
             "P C;\n"
             f"n = {rows[0]['n_proteins']} / {rows[1]['n_proteins']} / "
             f"{rows[2]['n_proteins']} proteins, side chains as generated / "
             "as deposited; whiskers 95% bootstrap CI over proteins.",
             fontsize=11.5, color=S.GRAY, ha="left", va="bottom",
             linespacing=1.45)

    fig.subplots_adjust(left=0.105, right=0.985, top=0.855, bottom=0.175)
    paths = S.save(fig, OUT, "fig4b_enrichment_bars")

    meta = {
        "script": "figs2/fig4b_enrichment_bars.py",
        "source_table": "results/a6_reproduce.parquet",
        "metric_column": "sr_rsa",
        "metric_code": "hyd[rsa > 0.50].mean() / hyd.mean()",
        "metric_source": "scripts/a6_reproduce.py::ratio + ::main",
        "exposure_threshold": "RSA > 0.50 (strictly greater)",
        "hydrophobic_set": list(HYD9),
        "sasa_method":
            "Bio.PDB.SASA.ShrakeRupley(probe_radius=1.40, n_points=480), "
            "RSA = SASA / Tien et al. 2013 theoretical per-residue maximum. "
            "Cross-checked against mdtraj.shrake_rupley: mean relative "
            "deviation 0.0100 over 12 structures (a6_controls C7).",
        "side_chain_provenance":
            "no repacking anywhere: as-generated (model), as-deposited "
            "(crystal), as-predicted (AFDB) side-chain atoms",
        "unit": "protein",
        "statistics": "iid bootstrap over proteins, 20000 draws, seed 0, 95%",
        "bars": rows,
        "null": {
            "value": round(float(nm), 4),
            "ci_lo": round(float(nlo), 4), "ci_hi": round(float(nhi), 4),
            "method":
                f"within-protein permutation of the residue labels, "
                f"{N_PERM} draws per protein, geometry and composition held "
                f"fixed; computed in this script from "
                f"results/a6_residues.parquet on the SAME 260 proteins and "
                f"the SAME code path as the bars",
            "per_arm": {k: round(float(np.mean(v)), 4)
                        for k, v in by_arm.items()},
            "n_proteins": len(per_protein),
            "corroboration":
                "results/a5_null.parquet (a different pipeline: "
                "composition-matched sequences on high-noise backbones, "
                "FASPR-packed, mdtraj SASA) gives surf_ratio 1.0286 "
                "[0.9959, 1.0617] -- same no-information point",
        },
        "rejected_numbers": {
            "0.155": "pooling artifact: results/a3_noise_sweep.parquet arm "
                     "bb0.1_lat0.1 pools 46 rows across three heterogeneous "
                     "sub-arms (30 canonical L=128 at 0.1607, 8 exploratory "
                     "L=128 at 0.1825, 8 exploratory L=200 at 0.1041). A "
                     "'0.155' in repo prose is also 0.155 Angstrom motif "
                     "RMSD from LD4 -- a unit confusion, not an enrichment.",
            "0.182": "8-sample exploratory pilot of the same setting "
                     "(a3_noise_sweep.parquet, stage == 'exploratory', L=128;"
                     " equivalently a5_proteins source="
                     "'a3_bb0.1_lat0.1_L128', refiner='none', n=8)",
            "0.1607": "legitimate but n=30, canonical L=128 bank; it pairs "
                      "with the n=30 crystal/AFDB references (0.5946/0.6457) "
                      "and belongs on the eta_z-sweep figure, not here",
            "0.6902": "crystal from results/cf/cf7_cycle.parquet arm 'nat', "
                      "n=8, extra filters 60<=L<=200 and complete side "
                      "chains -- a different population",
        },
    }
    (OUT / "fig4b_enrichment_bars.json").write_text(json.dumps(meta, indent=2))
    for p in paths:
        print("wrote", p)
    print("wrote", OUT / "fig4b_enrichment_bars.json")
    for r in rows:
        print(f"  {r['label']:22s} {r['sr_rsa']:.4f} "
              f"[{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]  n={r['n_proteins']}")
    print(f"  null                   {nm:.4f} [{nlo:.4f}, {nhi:.4f}]  "
          f"n={len(per_protein)}")


if __name__ == "__main__":
    main()
