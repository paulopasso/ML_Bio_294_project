"""Figure 4: chemical realism vs latent sampling temperature.

The knob is model.local_latents.simulation_step_params.sc_scale_noise -- the
Langevin noise scale on the LATENT channel of the SDE sampler. Held fixed in
every arm plotted: backbone noise bb_ca.sc_scale_noise = 0.1, L = 128,
nsteps = 400, guidance_w = 1.0 (off), unconditional LD1 checkpoint.

Four independently-defined chemistry metrics, each on its own panel, with the
crystal and AFDB references drawn separately (never pooled into one "natural"
band -- they disagree, and that disagreement is information).

Temperature coverage differs by metric because the underlying runs differ. The
panels annotate their own coverage rather than interpolating across it.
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
SRC_T = {"a3_bb0.1_lat0.1_L128": 0.1, "a3_bb0.1_lat0.5_L128": 0.5,
         "a3_bb0.1_lat1_L128": 1.0}


def boot_by(df, col, group):
    rows = []
    for g, sub in df.groupby(group):
        pt, lo, hi = S.iid_boot(sub[col].to_numpy(float), seed=11)
        rows.append((g, pt, lo, hi, int(sub[col].notna().sum())))
    return pd.DataFrame(rows, columns=[group, "p", "lo", "hi", "n"]).sort_values(group)


def refline(ax, y, colour, label, ls):
    ax.axhline(y, color=colour, lw=2.0, ls=ls, zorder=1)
    return ax.plot([], [], ls, color=colour, lw=2.0, label=label)


def panel(ax, cur, title, ylab, refs, note):
    ax.fill_between(cur["lat"], cur.lo, cur.hi, color=S.GREEN, alpha=0.16, lw=0)
    ax.plot(cur["lat"], cur.p, "-o", color=S.GREEN, markerfacecolor="white",
            markeredgewidth=2.0, zorder=4, label="generated (LD1)")
    for i, (name, y, c, ls) in enumerate(refs):
        refline(ax, y, c, name, ls)
    ax.set_xlabel("Latent sampling temperature  $\\eta_z$")
    ax.set_ylabel(ylab)
    ax.set_title(title, loc="left", color=S.BLACK, fontsize=14, pad=8)
    ax.set_xticks(list(cur["lat"]))
    S.yonly(ax)
    ax.text(0.015, 0.03, note, transform=ax.transAxes, fontsize=10.5,
            color=S.GRAY, va="bottom")


def main() -> None:
    S.init()
    meta = {"knob": "model.local_latents.simulation_step_params.sc_scale_noise",
            "held_fixed": {"bb_ca.sc_scale_noise": 0.1, "L": 128,
                           "nsteps": 400, "guidance_w": 1.0,
                           "checkpoint": "LD1_ucond_notri_512.ckpt (unconditional)",
                           "autoencoder": "AE1_ucond_512.ckpt"},
            "measured_on": "GENERATED structures (not refolded) unless stated",
            "panels": {}}

    prot = pd.read_parquet(ROOT / "results/a5_proteins.parquet")
    prot = prot[prot.refiner == "none"]
    sap = pd.read_parquet(ROOT / "results/a5_sap.parquet")
    sap = sap[sap.refiner == "none"]
    sweep = pd.read_parquet(ROOT / "results/a3_noise_sweep.parquet")
    sweep = sweep[(sweep.bb_noise == 0.1) & (~sweep.arm.str.contains("PILOT|FINAL"))]
    b4 = pd.read_parquet(ROOT / "results/a5_b4.parquet")

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.4))

    # ---- A: SAP ----------------------------------------------------------
    s = sap[sap.source.isin(SRC_T)].assign(lat=lambda d: d.source.map(SRC_T))
    cur = boot_by(s, "sap_max", "lat")
    cr = S.iid_boot(sap[sap.source == "crystal"].sap_max.to_numpy(float), seed=1)
    af = S.iid_boot(sap[sap.source == "afdb"].sap_max.to_numpy(float), seed=1)
    panel(axes[0, 0], cur, "A   Spatial aggregation propensity",
          "SAP$_{max}$  (radius 10 Å)",
          [("crystal (n=30)", cr[0], S.GRAY_D, "--"),
           ("AFDB (n=30)", af[0], S.ORANGE, ":")],
          "n = 8 proteins per temperature\n$\\eta_z$ = 1.5, 2.0 not measured for SAP")
    axes[0, 0].legend(loc="upper left", frameon=False)
    meta["panels"]["A_sap_max"] = {
        "metric": "SAP_max: max over residues of the 10 A neighbourhood sum of "
                  "(SASA_sidechain / SASA_ref_for_that_type) x Black-Mould "
                  "hydrophobicity, centred so 0 is neutral. Higher = stronger "
                  "aggregation-prone surface patch.",
        "generated": cur.round(4).to_dict("records"),
        "crystal": dict(zip(["mean", "lo", "hi"], np.round(cr, 4))),
        "afdb": dict(zip(["mean", "lo", "hi"], np.round(af, 4))),
        "source_file": "results/a5_sap.parquet (refiner == none)"}

    # ---- B: apolar (exposed hydrophobic) surface area ---------------------
    cur = boot_by(sweep.rename(columns={"lat_noise": "lat"}), "exposed_hyd_sasa", "lat")
    cr = S.iid_boot(prot[prot.source == "crystal"].exposed_hyd_sasa.to_numpy(float), seed=2)
    af = S.iid_boot(prot[prot.source == "afdb"].exposed_hyd_sasa.to_numpy(float), seed=2)
    panel(axes[0, 1], cur, "B   Exposed apolar surface area",
          "Exposed hydrophobic SASA  (Å$^2$)",
          [("crystal (n=30)", cr[0], S.GRAY_D, "--"),
           ("AFDB (n=30)", af[0], S.ORANGE, ":")],
          "n = 46/8/38/16/8 proteins at $\\eta_z$ = 0.1/0.5/1/1.5/2\n"
          "Shrake–Rupley, 1.4 Å probe; residues with RSA > 0.25")
    meta["panels"]["B_exposed_hydrophobic_sasa"] = {
        "metric": "Summed solvent-accessible surface area (Shrake-Rupley, 1.4 A "
                  "probe) of hydrophobic residues at RSA > 0.25. Absolute area, "
                  "NOT normalised by composition or by chain length.",
        "generated": cur.round(3).to_dict("records"),
        "crystal": dict(zip(["mean", "lo", "hi"], np.round(cr, 3))),
        "afdb": dict(zip(["mean", "lo", "hi"], np.round(af, 3))),
        "source_file": "results/a3_noise_sweep.parquet (bb_noise == 0.1)"}

    # ---- C: hydrophobic patch --------------------------------------------
    cur = boot_by(sweep.rename(columns={"lat_noise": "lat"}), "largest_patch", "lat")
    cr = S.iid_boot(prot[prot.source == "crystal"].largest_patch.to_numpy(float), seed=3)
    af = S.iid_boot(prot[prot.source == "afdb"].largest_patch.to_numpy(float), seed=3)
    panel(axes[1, 0], cur, "C   Largest hydrophobic surface patch",
          "Residues in largest patch",
          [("crystal (n=30)", cr[0], S.GRAY_D, "--"),
           ("AFDB (n=30)", af[0], S.ORANGE, ":")],
          "Single-linkage clustering of exposed hydrophobics,\n"
          "RSA $\\geq$ 0.25 and C$\\beta$–C$\\beta$ $\\leq$ 8 Å")
    meta["panels"]["C_largest_hydrophobic_patch"] = {
        "metric": "Number of residues in the largest single-linkage cluster of "
                  "hydrophobic residues with RSA >= 0.25 and CB-CB <= 8 A.",
        "generated": cur.round(3).to_dict("records"),
        "crystal": dict(zip(["mean", "lo", "hi"], np.round(cr, 3))),
        "afdb": dict(zip(["mean", "lo", "hi"], np.round(af, 3))),
        "source_file": "results/a3_noise_sweep.parquet (bb_noise == 0.1)"}

    # ---- D: weighted surface enrichment, generated vs refolded ------------
    ax = axes[1, 1]
    can = pd.read_parquet(ROOT / "results/a5_canonical.parquet")
    arm_t = {"B0_default": 0.1, "highnoise_global_1.0": 1.0}
    c2 = can[can.arm.isin(arm_t)].assign(lat=lambda d: d.arm.map(arm_t))
    for refiner, c, mk, lab in (("design", S.GREEN, "o", "generated"),
                                ("refold", S.ORANGE, "s", "refolded (ESMFold)")):
        sub = boot_by(c2[c2.refiner == refiner], "wsurf_ratio", "lat")
        ax.errorbar(sub["lat"], sub.p, yerr=[sub.p - sub.lo, sub.hi - sub.p],
                    fmt=f"-{mk}", color=c, markerfacecolor="white",
                    markeredgewidth=2.0, capsize=5, lw=2.2, label=lab, zorder=4)
        meta["panels"].setdefault("D_weighted_surface_enrichment", {})[refiner] = \
            sub.round(4).to_dict("records")
    crw = S.iid_boot(b4[b4.arm == "crystal"].wsurf_ratio.to_numpy(float), seed=4)
    afw = S.iid_boot(b4[b4.arm == "afdb"].wsurf_ratio.to_numpy(float), seed=4)
    refline(ax, crw[0], S.GRAY_D, "crystal (n=30)", "--")
    refline(ax, afw[0], S.PLUM, "AFDB (n=30)", ":")
    ax.axhline(1.0, color=S.GRAY_L, lw=1.8, ls="-.", zorder=1)
    ax.text(1.02, 1.0, "random placement", color=S.GRAY, fontsize=10.5,
            va="bottom", ha="right", transform=ax.get_yaxis_transform())
    ax.set_xlabel("Latent sampling temperature  $\\eta_z$")
    ax.set_ylabel("Weighted surface enrichment")
    ax.set_title("D   Area-weighted hydrophobic surface enrichment",
                 loc="left", color=S.BLACK, fontsize=14, pad=8)
    ax.set_xticks([0.1, 1.0])
    ax.set_xlim(-0.08, 1.18)
    S.yonly(ax)
    ax.legend(loc="center left", frameon=False, ncol=1,
              bbox_to_anchor=(0.03, 0.62))
    ax.text(0.015, 0.03,
            "n = 120 ($\\eta_z$=0.1) and 100 ($\\eta_z$=1.0) structures per series; "
            "only these\ntwo temperatures were refolded",
            transform=ax.transAxes, fontsize=10.5, color=S.GRAY, va="bottom")
    meta["panels"]["D_weighted_surface_enrichment"].update({
        "metric": "wsurf_ratio = mean(w | exposed) / mean(w), where w is the "
                  "per-residue Black-Mould hydrophobicity weighted by exposed "
                  "side-chain area. Composition-normalised: random placement "
                  "gives 1.0, so this is a DISTANCE-FROM-NATURAL metric, not "
                  "higher-is-better.",
        "crystal": dict(zip(["mean", "lo", "hi"], np.round(crw, 4))),
        "afdb": dict(zip(["mean", "lo", "hi"], np.round(afw, 4))),
        "source_file": "results/a5_canonical.parquet, references a5_b4.parquet",
        "caveat": "the shuffled-sequence null scores 1.0034, which is further "
                  "from 0 than both naturals; this metric has a known "
                  "no-information point rather than a monotone scale."})

    fig.text(0.5, 0.012,
             "All generated structures from the unconditional LD1 checkpoint at "
             "L = 128, 400 SDE steps, backbone noise fixed at 0.1 and guidance "
             "off. Only $\\eta_z$ varies.\nPanels A–C are measured on generated "
             "structures; panel D shows generated and ESMFold-refolded side by "
             "side. Bands and bars are 95% i.i.d. bootstraps over proteins.",
             ha="center", va="bottom", fontsize=11.5, color=S.GRAY)
    fig.tight_layout(rect=(0, 0.062, 1, 1))
    paths = S.save(fig, OUT, "fig4_chemistry_vs_temperature")
    (OUT / "fig4_chemistry_vs_temperature.json").write_text(
        json.dumps(meta, indent=2, default=float))
    for p in paths:
        print("wrote", p)
    print(json.dumps(meta["panels"]["D_weighted_surface_enrichment"], indent=2, default=float))


if __name__ == "__main__":
    main()
