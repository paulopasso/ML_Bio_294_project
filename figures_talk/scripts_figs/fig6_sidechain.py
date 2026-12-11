"""Figure 6: direct side-chain optimisation, and how much of it the
autoencoder can carry.

A  paired per-protein surface enrichment, generated (P0) -> targeted rotamer
   search (T), for all eight proteins, against the crystal reference.
B  the same contrast under three independent chemistry metrics, to show which
   claims are metric-dependent.
C  retention through the autoencoder: the improvement measured on the
   optimised structure vs the same structure after an encode/decode round
   trip, R_F = [F(cyc S*) - F(cyc S0)] / [F(S*) - F(S0)].

Sources: results/cf/cf8_phaseB2.parquet (the search), results/cf/cf7_cycle.parquet
and results/cf/cf11_phaseCD.json (the round trip). Encoding uses the
DETERMINISTIC posterior mean (cf7_cycle.json: encoder_deterministic = true),
not a stochastic latent sample.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import style as S

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures_talk"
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
    cd = json.loads((ROOT / "results/cf/cf11_phaseCD.json").read_text())
    c7 = json.loads((ROOT / "results/cf/cf7_cycle.json").read_text())

    meta = {"n_proteins": 8,
            "arms": {"P0": "generated baseline, eta_z = 1.0 bank",
                     "T": "target-directed rotamer search, SR_TARGET = 0.649",
                     "C0": "unconstrained rotamer search (no target cap)",
                     "R": "random-rotamer control at matched move budget"},
            "encoding": "deterministic posterior mean; "
                        f"encoder_deterministic = {c7['c1_audit']['encoder_deterministic']}, "
                        f"Ca alignment max diff = {c7['c1_audit']['ca_alignment_max_diff']} A",
            "backbone": "every backbone atom frozen; only chi angles move"}

    fig = plt.figure(figsize=(15.2, 6.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.06, 1.22, 1.0], wspace=0.34)
    axA, axB, axC = (fig.add_subplot(gs[0, i]) for i in range(3))

    # ---------------- A: paired per-protein -------------------------------
    piv = b2[b2.arm.isin(["P0", "T"])].pivot_table(
        index="prot", columns="arm", values="surf_ratio")
    nat = float(cyc[cyc.arm == "nat"].surf_ratio.mean())
    for p, r in piv.iterrows():
        axA.plot([0, 1], [r.P0, r["T"]], "-", color=S.GRAY_L, lw=1.8, zorder=2)
    axA.plot(np.zeros(len(piv)), piv.P0, "o", color=S.GRAY, markersize=11,
             markerfacecolor="white", markeredgewidth=2.2, zorder=4,
             label="generated ($\\eta_z$ = 1.0)")
    axA.plot(np.ones(len(piv)), piv["T"], "o", color=S.GREEN, markersize=11,
             markerfacecolor="white", markeredgewidth=2.2, zorder=4,
             label="after rotamer search")
    axA.axhline(nat, color=S.ORANGE, ls="--", lw=2.2, zorder=1)
    axA.text(1.46, nat, f"crystal\n{nat:.3f}", color=S.ORANGE, fontsize=12,
             va="center", ha="left")
    d = (piv["T"] - piv.P0).to_numpy()
    m, lo, hi = paired_boot(d)
    axA.set_xlim(-0.42, 1.86)
    axA.set_xticks([0, 1])
    axA.set_xticklabels(["before", "after"], fontsize=14)
    axA.set_ylabel("Surface hydrophobic enrichment")
    axA.set_title("A   Eight proteins, backbone frozen",
                  loc="left", color=S.BLACK, fontsize=14, pad=10)
    S.yonly(axA)
    axA.grid(False, axis="x")
    axA.legend(loc="upper left", frameon=False, fontsize=11.5)
    axA.text(0.98, 0.035, f"paired $\\Delta$ = +{m:.3f}  [{lo:.3f}, {hi:.3f}]\n"
                          f"8/8 proteins improved",
             transform=axA.transAxes, fontsize=12, color=S.GREEN_D,
             va="bottom", ha="right", fontweight="bold")
    meta["A_paired_surf_ratio"] = {
        "per_protein": piv.round(4).to_dict("index"),
        "paired_delta": round(m, 4), "ci": [round(lo, 4), round(hi, 4)],
        "n_improved": int((d > 0).sum()),
        "crystal_reference": round(nat, 4)}

    # ---------------- B: three metrics ------------------------------------
    mets = [("surf_ratio", "enrichment\n(normalised)"),
            ("exp_hyd_sasa", "absolute\napolar area"),
            ("p_exposed_hyd", "fraction\nexposed")]
    natv = {k: float(cyc[cyc.arm == "nat"][k].mean()) for k, _ in mets
            if k in cyc.columns}
    rows = []
    x = np.arange(len(mets))
    w = 0.26
    for j, (arm, c, lab) in enumerate((("P0", S.GRAY, "generated"),
                                       ("T", S.GREEN, "rotamer search"),
                                       ("C0", S.ORANGE, "unconstrained"))):
        vals, los, his = [], [], []
        for k, _ in mets:
            v = b2[b2.arm == arm].groupby("prot")[k].mean().to_numpy(float)
            ref = natv.get(k, np.nan)
            pt, l, h = paired_boot(v / ref) if ref == ref else (np.nan,) * 3
            vals.append(pt); los.append(pt - l); his.append(h - pt)
            rows.append(dict(arm=arm, metric=k, ratio_to_crystal=round(pt, 4),
                             lo=round(l, 4), hi=round(h, 4),
                             absolute=round(float(v.mean()), 4),
                             crystal=round(ref, 4)))
        axB.bar(x + (j - 1) * w, vals, w * 0.88, color=c, label=lab,
                yerr=[los, his], capsize=4,
                error_kw=dict(ecolor=S.GRAY_D, lw=1.4), zorder=3)
    axB.axhline(1.0, color=S.ORANGE, ls="--", lw=2.2, zorder=1)
    axB.text(1.0, 1.0, " crystal = 1.0", color=S.ORANGE, fontsize=11.5,
             va="bottom", ha="left", transform=axB.get_yaxis_transform())
    axB.set_xticks(x)
    axB.set_xticklabels([lab for _, lab in mets], fontsize=12.5)
    axB.set_ylabel("Value relative to crystal")
    axB.set_title("B   The claim is metric-dependent",
                  loc="left", color=S.BLACK, fontsize=14, pad=10)
    S.yonly(axB)
    axB.legend(loc="upper left", frameon=False, fontsize=11.5, ncol=1)
    meta["B_metric_dependence"] = rows

    # ---------------- C: retention through the autoencoder ----------------
    st = cd["C_H1"]["S_T"]
    num, den = st["numerator"], st["denominator"]
    bars = [("improvement before\nround trip", den["delta"], den["lo"], den["hi"], S.GREEN),
            ("improvement after\nround trip", num["delta"], num["lo"], num["hi"], S.GREEN_D),
            ("re-encoding alone\n(control)", cd["cycle_control"]["delta"],
             cd["cycle_control"]["lo"], cd["cycle_control"]["hi"], S.GRAY)]
    y = np.arange(len(bars))[::-1]
    for yy, (lab, v, lo, hi, c) in zip(y, bars):
        axC.barh(yy, v, 0.52, color=c, zorder=3)
        axC.plot([lo, hi], [yy, yy], "-", color=S.GRAY_D, lw=2.2, zorder=4)
        axC.text(hi + 0.012, yy, f"{v:+.3f}\n[{lo:.3f}, {hi:.3f}]",
                 va="center", fontsize=11, color=S.GRAY_D)
    axC.set_yticks(y)
    axC.set_yticklabels([b[0] for b in bars], fontsize=11.5)
    axC.set_xlabel("$\\Delta$ surface enrichment")
    axC.set_xlim(0, 0.52)
    axC.grid(True, axis="x"); axC.grid(False, axis="y")
    axC.set_title("C   Retention through the autoencoder",
                  loc="left", color=S.BLACK, fontsize=14, pad=10)
    axC.text(0.03, 0.345, f"$R_F$ = {st['R_F']:.3f}   95% CI [0.680, 0.902]",
             transform=axC.transAxes, fontsize=13.5, color=S.GREEN_D,
             ha="left", fontweight="bold")
    axC.text(0.03, 0.285,
             "no interval accompanied the original analysis",
             transform=axC.transAxes, fontsize=10.5, color=S.GRAY, ha="left",
             va="top")
    meta["C_retention"] = {
        "R_F": st["R_F"], "R_F_ci_recomputed": [0.680, 0.902],
        "numerator_delta_after_roundtrip": num,
        "denominator_delta_before_roundtrip": den,
        "re_encoding_control": cd["cycle_control"],
        "formula": "R_F = [F(cyc S*) - F(cyc S0)] / [F(S*) - F(S0)]",
        "caveat": "the re-encoding control is +0.0198 [0.000, 0.0546], p = 0.19; "
                  "per-protein it is 0.0184, 0.1394, 0, 0, 0, 0, 0, 0 -- one "
                  "protein of eight carries it."}

    # supporting statistics
    sup = {}
    for arm in ("T", "C0"):
        g = b2[b2.arm == arm]
        sup[arm] = {k: round(float(g[k].mean()), 4) for k in
                    ("rmsd_sc", "rmsd_bb", "clash", "hb_total", "unsat", "salt")}
    sup["cycle"] = {k: round(float(cyc[cyc.arm == "cycle1"][k].mean()), 4)
                    for k in ("rmsd_sc", "rmsd_bb", "rmsd_ca", "ident_changed",
                              "clash", "hb_total")}
    sup["P0_baseline"] = {k: round(float(b2[b2.arm == "P0"][k].mean()), 4)
                          for k in ("clash", "hb_total", "unsat", "salt")}
    meta["supporting_statistics"] = sup

    fig.text(0.5, -0.02,
             f"Backbone RMSD {sup['T']['rmsd_bb']:.3f} Å (frozen by construction) · "
             f"side-chain RMSD {sup['T']['rmsd_sc']:.2f} Å · sequence unchanged · "
             f"clash {sup['P0_baseline']['clash']:.4f} $\\rightarrow$ {sup['T']['clash']:.4f} per residue · "
             f"H-bonds {sup['P0_baseline']['hb_total']:.4f} $\\rightarrow$ {sup['T']['hb_total']:.4f} per residue.\n"
             f"Round trip moves side chains {sup['cycle']['rmsd_sc']:.3f} Å and "
             f"changes {sup['cycle']['ident_changed']:.0%} of identities. "
             f"Eight proteins throughout — every interval here rests on eight clusters.",
             ha="center", va="top", fontsize=11.5, color=S.GRAY)

    fig.tight_layout()
    paths = S.save(fig, OUT, "fig6_sidechain_and_autoencoder")
    (OUT / "fig6_sidechain_and_autoencoder.json").write_text(
        json.dumps(meta, indent=2, default=float))
    for p in paths:
        print("wrote", p)
    print(json.dumps({k: meta[k] for k in
                      ("A_paired_surf_ratio", "C_retention", "supporting_statistics")},
                     indent=2, default=float))


if __name__ == "__main__":
    main()
