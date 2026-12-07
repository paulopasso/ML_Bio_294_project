"""Appendix figures A1-A6, each exported separately as PNG + PDF.

A1  per-amino-acid steering success and sample counts
A2  identity preservation vs dose, independent of rotamer success
A3  clash rate vs dose
A4  scTM and pLDDT distributions across sampling temperatures
A5  folding-quality matching diagnostics, before and after matching
A6  sensitivity of the chemistry measurements to compactness and to the
    surface-exposure threshold
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import style as S

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures_talk"
OP = 6.0
U1, U2 = 0.80, 70.0
META: dict = {}


# ---------------------------------------------------------------- A1
def a1():
    d = pd.read_parquet(ROOT / "results/steering.parquet")
    d = d[(d.arm == "direction") & (d.dose == OP)].copy()
    d["hit"] = (d.new_state == d.target).astype(float)
    rows = []
    for aa, g in d.groupby("aa3"):
        pt, lo, hi = S.cluster_boot(g.hit.to_numpy(float), g.pid.to_numpy(), seed=3)
        rows.append((aa, pt, lo, hi, len(g), g.pid.nunique()))
    R = (pd.DataFrame(rows, columns=["aa", "p", "lo", "hi", "n", "npid"])
         .sort_values("p", ascending=True).reset_index(drop=True))
    overall = float(d.hit.mean())

    fig, ax = plt.subplots(figsize=(9.4, 8.2))
    y = np.arange(len(R))
    ax.barh(y, R.p, 0.62, color=S.GREEN, zorder=3)
    for yy, r in zip(y, R.itertuples()):
        if r.lo == r.lo:
            ax.plot([r.lo, r.hi], [yy, yy], "-", color=S.GRAY_D, lw=2.0, zorder=4)
        ax.text(1.03, yy, f"n = {r.n}  ({r.npid} proteins)", va="center",
                fontsize=11, color=S.GRAY)
    ax.axvline(overall, color=S.ORANGE, ls="--", lw=2.2, zorder=2)
    ax.text(overall, len(R) - 0.2, f" overall {overall:.1%}", color=S.ORANGE,
            fontsize=12, va="top")
    ax.set_yticks(y); ax.set_yticklabels(R.aa, fontsize=13)
    ax.set_xlim(0, 1.0); ax.set_xlabel(f"Target rotamer reached at dose {OP:.0f}")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(True, axis="x"); ax.grid(False, axis="y")
    ax.set_title("A1   Steering success by residue type", loc="left",
                 color=S.BLACK, fontsize=15, pad=12)
    fig.text(0.0, -0.01,
             "Bars are 95% protein-clustered bootstraps; absent where a type "
             "has fewer than two distinct proteins.\nCounts are "
             "residue$\\times$transition cases, so one residue can contribute "
             "more than one.", fontsize=11, color=S.GRAY, va="top")
    S.save(fig, OUT, "figA1_success_by_residue_type")
    META["A1"] = R.round(4).to_dict("records")


# ---------------------------------------------------------------- A2, A3
def a2_a3():
    d = pd.read_parquet(ROOT / "results/steering.parquet")
    for stem, col, ylab, title, transform in (
            ("figA2_identity_vs_dose", "identity_ok",
             "Decoded identity unchanged",
             "A2   Identity preservation, independent of rotamer success",
             lambda g: g.identity_ok.astype(float)),
            ("figA3_clash_vs_dose", "clashes",
             "Fraction with $\\geq$1 new clash",
             "A3   Steric cost of the intervention",
             lambda g: (g.clashes > 0).astype(float))):
        fig, ax = plt.subplots(figsize=(8.8, 5.8))
        rec = {}
        for arm, c, lab in (("direction", S.GREEN, "steering direction"),
                            ("random", S.GRAY, "random direction, matched norm")):
            rows = []
            for dose, g in d[d.arm == arm].groupby("dose"):
                pt, lo, hi = S.cluster_boot(transform(g).to_numpy(float),
                                            g.pid.to_numpy(), seed=9)
                rows.append((float(dose), pt, lo, hi, len(g)))
            C = pd.DataFrame(rows, columns=["dose", "p", "lo", "hi", "n"]).sort_values("dose")
            ax.fill_between(C.dose, C.lo, C.hi, color=c, alpha=0.15, lw=0)
            ax.plot(C.dose, C.p, "-o", color=c, label=lab,
                    markerfacecolor="white", markeredgewidth=2.0, zorder=4)
            rec[arm] = C.round(4).to_dict("records")
        ax.axvline(OP, color=S.GRAY_D, lw=1.1, ls=(0, (4, 4)), zorder=1)
        ax.set_xlabel("Intervention dose  (SD)")
        ax.set_ylabel(ylab)
        ax.set_xticks(sorted(d.dose.unique()))
        ax.set_ylim(-0.03, 1.05)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        S.yonly(ax)
        ax.legend(loc="best", frameon=False)
        ax.set_title(title, loc="left", color=S.BLACK, fontsize=14, pad=12)
        fig.text(0.0, -0.02,
                 "509 residue$\\times$transition cases in 80 held-out AFDB "
                 "proteins. Bands: 95% protein-clustered bootstrap.\nDashed "
                 f"line marks the dose-{OP:.0f} operating point.",
                 fontsize=11, color=S.GRAY, va="top")
        S.save(fig, OUT, stem)
        META[stem[4:6].upper()] = rec


# ---------------------------------------------------------------- A4
def a4():
    des = pd.read_parquet(ROOT / "results/a2_designability.parquet")
    arm_t = {"B0_default": 0.1, "highnoise_global_1.0": 1.0, "etaz1.5_a3bank": 1.5}
    d = des[des.arm.isin(arm_t)].assign(eta=lambda x: x.arm.map(arm_t))
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.6))
    rec = {}
    for ax, col, thr, lab in ((axes[0], "scTM_indexed", U1, "scTM$_{indexed}$"),
                              (axes[1], "plddt_mean", U2, "mean pLDDT")):
        data, labs = [], []
        for t in sorted(arm_t.values()):
            v = d[d.eta == t][col].dropna().to_numpy(float)
            data.append(v); labs.append(f"$\\eta_z$ = {t:g}\n(n = {len(v)})")
            rec.setdefault(col, {})[t] = dict(
                n=len(v), mean=round(float(v.mean()), 4),
                median=round(float(np.median(v)), 4),
                frac_pass=round(float((v >= thr).mean()), 4))
        parts = ax.violinplot(data, showextrema=False, widths=0.78)
        for b in parts["bodies"]:
            b.set_facecolor(S.GREEN); b.set_alpha(0.32); b.set_edgecolor(S.GREEN_D)
        for i, v in enumerate(data, 1):
            ax.scatter(np.full(len(v), i) + np.random.default_rng(i).normal(0, 0.045, len(v)),
                       v, s=11, color=S.GRAY_D, alpha=0.45, zorder=3,
                       edgecolors="none")
            ax.plot([i - 0.2, i + 0.2], [np.median(v)] * 2, "-",
                    color=S.GREEN_D, lw=3.0, zorder=5)
        ax.axhline(thr, color=S.ORANGE, ls="--", lw=2.2, zorder=2)
        ax.text(0.015, thr, f" threshold {thr:g}", color=S.ORANGE, fontsize=11.5,
                va="bottom", transform=ax.get_yaxis_transform())
        ax.set_xticks(range(1, len(labs) + 1)); ax.set_xticklabels(labs, fontsize=12)
        ax.set_ylabel(lab)
        S.yonly(ax); ax.grid(False, axis="x")
    fig.suptitle("A4   Folding quality across sampling temperatures",
                 x=0.005, ha="left", color=S.BLACK, fontsize=15, y=1.0)
    fig.text(0.0, -0.02,
             "Each point is one generated structure refolded with "
             "facebook/esmfold_v1. Co-designability requires BOTH thresholds.\n"
             "Horizontal bar is the median.", fontsize=11, color=S.GRAY, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    S.save(fig, OUT, "figA4_scTM_plddt_by_temperature")
    META["A4"] = rec


# ---------------------------------------------------------------- A5
def a5():
    import a5_chemgain as CG
    df = CG.load()
    qm = CG.quality_matched(df, np.random.default_rng(0))
    f = df[df.side == "refold"]
    u = f[f.usable.fillna(False) & f.arm.isin([CG.B0, CG.B1])]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.8))
    for ax, (title, A, B) in zip(axes, (
            ("before matching: all usable", u[u.arm == CG.B0], u[u.arm == CG.B1]),
            ("after matching: 24 pairs", qm["ra"], qm["rb"]))):
        ax.scatter(A.scTM_indexed, A.plddt_mean, s=62, color=S.GRAY,
                   alpha=0.75, edgecolors="white", linewidths=1.0,
                   label=f"$\\eta_z$ = 0.1  (n = {len(A)})", zorder=3)
        ax.scatter(B.scTM_indexed, B.plddt_mean, s=62, color=S.GREEN,
                   alpha=0.75, edgecolors="white", linewidths=1.0,
                   label=f"$\\eta_z$ = 1.0  (n = {len(B)})", zorder=4)
        ax.set_xlabel("scTM$_{indexed}$"); ax.set_ylabel("mean pLDDT")
        ax.set_title(title, loc="left", color=S.GRAY_D, fontsize=13, pad=8)
        ax.legend(loc="lower right", frameon=False, fontsize=11.5)
        ax.grid(True, color="#EDEDED")
        ax.text(0.03, 0.96,
                f"scTM  {A.scTM_indexed.mean():.4f} vs {B.scTM_indexed.mean():.4f}\n"
                f"pLDDT {A.plddt_mean.mean():.2f} vs {B.plddt_mean.mean():.2f}",
                transform=ax.transAxes, fontsize=11.5, color=S.GRAY_D, va="top")
    fig.suptitle("A5   Folding-quality matching diagnostics",
                 x=0.005, ha="left", color=S.BLACK, fontsize=15, y=1.0)
    fig.text(0.0, -0.02,
             "Greedy 1-to-1 nearest-neighbour matching on standardised "
             f"(scTM, pLDDT), caliper 0.5 sd, no reuse. Largest accepted "
             f"distance {qm['maxdist']:.4f} sd — the caliper was binding.\n"
             "Matching equalises absolute folding quality, at the cost of "
             "discarding more than half of each arm.",
             fontsize=11, color=S.GRAY, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    S.save(fig, OUT, "figA5_quality_matching_diagnostics")
    META["A5"] = {"n_pairs": int(qm["n"]), "maxdist": round(qm["maxdist"], 4),
                  "balance": {"scTM_B0": round(qm["bal"][0], 4),
                              "scTM_B1": round(qm["bal"][1], 4),
                              "pLDDT_B0": round(qm["bal"][2], 4),
                              "pLDDT_B1": round(qm["bal"][3], 4)},
                  "before_n": {"B0": int((u.arm == CG.B0).sum()),
                               "B1": int((u.arm == CG.B1).sum())}}


# ---------------------------------------------------------------- A6
def a6():
    sweep = pd.read_parquet(ROOT / "results/a3_noise_sweep.parquet")
    sweep = sweep[(sweep.bb_noise == 0.1) & (~sweep.arm.str.contains("PILOT|FINAL"))]
    prot = pd.read_parquet(ROOT / "results/a5_proteins.parquet")
    prot = prot[prot.refiner == "none"]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.8))

    # left: compactness (mean RSA and Rg) by temperature, vs naturals
    ax = axes[0]
    g = sweep.groupby("lat_noise").mean_rsa.agg(["mean", "size"]).reset_index()
    ax.plot(g.lat_noise, g["mean"], "-o", color=S.GREEN,
            markerfacecolor="white", markeredgewidth=2.0, zorder=4,
            label="generated")
    for name, src, c, ls in (("crystal", "crystal", S.GRAY_D, "--"),
                             ("AFDB", "afdb", S.ORANGE, ":")):
        v = float(prot[prot.source == src].mean_rsa.mean())
        ax.axhline(v, color=c, ls=ls, lw=2.0, zorder=1, label=f"{name} (n=30)")
    ax.set_xlabel("Latent sampling temperature  $\\eta_z$")
    ax.set_ylabel("Mean relative solvent accessibility")
    ax.set_xticks(sorted(sweep.lat_noise.unique()))
    S.yonly(ax); ax.legend(loc="best", frameon=False, fontsize=11.5)
    ax.set_title("Compactness does not track the knob", loc="left",
                 color=S.GRAY_D, fontsize=13, pad=8)

    # right: enrichment under several RSA thresholds, recomputed per residue
    ax2 = axes[1]
    res = pd.read_parquet(ROOT / "results/a5_residues.parquet")
    if "refiner" in res.columns:
        res = res[res.refiner == "none"]
    rec = {}
    cand = [c for c in ("rsa", "sasa_rel", "rel_sasa") if c in res.columns]
    hydc = [c for c in ("is_hyd", "hydrophobic", "hyd") if c in res.columns]
    if cand and hydc and "source" in res.columns:
        rc, hc = cand[0], hydc[0]
        ths = [0.20, 0.25, 0.30, 0.40, 0.50]
        for src, c, lab in (("a3_bb0.1_lat0.1_L128", S.GRAY, "$\\eta_z$ = 0.1"),
                            ("a3_bb0.1_lat1_L128", S.GREEN, "$\\eta_z$ = 1.0"),
                            ("crystal", S.ORANGE, "crystal")):
            sub = res[res.source == src]
            if sub.empty:
                continue
            ys = []
            for t in ths:
                e = sub[rc] > t
                ys.append(float(sub.loc[e, hc].mean() / sub[hc].mean())
                          if e.sum() >= 10 else np.nan)
            ax2.plot(ths, ys, "-o", color=c, label=lab,
                     markerfacecolor="white", markeredgewidth=2.0)
            rec[src] = dict(zip(map(str, ths), np.round(ys, 4)))
        ax2.set_xlabel("Exposure threshold on RSA")
        ax2.set_ylabel("Surface hydrophobic enrichment")
        ax2.axvline(0.25, color=S.GRAY_D, ls=(0, (4, 4)), lw=1.1)
        ax2.text(0.25, 0.02, " threshold used throughout", rotation=90,
                 color=S.GRAY, fontsize=10.5, va="bottom",
                 transform=ax2.get_xaxis_transform())
        ax2.legend(loc="best", frameon=False, fontsize=11.5)
    else:
        ax2.text(0.5, 0.5, "per-residue RSA/hydrophobicity columns\n"
                           "not present in results/a5_residues.parquet",
                 ha="center", va="center", transform=ax2.transAxes,
                 fontsize=12, color=S.GRAY)
        ax2.set_axis_off()
    ax2.set_title("Enrichment vs exposure threshold", loc="left",
                  color=S.GRAY_D, fontsize=13, pad=8)
    S.yonly(ax2)

    fig.suptitle("A6   Sensitivity of the chemistry measurements",
                 x=0.005, ha="left", color=S.BLACK, fontsize=15, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    S.save(fig, OUT, "figA6_chemistry_sensitivity")
    META["A6"] = {"mean_rsa_by_eta": g.round(4).to_dict("records"),
                  "enrichment_vs_threshold": rec,
                  "crystal_mean_rsa": round(float(prot[prot.source == "crystal"].mean_rsa.mean()), 4),
                  "afdb_mean_rsa": round(float(prot[prot.source == "afdb"].mean_rsa.mean()), 4)}


def main():
    S.init()
    a1(); a2_a3(); a4(); a5(); a6()
    (OUT / "appendix_figures.json").write_text(json.dumps(META, indent=2, default=float))
    print("appendix done")
    print(json.dumps(META.get("A5", {}), indent=2, default=float))
    print(json.dumps(META.get("A6", {}), indent=2, default=float)[:900])


if __name__ == "__main__":
    main()
