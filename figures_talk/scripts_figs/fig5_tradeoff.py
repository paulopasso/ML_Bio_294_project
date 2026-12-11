"""Figure 5: the chemistry / co-designability trade-off, and whether the
chemistry gain survives conditioning on folding quality.

Left   chemical realism vs co-designability for every sampling configuration
       that has BOTH measured. Co-designability is the project's own joint
       criterion: scTM_indexed >= 0.80 AND mean pLDDT >= 70, on the model's own
       co-generated sequence refolded with facebook/esmfold_v1.
Right  the apolar-area gain under four progressively stricter populations,
       ending with 1-to-1 folding-quality-matched pairs.

The right-hand panel reuses scripts/a5_chemgain.py directly -- load(),
pop_masks() and quality_matched() are imported, not reimplemented, so the
numbers are the same code that produced the written results.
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
U1, U2 = 0.80, 70.0

# arm -> latent temperature, for the arms that are pure eta_z changes on LD1's
# own sequence (MPNN-redesigned arms are a different experiment and excluded)
ARM_T = {"B0_default": 0.1, "highnoise_global_1.0": 1.0, "etaz1.5_a3bank": 1.5}
# chemistry comes from the matching generation bank
BANK_T = {0.1: "a3_bb0.1_lat0.1", 1.0: "a3_bb0.1_lat1", 1.5: "a3_bb0.1_lat1.5"}


def main() -> None:
    S.init()
    meta = {"codesignability_definition":
            f"scTM_indexed >= {U1} AND mean pLDDT >= {U2}, model's own "
            f"co-generated sequence, facebook/esmfold_v1",
            "excluded": "MPNN-redesigned arms (B4_mpnn, mpnn_highnoise, "
                        "mpnn_etaz1.5) and rep_hyd6: these change the sequence, "
                        "so they are not points on an eta_z curve"}

    des = pd.read_parquet(ROOT / "results/a2_designability.parquet")
    des["usable"] = (des.scTM_indexed >= U1) & (des.plddt_mean >= U2)
    sweep = pd.read_parquet(ROOT / "results/a3_noise_sweep.parquet")
    sweep = sweep[(sweep.bb_noise == 0.1) & (~sweep.arm.str.contains("PILOT|FINAL"))]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14.2, 6.6),
                                 gridspec_kw={"width_ratios": [1.0, 1.18]})

    # ---------------- left: trade-off ------------------------------------
    pts = []
    for arm, t in ARM_T.items():
        d = des[des.arm == arm]
        cod, clo, chi = S.cluster_boot(d.usable.to_numpy(float),
                                       d.seed.to_numpy(), seed=5)
        ch = sweep[sweep.lat_noise == t]
        sr, slo, shi = S.iid_boot(ch.surf_ratio.to_numpy(float), seed=5)
        pts.append(dict(arm=arm, eta=t, cod=cod, cod_lo=clo, cod_hi=chi,
                        n_designability=int(len(d)),
                        n_seeds=int(d.seed.nunique()),
                        sr=sr, sr_lo=slo, sr_hi=shi, n_chem=int(len(ch))))
    P = pd.DataFrame(pts).sort_values("eta")
    meta["tradeoff_points"] = P.round(4).to_dict("records")

    ax.plot(P.sr, P.cod, "-", color=S.GRAY, lw=2.0, zorder=2)
    ax.errorbar(P.sr, P.cod, xerr=[P.sr - P.sr_lo, P.sr_hi - P.sr],
                yerr=[P.cod - P.cod_lo, P.cod_hi - P.cod], fmt="o",
                color=S.GREEN, markersize=13, markerfacecolor="white",
                markeredgewidth=2.6, capsize=5, lw=1.8, zorder=4)
    for _, r in P.iterrows():
        ax.annotate(f"$\\eta_z$ = {r.eta:g}", (r.sr, r.cod),
                    textcoords="offset points", xytext=(13, 11),
                    fontsize=14, color=S.BLACK, fontweight="bold")
    # natural references on the chemistry axis
    prot = pd.read_parquet(ROOT / "results/a5_proteins.parquet")
    prot = prot[prot.refiner == "none"]
    for name, src, c, ls, yt, ha in (("crystal", "crystal", S.GRAY_D, "--", 0.52, "right"),
                                     ("AFDB", "afdb", S.ORANGE, ":", 0.72, "left")):
        v = float(prot[prot.source == src].surf_ratio.mean())
        ax.axvline(v, color=c, ls=ls, lw=2.0, zorder=1)
        ax.text(v, yt, f"{name} " if ha == "right" else f" {name}", color=c,
                fontsize=12.5, ha=ha, va="center", rotation=90,
                transform=ax.get_xaxis_transform())
        meta[f"natural_{src}_surf_ratio"] = round(v, 4)

    ax.set_xlabel("Surface hydrophobic enrichment  (surf_ratio)")
    ax.set_ylabel("Co-designability")
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    S.yonly(ax)
    ax.set_title("Chemistry is bought with yield", loc="left",
                 color=S.BLACK, fontsize=15, pad=18)
    ax.text(0.0, -0.17,
            f"Co-designability: scTM$_{{indexed}}\\geq${U1} AND pLDDT$\\geq${U2:.0f} "
            f"(both required), n = 100/100/30 structures over 10/10/3 seeds.\n"
            f"Vertical bars: seed-clustered bootstrap. Horizontal: i.i.d. "
            f"bootstrap over the 46/38/16 chemistry proteins.",
            transform=ax.transAxes, fontsize=11.5, color=S.GRAY, va="top")

    # ---------------- right: gain under four populations ------------------
    import a5_chemgain as CG
    rng = np.random.default_rng(0)
    df = CG.load()
    f = df[df.side == "refold"]
    masks = CG.pop_masks(df)
    rows = []
    for name, idx in masks.items():
        sub = f.loc[idx]
        a = sub[sub.arm == CG.B0][CG.STAT].to_numpy(float)
        b = sub[sub.arm == CG.B1][CG.STAT].to_numpy(float)
        a, b = a[~np.isnan(a)], b[~np.isnan(b)]
        d = b.mean() - a.mean()
        bs = np.array([rng.choice(b, len(b)).mean() - rng.choice(a, len(a)).mean()
                       for _ in range(4000)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append((name, d, lo, hi, f"n = {len(a)} vs {len(b)}"))
    qm = CG.quality_matched(df, np.random.default_rng(0))
    rows.append(("quality-matched pairs", qm["mean"], qm["lo"], qm["hi"],
                 f"{qm['n']} matched pairs"))
    R = pd.DataFrame(rows, columns=["pop", "d", "lo", "hi", "note"])
    meta["apolar_gain_by_population"] = R.round(4).to_dict("records")
    meta["quality_matching"] = {
        "method": "1-to-1 greedy nearest-neighbour on (scTM_indexed, pLDDT) "
                  "standardised over the pooled usable set, ascending distance, "
                  "no reuse, caliper 0.5 sd",
        "n_pairs": int(qm["n"]), "max_distance_used": round(qm["maxdist"], 4),
        "balance_scTM_B0_B1": [round(qm["bal"][0], 4), round(qm["bal"][1], 4)],
        "balance_pLDDT_B0_B1": [round(qm["bal"][2], 4), round(qm["bal"][3], 4)],
        "statistic": CG.STAT}

    y = np.arange(len(R))[::-1]
    cols = [S.GRAY, S.GRAY, S.GREEN_D, S.GREEN]
    ax2.axvline(0, color=S.GRAY_D, lw=1.4, zorder=1)
    for yy, (_, r), c in zip(y, R.iterrows(), cols):
        ax2.plot([r.lo, r.hi], [yy, yy], "-", color=c, lw=3.4,
                 solid_capstyle="round", zorder=3)
        ax2.plot([r.d], [yy], "o", color=c, markersize=13,
                 markerfacecolor="white", markeredgewidth=2.6, zorder=4)
        ax2.text(r.hi + 0.35, yy, f"  +{r.d:.2f}  [{r.lo:.2f}, {r.hi:.2f}]\n"
                                  f"  {r.note}",
                 va="center", fontsize=11.5, color=S.GRAY_D)
    ax2.set_yticks(y)
    ax2.set_yticklabels(R["pop"], fontsize=13)
    ax2.set_xlabel("Gain in exposed apolar area per residue  (Å$^2$),  $\\eta_z$ 1.0 − 0.1")
    ax2.set_xlim(-0.8, 13.0)
    ax2.set_xticks([0, 2, 4, 6, 8])
    ax2.grid(True, axis="x"); ax2.grid(False, axis="y")
    ax2.set_title("The gain survives every conditioning", loc="left",
                  color=S.BLACK, fontsize=15, pad=18)
    ax2.text(0.0, -0.17,
             "All four contrasts are on ESMFold-refolded structures. The last "
             "row is paired on folding quality:\nit is also the smallest, and "
             "the caliper was binding, so fewer than half the knob arm enters it.",
             transform=ax2.transAxes, fontsize=11.5, color=S.GRAY, va="top")

    fig.tight_layout(rect=(0, 0.08, 1, 1))
    paths = S.save(fig, OUT, "fig5_chemistry_codesignability_tradeoff")
    (OUT / "fig5_chemistry_codesignability_tradeoff.json").write_text(
        json.dumps(meta, indent=2, default=float))
    for p in paths:
        print("wrote", p)
    print(P.round(4).to_string())
    print(R.round(4).to_string())
    print(json.dumps(meta["quality_matching"], indent=2, default=float))


if __name__ == "__main__":
    main()
