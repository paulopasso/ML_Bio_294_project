"""Figure 7c (talk v2): how much of the side-chain improvement survives an
encode/decode round trip through the frozen autoencoder?

  R_F = [F(cyc S*) - F(cyc S0)] / [F(S*) - F(S0)],  F = surf_ratio, arm T.

Simplification of figs/fig6_sidechain.py panel C.

EVERYTHING IS RECOMPUTED FROM results/cf/cf10_phaseC.parquet, the per-protein
table the Phase C/D analysis was run on, not read off the prose or off the
rounded JSON. results/cf/cf11_phaseCD.json is read only to cross-check.

THE 0.799-vs-0.801 AUDIT. scripts/cf11_phaseCD.py stores, for each delta, the
BOOTSTRAP MEAN rounded to 4 dp, and then forms R_F as the ratio of those two
ROUNDED bootstrap means: 0.1562 / 0.1949 = 0.8014 -> "0.801". The ratio of the
observed per-protein means is 0.155686 / 0.194982 = 0.7985 -> 0.799. 0.799 is
the estimate on the data; 0.801 is an artefact of rounding two bootstrap means
before dividing. This figure plots 0.799.

No interval accompanied the original R_F. The CI here is a paired bootstrap of
the RATIO over the eight proteins (seed 113, as in cf11, 20000 resamples):
[0.682, 0.901], which confirms the [0.680, 0.902] quoted elsewhere to within
Monte-Carlo error.

Encoding uses the DETERMINISTIC posterior mean (cf7_cycle.json:
encoder_deterministic = true). Retention under stochastic posterior sampling is
NOT tested here.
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
SEED = 113


def main() -> None:
    S.init()
    c = pd.read_parquet(ROOT / "results/cf/cf10_phaseC.parquet")
    c = c[c.prot < 2000]
    p = c.pivot_table(index="prot", columns="arm", values="surf_ratio")
    den = (p.S_T - p.S0).to_numpy(float)          # F(S*)     - F(S0)
    num = (p.cyc_S_T - p.cyc_S0).to_numpy(float)  # F(cyc S*) - F(cyc S0)
    ctl = (p.cyc_S0 - p.S0).to_numpy(float)       # re-encoding alone
    n = len(den)

    rng = np.random.default_rng(SEED)
    I = rng.integers(0, n, (NB, n))

    def boot(v):
        bs = v[I].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        pv = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
        return float(v.mean()), float(lo), float(hi), float(pv)

    d_den, lo_den, hi_den, _ = boot(den)
    d_num, lo_num, hi_num, _ = boot(num)
    d_ctl, lo_ctl, hi_ctl, p_ctl = boot(ctl)
    rf = d_num / d_den
    rf_bs = num[I].mean(1) / den[I].mean(1)
    rf_lo, rf_hi = np.percentile(rf_bs, [2.5, 97.5])

    cd = json.loads((ROOT / "results/cf/cf11_phaseCD.json").read_text())
    c7 = json.loads((ROOT / "results/cf/cf7_cycle.json").read_text())
    st = cd["C_H1"]["S_T"]

    meta = {
        "script": "figs2/fig7c_retention.py",
        "derived_from": "figs/fig6_sidechain.py panel C",
        "source": "results/cf/cf10_phaseC.parquet (per-protein, 8 proteins)",
        "formula": "R_F = [F(cyc S*) - F(cyc S0)] / [F(S*) - F(S0)], "
                   "F = surf_ratio, improvement arm T",
        "recomputed": {
            "denominator_before_roundtrip": dict(
                delta=round(d_den, 4), lo=round(lo_den, 4),
                hi=round(hi_den, 4)),
            "numerator_after_roundtrip": dict(
                delta=round(d_num, 4), lo=round(lo_num, 4),
                hi=round(hi_num, 4)),
            "re_encoding_control": dict(
                delta=round(d_ctl, 4), lo=round(lo_ctl, 4),
                hi=round(hi_ctl, 4), p=round(p_ctl, 4),
                per_protein=[round(float(v), 4) for v in ctl],
                n_nonzero=int((ctl != 0).sum())),
            "R_F": round(rf, 4),
            "R_F_ci": [round(float(rf_lo), 4), round(float(rf_hi), 4)],
        },
        "stored_in_cf11_phaseCD_json": {
            "denominator": st["denominator"], "numerator": st["numerator"],
            "R_F": st["R_F"], "cycle_control": cd["cycle_control"]},
        "audit_0799_vs_0801":
            "cf11_phaseCD.py stores BOOTSTRAP-MEAN deltas rounded to 4 dp and "
            "divides those: 0.1562/0.1949 = 0.8014 -> 0.801. The ratio of the "
            "observed per-protein means is 0.155686/0.194982 = 0.7985 -> "
            "0.799. 0.799 is plotted.",
        "R_F_interval_provenance":
            f"no interval accompanied the original analysis; recomputed here "
            f"as a paired bootstrap of the ratio over the {n} proteins, "
            f"seed {SEED}, {NB} resamples",
        "encoding": f"deterministic posterior mean; encoder_deterministic = "
                    f"{c7['c1_audit']['encoder_deterministic']}. Retention "
                    f"under stochastic posterior sampling is NOT tested.",
        "experimental_unit": "protein (n = 8); every interval rests on eight "
                             "clusters",
    }

    # ---------------------------------------------------------------- plot
    rows = [("improvement\nBEFORE round trip", d_den, lo_den, hi_den, S.GREEN),
            ("improvement\nAFTER round trip", d_num, lo_num, hi_num, S.GREEN_D),
            ("re-encoding alone\n(control)", d_ctl, lo_ctl, hi_ctl, S.GRAY)]

    fig, ax = plt.subplots(figsize=(12.6, 7.2))
    y = np.array([2.0, 1.0, 0.0])
    ax.axvline(0, color=S.GRAY_D, lw=1.6, zorder=1)
    for yy, (lab, v, lo, hi, col) in zip(y, rows):
        ax.barh(yy, v, 0.40, color=col, zorder=3)
        ax.plot([lo, hi], [yy, yy], "-", color=S.GRAY_D, lw=3.0,
                solid_capstyle="round", zorder=4)
        ax.text(hi + 0.012, yy, f"{v:+.3f}   [{lo:.3f}, {hi:.3f}]",
                va="center", ha="left", fontsize=16, color=S.GRAY_D)

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=17)
    ax.set_ylim(-1.05, 2.75)
    ax.set_xlim(0, 0.50)
    ax.set_xticks([0, 0.1, 0.2, 0.3])
    ax.tick_params(axis="x", labelsize=15)
    ax.grid(True, axis="x"); ax.grid(False, axis="y")
    ax.set_xlabel("$\\Delta$ surface hydrophobic enrichment", fontsize=17)
    ax.set_title("Most of the improvement survives the autoencoder",
                 loc="left", color=S.BLACK, fontsize=21, pad=16)

    ax.text(0.585, 0.255, f"$R_F \\approx$ {rf:.2f}",
            transform=ax.transAxes, fontsize=34, color=S.GREEN_D,
            ha="left", va="center", fontweight="bold")
    ax.text(0.585, 0.130, f"{rf:.3f},  95% CI [{rf_lo:.2f}, {rf_hi:.2f}]",
            transform=ax.transAxes, fontsize=18, color=S.GREEN_D,
            ha="left", va="center")
    ax.text(0.585, 0.042,
            "of the improvement survives encode $\\rightarrow$ decode",
            transform=ax.transAxes, fontsize=13, color=S.GRAY, ha="left",
            va="center")

    ax.text(0.0, -0.195,
            f"Control: {d_ctl:+.4f} [{lo_ctl:.4f}, {hi_ctl:.4f}], "
            f"p = {p_ctl:.2f}, and per protein it is carried by ONE of eight "
            f"(0.0184, 0.1394, 0, 0, 0, 0, 0, 0).\n"
            f"No interval accompanied the original $R_F$; this one is a paired "
            f"bootstrap of the ratio. Eight proteins throughout — every "
            f"interval rests on eight clusters.\n"
            f"Encoding uses the DETERMINISTIC posterior mean: this does NOT "
            f"establish equivalent retention under stochastic posterior "
            f"sampling.",
            transform=ax.transAxes, fontsize=13, color=S.GRAY, va="top")

    fig.tight_layout(rect=(0, 0.135, 1, 1))
    paths = S.save(fig, OUT, "fig7c_retention")
    (OUT / "fig7c_retention.json").write_text(
        json.dumps(meta, indent=2, default=float))
    for pth in paths:
        print("wrote", pth)
    print(json.dumps(meta["recomputed"], indent=2, default=float))


if __name__ == "__main__":
    main()
