"""Figure 2: rotamer steering dose-response.

Main panel  results/steering.parquet  -- 80 held-out AFDB proteins, 480 unique
            residues, 509 residue x transition cases at each of 7 doses.
Inset      results/knob_chi1.parquet -- canonicalised vs raw (non-canonicalised)
            steering on LA-PROTEINA GENERATED proteins. Much smaller: see panel
            annotation for the exact denominators.

Three nested success criteria are plotted where the columns exist:
  S1  target rotamer reached                      new_state == target
  S2  S1 and decoded identity unchanged           & identity_ok
  S3  S2 and no new steric clash                  & clashes == 0
Each has a magnitude-matched random-direction control (arm == "random").

Confidence intervals are protein-clustered bootstraps (resample the 80
proteins with replacement, 4000 draws) -- NOT residue-level, because the 509
cases are nested inside 80 proteins and residues within a protein are not
independent.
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
OPERATING_POINT = 6.0


def criteria(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["S1"] = (d.new_state == d.target).astype(float)
    d["S2"] = d.S1 * d.identity_ok.astype(float)
    has_clash = "clashes" in d.columns
    d["S3"] = d.S2 * (d.clashes == 0).astype(float) if has_clash else np.nan
    return d


def curve(d, col, arm, cluster="pid"):
    rows = []
    for dose, g in d[d.arm == arm].groupby("dose"):
        pt, lo, hi = S.cluster_boot(g[col].to_numpy(float),
                                    g[cluster].to_numpy(), seed=7)
        rows.append((float(dose), pt, lo, hi, len(g)))
    return pd.DataFrame(rows, columns=["dose", "p", "lo", "hi", "n"]).sort_values("dose")


def main() -> None:
    S.init()
    d = criteria(pd.read_parquet(ROOT / "results/steering.parquet"))
    meta = {"source": "results/steering.parquet",
            "n_proteins": int(d.pid.nunique()),
            "n_unique_residues": int(d.groupby(["pid", "resi"]).ngroups),
            "n_cases_per_dose": int((d.arm == "direction").sum() / d.dose.nunique()),
            "doses": sorted(map(float, d.dose.unique())),
            "transitions": {k: int(v) for k, v in d[d.dose == 0].transition
                            .value_counts().items()},
            "operating_point": OPERATING_POINT,
            "curves": {}}

    fig = plt.figure(figsize=(13.2, 6.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.62, 1.0], wspace=0.26)
    ax = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    spec = [("S1", S.GREEN, "-", "o", "target rotamer reached"),
            ("S2", S.GREEN_D, "--", "s", "+ identity preserved"),
            ("S3", S.ORANGE, ":", "^", "+ no new clash")]

    for col, c, ls, mk, lab in spec:
        cv = curve(d, col, "direction")
        ax.fill_between(cv.dose, cv.lo, cv.hi, color=c, alpha=0.13, lw=0)
        ax.plot(cv.dose, cv.p, ls, marker=mk, color=c, label=lab,
                markerfacecolor="white", markeredgewidth=2.0, zorder=4)
        meta["curves"][f"direction_{col}"] = cv.round(4).to_dict("records")

    cv = curve(d, "S1", "random")
    ax.fill_between(cv.dose, cv.lo, cv.hi, color=S.GRAY, alpha=0.16, lw=0)
    ax.plot(cv.dose, cv.p, "-", marker="o", color=S.GRAY,
            label="random direction, matched norm", markerfacecolor="white",
            markeredgewidth=2.0, zorder=3)
    meta["curves"]["random_S1"] = cv.round(4).to_dict("records")

    # operating point
    op = curve(d, "S2", "direction")
    oprow = op[op.dose == OPERATING_POINT].iloc[0]
    s1row = curve(d, "S1", "direction").query("dose == @OPERATING_POINT").iloc[0]
    rnd = cv[cv.dose == OPERATING_POINT].iloc[0]
    ax.axvline(OPERATING_POINT, color=S.GRAY_D, lw=1.1, ls=(0, (4, 4)), zorder=1)
    ax.annotate(f"operating point (dose 6)\n{s1row.p:.1%} vs {rnd.p:.1%} random\n"
                f"chosen after seeing this curve",
                xy=(OPERATING_POINT, s1row.p), xytext=(4.45, 0.335),
                fontsize=12, color=S.GRAY_D, ha="left", va="center",
                arrowprops=dict(arrowstyle="-|>", color=S.GRAY_D, lw=1.6,
                                connectionstyle="arc3,rad=0.22"))

    ax.set_xlabel("Intervention dose  (SD of the source-class latent cloud)")
    ax.set_ylabel("Success rate")
    ax.set_ylim(-0.03, 1.05)
    ax.set_xticks(sorted(d.dose.unique()))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    S.yonly(ax)
    ax.legend(loc="upper left", frameon=False)
    ax.set_title("Held-out natural proteins (AFDB)", color=S.GRAY_D,
                 pad=10, loc="left", fontsize=14)
    foot_l = (f"{meta['n_cases_per_dose']} residue$\\times$transition cases in "
              f"{meta['n_unique_residues']} residues from {meta['n_proteins']} proteins. "
              f"Bands: 95% protein-clustered\nbootstrap (4000 draws); the protein is "
              f"the independent unit, not the residue.")

    # ---------------- right panel: canonicalised vs raw on GENERATED proteins
    k = criteria(pd.read_parquet(ROOT / "results/knob_chi1.parquet"))
    k = k[k.population == "gen"]
    meta["generated_panel"] = {"source": "results/knob_chi1.parquet",
                               "population": "gen", "curves": {}}
    for frame, c, lab in (("canon", S.GREEN, "canonicalised"),
                          ("raw", S.ORANGE, "not canonicalised")):
        sub = k[(k.frame == frame) & (k.arm == "direction")]
        g = sub.groupby("dose").S1.agg(["mean", "size"]).reset_index()
        ax2.plot(g.dose, g["mean"], "-", marker="o", color=c, label=lab,
                 markerfacecolor="white", markeredgewidth=2.0, zorder=4)
        meta["generated_panel"]["curves"][frame] = g.round(4).to_dict("records")
        meta["generated_panel"][f"n_cases_{frame}"] = int(g["size"].iloc[0])
        meta["generated_panel"][f"n_samples_{frame}"] = int(sub["sample"].nunique())
    rnd2 = (k[(k.frame == "canon") & (k.arm == "random")]
            .groupby("dose").S1.mean().reset_index())
    ax2.plot(rnd2.dose, rnd2.S1, "-", marker="o", color=S.GRAY,
             label="random (canonicalised)", markerfacecolor="white",
             markeredgewidth=2.0, zorder=3)

    ax2.set_xlabel("Intervention dose  (SD)")
    ax2.set_ylabel("Target rotamer reached")
    ax2.set_ylim(-0.03, 1.05)
    ax2.set_xticks(sorted(k.dose.unique()))
    ax2.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    S.yonly(ax2)
    ax2.legend(loc="upper left", frameon=False)
    ax2.set_title("Generated proteins: effect of canonicalisation",
                  color=S.GRAY_D, pad=10, loc="left", fontsize=14)
    nc = meta["generated_panel"]["n_cases_canon"]
    nr = meta["generated_panel"]["n_cases_raw"]
    foot_r = (f"Pilot scale: {nc} cases (canonicalised) and {nr} (raw)\nfrom 2 "
              f"generated samples each. Too few clusters for a\nbootstrap — no "
              f"interval is drawn and none should be read in.")
    fig.subplots_adjust(bottom=0.30)
    fig.text(0.085, 0.085, foot_l, fontsize=11.5, color=S.GRAY, va="top", ha="left")
    fig.text(0.635, 0.085, foot_r, fontsize=11.5, color=S.GRAY, va="top", ha="left")

    paths = S.save(fig, OUT, "fig2_steering_dose_response")
    (OUT / "fig2_steering_dose_response.json").write_text(json.dumps(meta, indent=2))
    for p in paths:
        print("wrote", p)
    print("operating point S1 %.4f  S2 %.4f  random %.4f"
          % (s1row.p, oprow.p, rnd.p))
    print(json.dumps(meta["generated_panel"], indent=2))


if __name__ == "__main__":
    main()
