"""Figure 1b: what survives when the criteria are tightened, at dose 6.

Source   results/steering_frames.parquet  (scripts/part_b_frames.py)

Four nested criteria on the SAME 509 residue x transition cases:
  target reached        new_state == target
  identity preserved    identity_ok
  target + identity     both
  + no clash            and clashes == 0
shown for canonicalised steering, non-canonicalised steering and the
magnitude-matched random control.

`clashes` is an absolute count of ATOM PAIRS below 2.5 A between residue i's
side-chain heavy atoms and any heavy atom of a residue other than i-1, i, i+1.
It is not a delta, so "no clash at all" is an absolute standard the unedited
reconstruction also has to meet -- but its baseline is near zero (0.0118 pairs
per case, 6 of 509 cases affected), so almost all of the dose-6 count is
genuinely newly introduced.

Dose 6 was chosen after looking at the dose-response in figure 1a; that is
stated on the figure.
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
DOSE = 6.0
NBOOT = 4000

CRITERIA = [("s1", "target rotamer reached"),
            ("ident", "identity preserved"),
            ("s2", "target AND identity"),
            ("s3", "target AND identity\nAND no clash at all")]
ARMS = [("can_direction", S.GREEN, "canonicalised"),
        ("raw_direction", S.ORANGE, "no canonicalisation"),
        ("can_random", S.GRAY, "matched-norm random")]


def flags(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["s1"] = (d.new_state == d.target).astype(float)
    d["ident"] = d.identity_ok.astype(float)
    d["s2"] = d.s1 * d.ident
    d["s3"] = d.s2 * (d.clashes == 0).astype(float)
    return d


def main() -> None:
    S.init()
    d = flags(pd.read_parquet(ROOT / "results/steering_frames.parquet"))
    at = d[d.dose == DOSE]
    base0 = d[(d.dose == 0) & (d.arm == "can_direction")]
    meta = {"source": "results/steering_frames.parquet", "dose": DOSE,
            "n_boot": NBOOT,
            "n_cases": int(at[at.arm == "can_direction"].shape[0]),
            "n_proteins": int(d.pid.nunique()),
            "dose0_clashfree": float((base0.clashes == 0).mean()),
            "dose0_mean_clashes": float(base0.clashes.mean()),
            "raw_random_s1": float(at[at.arm == "raw_random"].s1.mean()),
            "raw_random_ident": float(at[at.arm == "raw_random"].ident.mean()),
            "values": {}}

    fig, ax = plt.subplots(figsize=(11.6, 6.8))
    XMAX, LABX = 126.0, 103.0      # 0-100 is data; 103+ is reserved for labels
    rowgap, sub = 1.0, 0.235
    yticks, ylabels = [], []
    for gi, (col, clab) in enumerate(CRITERIA):
        centre = -gi * rowgap
        yticks.append(centre)
        ylabels.append(clab)
        for ai, (arm, colr, alab) in enumerate(ARMS):
            y = centre + (1 - ai) * sub
            g = at[at.arm == arm]
            pt, lo, hi = S.cluster_boot(g[col].to_numpy(float),
                                        g.pid.to_numpy(), n=NBOOT, seed=7)
            pt, lo, hi = 100 * pt, 100 * lo, 100 * hi
            meta["values"][f"{col}|{arm}"] = dict(pt=pt, lo=lo, hi=hi, n=len(g))
            ax.plot([lo, hi], [y, y], "-", color=colr, lw=2.6, solid_capstyle="butt",
                    alpha=0.55, zorder=2)
            ax.plot([pt], [y], "o", ms=11, color=colr, mec="white", mew=1.4,
                    zorder=3)
            ax.text(LABX, y, f"{pt:.0f}%   [{lo:.0f}, {hi:.0f}]",
                    color=colr, fontsize=13.5, va="center", ha="left",
                    fontweight="bold" if arm == "can_direction" else "normal")

    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=15.5, linespacing=1.15)
    ax.set_ylim(-3 * rowgap - 0.52, 0.52)
    ax.set_xlim(0, XMAX)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("cases passing the criterion (%)", fontsize=16)
    ax.tick_params(labelsize=15)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_bounds(0, 100)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_label_coords(100 / XMAX / 2, -0.085)
    for gi in range(1, len(CRITERIA)):
        ax.axhline(-gi * rowgap + rowgap / 2, color="#EDEDED", lw=1.0, zorder=0)

    # colour key as a single row above the axes, no box, no marker swatches
    xk = 0.0
    for arm, colr, alab in ARMS:
        t = ax.text(xk, 1.035, alab, transform=ax.transAxes, color=colr,
                    fontsize=14.5, ha="left", va="bottom",
                    fontweight="bold" if arm == "can_direction" else "normal")
        xk += 0.030 + 0.0125 * len(alab)

    ax.text(0.0, -0.175,
            f"Dose 6 was selected after inspecting the original dose-response "
            f"(fig 1a).  {meta['n_cases']} cases, {meta['n_proteins']} "
            f"held-out AFDB proteins, same cases in all three arms.\n"
            f"The gray control is the canonical frame's; the raw arm's own "
            f"matched-norm random control is statistically identical to the "
            f"raw arm (target {100 * meta['raw_random_s1']:.0f}%, identity "
            f"{100 * meta['raw_random_ident']:.0f}%).\n"
            f"\"no clash at all\" = zero atom pairs < 2.5 $\\AA$ between "
            f"residue $i$'s side-chain heavy atoms and any heavy atom of a "
            f"residue other than $i-1, i, i+1$.\nAbsolute count, not a "
            f"delta, but the baseline is near zero: the unedited "
            f"reconstruction already passes on "
            f"{100 * meta['dose0_clashfree']:.1f}% of cases.  "
            f"Intervals: 95% protein-clustered bootstrap.",
            transform=ax.transAxes, fontsize=11.5, color=S.GRAY, ha="left",
            va="top", linespacing=1.35)

    fig.subplots_adjust(left=0.225, right=0.995, top=0.925, bottom=0.305)
    paths = S.save(fig, OUT, "fig1b_criteria_at_dose6")
    (OUT / "docs").mkdir(parents=True, exist_ok=True)
    (OUT / "docs" / "fig1b_criteria_at_dose6.json").write_text(json.dumps(meta, indent=2))
    print("\n".join(str(p) for p in paths))
    print(json.dumps(meta["values"], indent=1))


if __name__ == "__main__":
    main()
