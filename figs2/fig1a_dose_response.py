"""Figure 1a: steering chi1 works, and canonicalisation is what makes it work.

Source   results/steering_frames.parquet  (scripts/part_b_frames.py)
         80 held-out AFDB proteins, 480 residues, 509 residue x transition
         cases, 7 doses, 4 arms. The canonical and raw arms share the cases
         exactly; the only difference is whether the structure is rotated into
         the residue's own backbone frame before encoding and before the
         direction was fitted.

One message: S1 = fraction of cases whose chi1 lands in the target rotamer
bin, against dose, for canonicalised steering, non-canonicalised steering and
a magnitude-matched random direction.

CIs are protein-clustered bootstraps (resample the 80 proteins, 4000 draws):
the 509 cases are nested inside 80 proteins and are not independent.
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
NBOOT = 4000


def curve(d: pd.DataFrame, arm: str) -> pd.DataFrame:
    rows = []
    for dose, g in d[d.arm == arm].groupby("dose"):
        hit = (g.new_state == g.target).to_numpy(float)
        pt, lo, hi = S.cluster_boot(hit, g.pid.to_numpy(), n=NBOOT, seed=7)
        rows.append((float(dose), 100 * pt, 100 * lo, 100 * hi, len(g)))
    return pd.DataFrame(rows, columns=["dose", "p", "lo", "hi", "n"]).sort_values("dose")


def main() -> None:
    S.init()
    d = pd.read_parquet(ROOT / "results/steering_frames.parquet")
    meta = {"source": "results/steering_frames.parquet",
            "n_proteins": int(d.pid.nunique()),
            "n_residues": int(d.groupby(["pid", "resi"]).ngroups),
            "n_cases": int(d[["pid", "resi", "transition"]].drop_duplicates().shape[0]),
            "n_boot": NBOOT, "curves": {}}

    # Both matched-norm random controls are drawn, in the same gray: the point
    # of the panel is that the raw-frame DIRECTION sits on top of them, so
    # hiding one of them would overstate the raw arm.
    spec = [("can_direction", S.GREEN, "-", "o", 9.5, 3.0, False),
            ("raw_direction", S.ORANGE, "--", "s", 8.0, 2.5, False),
            ("can_random", S.GRAY, ":", "^", 6.5, 2.0, True),
            ("raw_random", S.GRAY, ":", "v", 6.5, 2.0, True)]

    fig, ax = plt.subplots(figsize=(9.8, 6.5))
    curves = {arm: curve(d, arm) for arm, *_ in spec}
    for arm, col, ls, mk, ms, lw, hollow in spec:
        c = curves[arm]
        meta["curves"][arm] = c.to_dict(orient="records")
        ax.fill_between(c.dose, c.lo, c.hi, color=col, alpha=0.15, lw=0)
        ax.plot(c.dose, c.p, ls, color=col, lw=lw, marker=mk, ms=ms,
                mfc="white" if hollow else col, mec=col, mew=1.8,
                zorder=3, clip_on=False)

    # labels next to the curves, not in a box
    e = {arm: float(curves[arm].p.iloc[-1]) for arm, *_ in spec}
    ax.annotate("canonicalised\nsteering", xy=(8.22, e["can_direction"]),
                color=S.GREEN, fontsize=17, fontweight="bold", va="center",
                ha="left", linespacing=1.15, annotation_clip=False)
    ax.annotate("no\ncanonicalisation", xy=(8.22, 32.0), color=S.ORANGE,
                fontsize=17, va="center", ha="left", linespacing=1.15,
                annotation_clip=False)
    ax.plot([8.04, 8.17], [e["raw_direction"], 25.5], "-", color=S.ORANGE,
            lw=1.1, alpha=0.55, clip_on=False, zorder=2)
    ax.annotate("matched-norm random\n(both frames)", xy=(8.22, 5.0),
                color=S.GRAY, fontsize=15, va="center", ha="left",
                linespacing=1.15, annotation_clip=False)
    ax.plot([8.04, 8.17], [e["can_random"], 7.5], "-", color=S.GRAY,
            lw=1.1, alpha=0.55, clip_on=False, zorder=2)

    ax.set_xlabel("edit size (dose, in source-cloud standard deviations)",
                  fontsize=16)
    ax.set_ylabel("target rotamer reached (%)", fontsize=16)
    ax.set_xlim(-0.25, 8.35)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 1, 2, 3, 4, 6, 8])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(labelsize=15)
    S.yonly(ax)
    fig.subplots_adjust(left=0.10, right=0.765, top=0.965, bottom=0.195)

    ax.text(0.0, -0.165,
            f"{meta['n_cases']} residue$\\times$transition cases, "
            f"{meta['n_residues']} residues, {meta['n_proteins']} held-out AFDB "
            f"proteins; the same cases in every arm.\nDose 0 is reconstruction "
            f"only. Without canonicalisation the fitted direction is "
            f"indistinguishable from its own\nrandom control at every dose. "
            f"Bands: 95% protein-clustered bootstrap.",
            transform=ax.transAxes, fontsize=12, color=S.GRAY, ha="left",
            va="top", linespacing=1.4)

    paths = S.save(fig, OUT, "fig1a_dose_response")
    (OUT / "docs").mkdir(parents=True, exist_ok=True)
    (OUT / "docs" / "fig1a_dose_response.json").write_text(json.dumps(meta, indent=2))
    print("\n".join(str(p) for p in paths))
    for arm in curves:
        print(arm, curves[arm].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
