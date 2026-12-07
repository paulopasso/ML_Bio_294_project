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

    # All four arms are computed and written to the sidecar, but only the two
    # fitted directions are DRAWN: the random controls were removed at the
    # presenter's request to keep the slide readable. The raw arm's null is
    # still carried by the footnote here and by figure 1b, which plots the
    # matched-norm random control alongside both directions.
    spec = [("can_direction", S.GREEN, "-", "o", 9.5, 3.0, False),
            ("raw_direction", S.ORANGE, "--", "s", 8.0, 2.5, False),
            ("can_random", S.GRAY, ":", "^", 6.5, 2.0, True),
            ("raw_random", S.GRAY, ":", "v", 6.5, 2.0, True)]
    DRAWN = {"can_direction", "raw_direction"}

    fig, ax = plt.subplots(figsize=(9.8, 6.5))
    curves = {arm: curve(d, arm) for arm, *_ in spec}
    for arm, col, ls, mk, ms, lw, hollow in spec:
        c = curves[arm]
        meta["curves"][arm] = c.to_dict(orient="records")
        if arm not in DRAWN:
            continue
        ax.fill_between(c.dose, c.lo, c.hi, color=col, alpha=0.15, lw=0)
        ax.plot(c.dose, c.p, ls, color=col, lw=lw, marker=mk, ms=ms,
                mfc="white" if hollow else col, mec=col, mew=1.8,
                zorder=3, clip_on=False)

    # labels next to the curves, not in a box
    e = {arm: float(curves[arm].p.iloc[-1]) for arm, *_ in spec}
    ax.annotate("canonicalised\nsteering", xy=(8.22, e["can_direction"]),
                color=S.GREEN, fontsize=17, fontweight="bold", va="center",
                ha="left", linespacing=1.15, annotation_clip=False)
    ax.annotate("no\ncanonicalisation", xy=(8.22, e["raw_direction"]),
                color=S.ORANGE, fontsize=17, va="center", ha="left",
                linespacing=1.15, annotation_clip=False)
    ax.set_xlabel("Steering strength ($k$)", fontsize=16)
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
            f"proteins; the same cases in every arm.\n$k$ is in standard "
            f"deviations of the source cloud along the fitted direction; "
            f"$k$ = 0 is reconstruction only.\nWithout canonicalisation the "
            f"fitted direction is "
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
