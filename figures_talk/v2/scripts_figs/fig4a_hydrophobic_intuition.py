"""Figure 4a (talk v2): why "greasy" residues get buried, and how La-Proteina
over-does it. CONCEPTUAL -- no measured quantity is drawn here.

Three stylised cross-sections through a protein, all schematic:

  1  the idea             -- a protein folds in water, so water-avoiding
     ("hydrophobic", greasy) residues are driven into the core and
     water-liking (polar / charged) ones face out.
  2  a real protein       -- the segregation is NOT perfect. Natural proteins
     keep patches of greasy residues on the surface; that is where they bind
     partners, and it is a measurable feature of deposited structures.
  3  La-Proteina, default -- it OVER-segregates: a perfectly clean greasy core
     and an unnaturally polar surface. It buries too much, exposes too little.

THE DRAWING IS COMPOSITION-MATCHED ON PURPOSE. All three cross-sections carry
exactly the same NUMBER of greasy dots (asserted at render time); only the
PLACEMENT differs. That is what the measured metric in fig4b does too -- it
divides by each protein's own hydrophobic fraction -- so the schematic and the
measurement are asking the same question.

DIRECTION, stated because several repo write-ups have it backwards: the
default model's surface hydrophobic enrichment is FAR BELOW both natural
references (0.16 vs 0.59 crystal / 0.65 AFDB), so the error is EXCESS burial,
not excess exposure. The numbers live in fig4b, which is a real measured
figure; nothing numeric is drawn on this panel.

Colour: S.GREEN = hydrophobic ("greasy"), S.ORANGE = polar / charged
("water-liking"), gray = backbone outline and solvent. No blue: water is a
light gray stipple on a warm tint, labelled in words.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "figs"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import style as S

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures_talk/v2"

TINT = "#FAF7F2"          # the brief's conceptual-panel tint
SOLVENT = "#F1ECE3"       # slightly warmer solvent wash
STIPPLE = "#CDC5B7"

W, H = 13.6, 7.15          # inches; axes units == inches (aspect equal)
R = 1.55                  # cross-section radius
CY = 3.52                 # centre height
CX = (2.45, 6.80, 11.15)
GREEN_FRAC = 0.40         # same in all three panels, by construction


N_RING = 26               # residues drawn in the exposed surface layer
R_RING = 0.880
R_IN = 0.64               # the interior lattice stops here
PATCH_STARTS = (1, 10, 19)
PATCH_LEN = 4


def geometry(step=0.165):
    """Interior hex lattice plus an explicit ring of SURFACE residues.

    The surface layer is a real ring rather than the outer rows of a lattice,
    so that "a greasy patch ON the surface" can be drawn as a run of adjacent
    ring positions and read as a patch from the back of the room.
    """
    pts, dy = [], step * np.sqrt(3) / 2
    for j in range(-int(1.5 / dy), int(1.5 / dy) + 1):
        y = j * dy
        off = 0.5 * step if j % 2 else 0.0
        for i in range(-int(1.5 / step), int(1.5 / step) + 1):
            x = i * step + off
            if x * x + y * y <= R_IN * R_IN:
                pts.append((x, y))
    inner = np.array(pts)
    a = np.linspace(0, 2 * np.pi, N_RING, endpoint=False) + 0.12
    ring = np.c_[R_RING * np.cos(a), R_RING * np.sin(a)]
    return np.vstack([inner, ring]), len(inner)


def masks(P, n_in, rng):
    """Three green/orange assignments with IDENTICAL green counts."""
    n = len(P)
    rad = np.hypot(P[:, 0], P[:, 1])
    g = int(round(GREEN_FRAC * n))
    is_ring = np.arange(n) >= n_in
    inner = np.flatnonzero(~is_ring)
    order = inner[np.argsort(rad[inner])]

    # 3  La-Proteina: perfectly segregated. A solid greasy core, and a
    #    surface layer with nothing greasy on it at all.
    m3 = np.zeros(n, bool)
    m3[order[:g]] = True
    r_core = rad[order[g - 1]]

    # 1  the idea: the same principle, drawn as a tendency rather than a law.
    core = inner[rad[inner] <= r_core + 0.08]
    m1 = np.zeros(n, bool)
    m1[rng.permutation(core)[:int(round(0.88 * g))]] = True
    spare = np.setdiff1d(inner, np.flatnonzero(m1))
    m1[rng.permutation(spare)[:g - int(m1.sum())]] = True

    # 2  a real protein: a less pure core, and three greasy patches sitting
    #    ON the surface layer.
    m2 = np.zeros(n, bool)
    for start in PATCH_STARTS:
        m2[n_in + (np.arange(start, start + PATCH_LEN) % N_RING)] = True
    n_surf = int(m2.sum())
    # the rest sit in the core, so the annulus between core and surface stays
    # orange and the three surface patches read as patches
    pool = inner[rad[inner] <= 0.44]
    w = np.exp(-(rad[pool] / 0.36) ** 2)
    pick = rng.choice(pool, size=g - n_surf, replace=False, p=w / w.sum())
    m2[pick] = True

    assert m1.sum() == m2.sum() == m3.sum() == g, (
        f"composition not matched: {m1.sum()} {m2.sum()} {m3.sum()} != {g}")
    assert not m1[is_ring].any() and not m3[is_ring].any()
    return (m1, m2, m3), g, n, n_surf


def draw_section(ax, cx, P, hyd, rng, halo=False):
    xy = P.copy()
    xy += rng.normal(0, 0.009, xy.shape)
    ax.add_patch(Circle((cx, CY), R * 1.01, facecolor="white",
                        edgecolor=S.GRAY, lw=2.2, zorder=3))
    if halo:
        # a soft green arc behind each surface patch, so a run of exposed
        # greasy residues reads as a PATCH from the back of the room
        step = 2 * np.pi / N_RING
        for start in PATCH_STARTS:
            a = np.linspace((start - 0.55) * step + 0.12,
                            (start + PATCH_LEN - 0.45) * step + 0.12, 60)
            ax.plot(cx + R * R_RING * np.cos(a), CY + R * R_RING * np.sin(a),
                    color=S.GREEN, alpha=0.22, lw=15, solid_capstyle="round",
                    zorder=3.5)
    ax.scatter(cx + R * xy[:, 0], CY + R * xy[:, 1], s=62,
               c=np.where(hyd, S.GREEN, S.ORANGE), edgecolors="none", zorder=4)


def main() -> None:
    S.init()
    rng = np.random.default_rng(11)

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    # cropped to the content: discs, their titles and the legend strip
    ax.set_ylim(CY - R - 0.45, 7.05)
    ax.set_aspect("equal")
    ax.axis("off")

    P, n_in = geometry()
    (m1, m2, m3), g, n, n_surf = masks(P, n_in, rng)
    for cx, m, halo in zip(CX, (m1, m2, m3), (False, True, False)):
        draw_section(ax, cx, P, m, np.random.default_rng(3), halo=halo)

    # --- titles only ------------------------------------------------------
    titles = ("The idea", "A real protein", "La-Proteina, default")
    for cx, t in zip(CX, titles):
        ax.text(cx, 5.95, t, ha="center", va="center", fontsize=21,
                color=S.BLACK, fontweight="bold", zorder=6)

    # --- the two chemistry classes and the solvent, labelled in place -----
    y = 6.80
    ax.scatter([2.30], [y], s=190, c=S.GREEN, edgecolors="none", zorder=6)
    ax.text(2.58, y, "greasy, water-avoiding", ha="left", va="center",
            fontsize=18, color=S.GRAY_D, zorder=6)
    ax.scatter([6.30], [y], s=190, c=S.ORANGE, edgecolors="none", zorder=6)
    ax.text(6.58, y, "water-liking", ha="left", va="center",
            fontsize=18, color=S.GRAY_D, zorder=6)

    paths = S.save(fig, OUT, "fig4a_hydrophobic_intuition")
    meta = {
        "script": "figs2/fig4a_hydrophobic_intuition.py",
        "kind": "conceptual schematic -- NO measured quantity is drawn",
        "message":
            "Water drives greasy residues into the core; real proteins "
            "nevertheless keep greasy patches exposed; La-Proteina "
            "over-segregates, burying more than nature does.",
        "direction":
            "The default model's surface hydrophobic enrichment is FAR BELOW "
            "both natural references (0.16 vs 0.59 crystal / 0.65 AFDB), i.e. "
            "it buries TOO MUCH. Quantified in fig4b_enrichment_bars.",
        "composition_matched": True,
        "dots_per_section": int(n),
        "greasy_dots_per_section": int(g),
        "colours": {"hydrophobic": S.GREEN, "polar_charged": S.ORANGE,
                    "backbone_outline_and_solvent": S.GRAY,
                    "solvent_stipple": STIPPLE, "panel_tint": TINT},
        "no_blue": True,
    }
    (OUT / "fig4a_hydrophobic_intuition.json").write_text(
        json.dumps(meta, indent=2))
    for p in paths:
        print("wrote", p)
    print(f"  {n} dots per section, {g} greasy in each (matched)")


if __name__ == "__main__":
    main()
