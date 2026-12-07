"""Figure 2 (talk v2): "What is a rotamer?"

One leucine, ONE backbone, three chi1 rotamer states.

HOW THE THREE STATES ARE BUILT  (this is a MEASURED / derived illustration,
not a schematic):
  1. Take a real residue out of an experimental crystal structure in
     data/crystal/*.pdb. Selection rule, fixed in advance: the FIRST LEU with
     all of N, CA, C, O, CB, CG, CD1, CD2 present, scanning PDB files in
     sorted filename order and residues in sequence order. No picture was
     looked at before choosing. LEU bond lengths and angles are essentially
     the same in every leucine, so the drawing does not depend on which one.
  2. Keep every bond length and bond angle of that measured residue, and keep
     its measured chi2. Rotate ONLY the atoms distal to CB (CG, CD1, CD2)
     rigidly about the CA->CB axis, by exactly the amount needed to drive
     chi1 = dihedral(N, CA, CB, CG) to -60 deg (m), 180 deg (t) and +60 deg (p).
  3. The backbone (N, CA, C, O) and CB are therefore bit-identical in the
     three panels; only the rigid rotation differs. The quoted displacements
     are measured off these coordinates, not estimated.

Everything plotted in the same frame with the same camera, so panels are
directly comparable: origin at CA, +x along CA->CB (the rotation axis).

Usage:  python figs2/fig2_what_is_a_rotamer.py [outdir]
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

import matplotlib.pyplot as plt  # noqa: E402
import style as S  # noqa: E402

from laprot.features import dihedral, load_atom37  # noqa: E402
from laprot.constants import ATOM37_INDEX  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures_talk/v2"

AA = "LEU"
NEEDED = ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"]
DISTAL = ["CG", "CD1", "CD2"]          # atoms carried by the chi1 rotation
BB = ["N", "CA", "C", "O"]
# connectivity, same convention as figs/fig3_molecular.py SC_BONDS
SC_BONDS = {"LEU": [("CA", "CB"), ("CB", "CG"), ("CG", "CD1"), ("CG", "CD2")]}
BB_BONDS = [("N", "CA"), ("CA", "C"), ("C", "O")]

STATES = [("m", -60.0), ("t", 180.0), ("p", 60.0)]
PROBE = "CD2"   # the distal atom whose displacement we quote (farthest-moving)
PROBE_TEX = "C$\\delta$2"


# ----------------------------------------------------------------- geometry
def rodrigues(points, origin, axis, ang_deg):
    """Rotate `points` about the line (origin, axis) by ang_deg, right-handed."""
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    a = np.radians(ang_deg)
    p = np.asarray(points, float) - origin
    return (p * np.cos(a)
            + np.cross(k, p) * np.sin(a)
            + k * (p @ k)[..., None] * (1 - np.cos(a))) + origin


def chi1_of(pos):
    q = np.array([[pos["N"], pos["CA"], pos["CB"], pos["CG"]]])
    return float(dihedral(q)[0])


def pick_residue():
    """First complete LEU, scanning sorted crystal PDBs in sequence order."""
    for path in sorted((ROOT / "data/crystal").glob("*.pdb")):
        st = load_atom37(path)
        for i, rn in enumerate(st["resname"]):
            if rn != AA:
                continue
            if all(st["mask"][i, ATOM37_INDEX[a]] for a in NEEDED):
                pos = {a: np.array(st["coords"][i, ATOM37_INDEX[a]], float)
                       for a in NEEDED}
                return path.stem, int(st["resseq"][i]), pos
    raise SystemExit("no complete LEU found")


def set_chi1(pos, target):
    """Rigidly rotate the distal atoms so chi1 == target exactly."""
    cur = chi1_of(pos)
    delta = (target - cur + 180.0) % 360.0 - 180.0
    axis = pos["CB"] - pos["CA"]
    out = {k: v.copy() for k, v in pos.items()}
    moved = rodrigues(np.array([pos[a] for a in DISTAL]), pos["CA"], axis, delta)
    for a, p in zip(DISTAL, moved):
        out[a] = p
    if abs((chi1_of(out) - target + 180) % 360 - 180) > 1e-6:   # sign convention
        moved = rodrigues(np.array([pos[a] for a in DISTAL]), pos["CA"], axis, -delta)
        for a, p in zip(DISTAL, moved):
            out[a] = p
    assert abs((chi1_of(out) - target + 180) % 360 - 180) < 1e-6, chi1_of(out)
    return out


def to_common_frame(pos):
    """Origin at CA, +x along CA->CB (rotation axis), N in the +xz half-plane."""
    ca, cb = pos["CA"], pos["CB"]
    ex = (cb - ca) / np.linalg.norm(cb - ca)
    r = pos["N"] - ca
    ez = r - (r @ ex) * ex
    ez = ez / np.linalg.norm(ez)
    ey = np.cross(ez, ex)
    R = np.stack([ex, ey, ez])
    return {k: R @ (v - ca) for k, v in pos.items()}


# ----------------------------------------------------------------- drawing
def draw_panel(ax, pos, name, angle, disp_txt, ghost=None):
    def seg(a, b, colour, lw, z, src=None):
        src = src or pos
        p, q = src[a], src[b]
        ax.plot([p[0], q[0]], [p[1], q[1]], [p[2], q[2]], "-", color=colour,
                lw=lw, solid_capstyle="round", zorder=z)

    # faint outline of the "m" state, so the movement is visible
    if ghost is not None:
        for a, b in SC_BONDS[AA][1:]:
            seg(a, b, S.GRAY_L, 7.0, 1, src=ghost)

    # backbone, gray
    for a, b in BB_BONDS:
        seg(a, b, S.GRAY, 7.0, 2)
    P = np.array([pos[a] for a in BB])
    ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=150, color=S.GRAY_D,
               edgecolors="white", linewidths=1.6, depthshade=False, zorder=4)

    # side chain, dark orange; CA-CB (the axis) emphasised
    for a, b in SC_BONDS[AA]:
        if (a, b) == ("CA", "CB"):
            seg(a, b, S.GREEN_D, 13.0, 3)
        else:
            seg(a, b, S.ORANGE, 8.5, 3)
    Q = np.array([pos[a] for a in ("CB", "CG", "CD1", "CD2")])
    ax.scatter(Q[:, 0], Q[:, 1], Q[:, 2], s=235, color=S.ORANGE,
               edgecolors="white", linewidths=1.8, depthshade=False, zorder=5)

    # ---- rotation arrow: arc of a circle centred on the CA->CB axis
    ca, cb = pos["CA"], pos["CB"]
    ex = (cb - ca) / np.linalg.norm(cb - ca)
    tmp = np.array([0.0, 0.0, 1.0])
    e1 = np.cross(ex, tmp)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(ex, e1)
    c = ca + ex * (0.5 * np.linalg.norm(cb - ca))
    rad, span = 1.15, np.radians(np.linspace(-15, 245, 160))
    arc = c + rad * (np.cos(span)[:, None] * e1 + np.sin(span)[:, None] * e2)
    ax.plot(arc[:, 0], arc[:, 1], arc[:, 2], "-", color=S.GREEN_D, lw=3.6,
            zorder=8, solid_capstyle="round")
    tip = arc[-1]
    tg = tip - arc[-8]
    tg /= np.linalg.norm(tg)
    nm = np.cross(tg, ex)
    nm /= np.linalg.norm(nm)
    for sgn in (+1, -1):
        b = tip - 0.52 * tg + sgn * 0.26 * nm
        ax.plot([tip[0], b[0]], [tip[1], b[1]], [tip[2], b[2]], "-",
                color=S.GREEN_D, lw=3.6, solid_capstyle="round", zorder=9)

    # dashed tie between the reference position of the probe atom and this one
    if ghost is not None:
        p, q = ghost[PROBE], pos[PROBE]
        ax.plot([p[0], q[0]], [p[1], q[1]], [p[2], q[2]], "--",
                color=S.GRAY_D, lw=2.0, zorder=7)

    # atom labels, only on the first panel: the molecule is the same in all three
    if ghost is None:
        lab = {"CA": (r"C$\alpha$", pos["CA"] + np.array([-0.3, 0.0, -0.95])),
               "CB": (r"C$\beta$", pos["CB"] + np.array([0.1, 0.0, 1.15])),
               PROBE: (PROBE_TEX, pos[PROBE] + np.array([0.35, 0.0, 0.85]))}
        for a, (t, p) in lab.items():
            ax.text(p[0], p[1], p[2], t, fontsize=15, color=S.GRAY_D,
                    ha="center", va="center", zorder=10, fontweight="bold")

    ax.set_axis_off()
    ax.text2D(0.5, 1.0, f"{name}        $\\chi_1$ = {angle:+.0f}°".replace("+180", "180"),
              transform=ax.transAxes, ha="center", va="bottom",
              fontsize=20, color=S.BLACK, fontweight="bold")
    ax.text2D(0.5, -0.005, disp_txt, transform=ax.transAxes, ha="center",
              va="top", fontsize=15, color=S.GRAY_D)


def main():
    S.init()
    pid, resi, raw = pick_residue()
    chi1_crystal = chi1_of(raw)
    frames = {name: to_common_frame(set_chi1(raw, ang)) for name, ang in STATES}

    ref = frames["m"]
    disp = {}
    for name, _ in STATES:
        disp[name] = {a: float(np.linalg.norm(frames[name][a] - ref[a]))
                      for a in NEEDED}
    bb_max = max(max(disp[n][a] for a in BB + ["CB"]) for n, _ in STATES)

    # one cube, identical in every panel, sized so nothing is clipped
    allpts = np.array([p for f in frames.values() for p in f.values()])
    ctr = 0.5 * (allpts.max(0) + allpts.min(0))
    span = 0.5 * float((allpts.max(0) - allpts.min(0)).max()) + 1.35

    fig = plt.figure(figsize=(15.2, 6.2))
    for col, (name, ang) in enumerate(STATES):
        ax = fig.add_subplot(1, 3, col + 1, projection="3d")
        if name == "m":
            txt = "reference state\nbackbone fixed"
        else:
            txt = (f"{PROBE_TEX} has moved {disp[name][PROBE]:.2f} Å\n"
                   f"backbone has moved "
                   f"{max(disp[name][a] for a in BB):.2f} Å")
        draw_panel(ax, frames[name], f"“{name}”", ang, txt,
                   ghost=None if name == "m" else frames["m"])
        ax.set_xlim(ctr[0] - span, ctr[0] + span)
        ax.set_ylim(ctr[1] - span, ctr[1] + span)
        ax.set_zlim(ctr[2] - span, ctr[2] + span)
        ax.view_init(elev=14, azim=-84)
        ax.set_box_aspect((1, 1, 1), zoom=1.95)

    fig.text(0.5, 0.985,
             "Same amino acid, same backbone. One dihedral angle — one knob — "
             "is the only thing that changes.",
             ha="center", va="top", fontsize=18, color=S.BLACK)
    fig.text(0.5, 0.085,
             f"Green: the C$\\alpha$–C$\\beta$ bond — the rotation axis — and the "
             f"$\\chi_1$ rotation about it. Dark orange: side-chain atoms. "
             f"Gray: backbone N–C$\\alpha$–C–O, bit-identical in all three panels. "
             f"Pale gray: the “m” side chain, for reference.\n"
             f"Measured geometry: {AA} {resi} of crystal structure {pid} "
             f"(deposited $\\chi_1$ = {chi1_crystal:+.1f}°); bond lengths, bond "
             f"angles and $\\chi_2$ kept, distal atoms rigidly rotated about "
             f"C$\\alpha$–C$\\beta$ to each ideal $\\chi_1$. Displacements are "
             f"relative to “m”; the three states are 120° apart, so “t” and “p” "
             f"move the same distance from “m”.",
             ha="center", va="top", fontsize=12, color=S.GRAY)
    fig.text(0.006, 0.992, "MEASURED GEOMETRY", ha="left", va="top",
             fontsize=10.5, color=S.GRAY_L, fontweight="bold")
    fig.subplots_adjust(left=0.0, right=1.0, top=0.845, bottom=0.235,
                        wspace=0.0)

    meta = dict(
        amino_acid=AA, source="data/crystal (experimental PDB structures)",
        pdb_id=pid, resseq=resi,
        selection_rule=("first LEU with N,CA,C,O,CB,CG,CD1,CD2 present, "
                        "sorted filename order, sequence order"),
        chi1_crystal_deg=chi1_crystal,
        construction=("rigid rotation of CG,CD1,CD2 about CA->CB to exact "
                      "chi1; bond lengths, bond angles and chi2 preserved"),
        states={n: a for n, a in STATES},
        displacement_from_m_state_A={n: disp[n] for n, _ in STATES},
        max_backbone_or_CB_displacement_A=bb_max,
        kind="measured/derived (not schematic)")
    paths = S.save(fig, OUT, "fig2_what_is_a_rotamer")
    (OUT / "fig2_what_is_a_rotamer.json").write_text(json.dumps(meta, indent=2))
    for p in paths:
        print("wrote", p)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
