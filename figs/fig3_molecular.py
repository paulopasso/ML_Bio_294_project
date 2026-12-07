"""Figure 3: molecular view of three successful rotamer interventions.

This REPRODUCES the Part B intervention exactly (same directions, same frame,
same decoder call as scripts/part_b.py) for three selected cases and writes the
before/after all-atom structures to disk as PDB, then renders them.

Selection rule, fixed before looking at any picture:
  1. keep dose-6 "direction"-arm cases that are fully successful on the
     strictest criterion: target rotamer reached AND decoded identity unchanged
     AND zero new clashes AND backbone shift < 0.10 A;
  2. take the three most frequent amino-acid types among those cases, so the
     examples are typical rather than exotic;
  3. within each type, order by |chi1_new - ideal(target)| and take the MEDIAN
     case, not the closest. The median is the point: these are ordinary
     successes, not the best ones available.

No PyMOL on this machine, so rendering is matplotlib 3-D sticks from the same
coordinates that are written to the PDB files; the PDBs are provided so the
figure can be regenerated in PyMOL unchanged.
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
from laprot.canonical import backbone_frame
from laprot.constants import AA_INDEX, ATOM37_INDEX, CHI_ATOMS
from laprot.encoder import Autoencoder
from laprot.features import chi_angles, load_atom37, rotamer_state
from laprot.steering import backbone_shift, clash_count, state_direction

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures_talk"
PDBDIR = OUT / "fig3_structures"

CAN = [f"can{k}" for k in range(8)]
DOSE = 6.0
IDEAL = {"m": -60.0, "t": 180.0, "p": 60.0}
BB = ["N", "CA", "C", "O"]

# covalent bonds inside a residue's side chain, by atom-name pairs
SC_BONDS = {
    "SER": [("CA", "CB"), ("CB", "OG")],
    "THR": [("CA", "CB"), ("CB", "OG1"), ("CB", "CG2")],
    "VAL": [("CA", "CB"), ("CB", "CG1"), ("CB", "CG2")],
    "CYS": [("CA", "CB"), ("CB", "SG")],
    "ASP": [("CA", "CB"), ("CB", "CG"), ("CG", "OD1"), ("CG", "OD2")],
    "ASN": [("CA", "CB"), ("CB", "CG"), ("CG", "OD1"), ("CG", "ND2")],
    "ILE": [("CA", "CB"), ("CB", "CG1"), ("CB", "CG2"), ("CG1", "CD1")],
    "LEU": [("CA", "CB"), ("CB", "CG"), ("CG", "CD1"), ("CG", "CD2")],
    "GLU": [("CA", "CB"), ("CB", "CG"), ("CG", "CD"), ("CD", "OE1"), ("CD", "OE2")],
    "GLN": [("CA", "CB"), ("CB", "CG"), ("CG", "CD"), ("CD", "OE1"), ("CD", "NE2")],
    "MET": [("CA", "CB"), ("CB", "CG"), ("CG", "SD"), ("SD", "CE")],
    "LYS": [("CA", "CB"), ("CB", "CG"), ("CG", "CD"), ("CD", "CE"), ("CE", "NZ")],
    "ARG": [("CA", "CB"), ("CB", "CG"), ("CG", "CD"), ("CD", "NE"), ("NE", "CZ"),
            ("CZ", "NH1"), ("CZ", "NH2")],
    "HIS": [("CA", "CB"), ("CB", "CG"), ("CG", "ND1"), ("ND1", "CE1"),
            ("CE1", "NE2"), ("NE2", "CD2"), ("CD2", "CG")],
    "PHE": [("CA", "CB"), ("CB", "CG"), ("CG", "CD1"), ("CD1", "CE1"),
            ("CE1", "CZ"), ("CZ", "CE2"), ("CE2", "CD2"), ("CD2", "CG")],
    "TYR": [("CA", "CB"), ("CB", "CG"), ("CG", "CD1"), ("CD1", "CE1"),
            ("CE1", "CZ"), ("CZ", "CE2"), ("CE2", "CD2"), ("CD2", "CG"),
            ("CZ", "OH")],
    "TRP": [("CA", "CB"), ("CB", "CG"), ("CG", "CD1"), ("CD1", "NE1"),
            ("NE1", "CE2"), ("CE2", "CD2"), ("CD2", "CG"), ("CE2", "CZ2"),
            ("CZ2", "CH2"), ("CH2", "CZ3"), ("CZ3", "CE3"), ("CE3", "CD2")],
}


def fit_directions(train, min_per_state=40):
    out = {}
    for aa, g in train.groupby("aa3"):
        Z, st = g[CAN].to_numpy(float), g.rotamer.to_numpy()
        for src, dst in (("m", "t"), ("t", "m"), ("m", "p"), ("p", "m")):
            if (st == src).sum() < min_per_state or (st == dst).sum() < min_per_state:
                continue
            d, sd = state_direction(Z, st, src, dst)
            if d is not None and sd > 0:
                out[(aa, src, dst)] = (d, sd)
    return out


def ang_err(chi, target):
    d = abs((chi - IDEAL[target] + 180) % 360 - 180)
    return float(d)


def select(df, k=3):
    d = df[(df.dose == DOSE) & (df.arm == "direction")].copy()
    d = d[(d.new_state == d.target) & d.identity_ok & (d.clashes == 0)
          & (d.bb_shift < 0.10)]
    d["err"] = [ang_err(c, t) for c, t in zip(d.chi1_new, d.target)]
    top = d.aa3.value_counts().index[:k]
    picks = []
    for aa in top:
        g = d[d.aa3 == aa].sort_values(["err", "pid", "resi"]).reset_index(drop=True)
        picks.append(g.iloc[len(g) // 2])
    return pd.DataFrame(picks), d


def write_pdb(path, coords, mask, resnames, resseq, title):
    lines = [f"REMARK   1 {title}"]
    n = 1
    for i, rn in enumerate(resnames):
        for name, k in ATOM37_INDEX.items():
            if not mask[i, k]:
                continue
            x, y, z = coords[i, k]
            el = name[0]
            lines.append(
                f"ATOM  {n:5d} {name:<4s}{rn:>3s} A{int(resseq[i]):4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2s}")
            n += 1
    lines.append("END")
    Path(path).write_text("\n".join(lines) + "\n")


def ghost(ax, coords, mask, resnames, i):
    """Faint outline of the pre-intervention side chain, for the after panel."""
    rn = resnames[i]
    pos = {nm: coords[i, ATOM37_INDEX[nm]] for nm in ATOM37_INDEX
           if mask[i, ATOM37_INDEX[nm]]}
    for a, b in SC_BONDS.get(rn, []):
        if a in pos and b in pos:
            ax.plot(*zip(pos[a], pos[b]), "-", color=S.GRAY_L, lw=5.0,
                    solid_capstyle="round", zorder=2, alpha=0.95)


def draw(ax, coords, mask, resnames, i, colour, label, lim=None):
    """Sticks for residue i's side chain plus the local backbone trace."""
    rn = resnames[i]
    pos = {nm: coords[i, ATOM37_INDEX[nm]] for nm in ATOM37_INDEX
           if mask[i, ATOM37_INDEX[nm]]}

    # local backbone trace, +/- 4 residues, thin gray
    lo, hi = max(0, i - 4), min(len(resnames), i + 5)
    ca = np.array([coords[j, ATOM37_INDEX["CA"]] for j in range(lo, hi)
                   if mask[j, ATOM37_INDEX["CA"]]])
    if len(ca) > 1:
        ax.plot(ca[:, 0], ca[:, 1], ca[:, 2], "-", color=S.GRAY_L,
                lw=4.0, solid_capstyle="round", zorder=1)

    # residue backbone N-CA-C-O in gray
    for a, b in (("N", "CA"), ("CA", "C"), ("C", "O")):
        if a in pos and b in pos:
            p, q = pos[a], pos[b]
            ax.plot(*zip(p, q), "-", color=S.GRAY, lw=5.0,
                    solid_capstyle="round", zorder=2)

    # side chain sticks
    chi_names = CHI_ATOMS[rn][0] if rn in CHI_ATOMS else None
    rot_pair = (chi_names[1], chi_names[2]) if chi_names else None
    for a, b in SC_BONDS.get(rn, []):
        if a not in pos or b not in pos:
            continue
        p, q = pos[a], pos[b]
        is_rot = rot_pair and {a, b} == set(rot_pair)
        ax.plot(*zip(p, q), "-",
                color=S.ORANGE if is_rot else colour,
                lw=8.5 if is_rot else 6.0, solid_capstyle="round",
                zorder=4 if is_rot else 3)
    # side-chain atoms as dots
    sc = [nm for nm in pos if nm not in BB]
    if sc:
        P = np.array([pos[nm] for nm in sc])
        ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=60, color=colour,
                   edgecolors="white", linewidths=1.2, depthshade=False, zorder=5)
    # the four chi1 atoms get an outline
    if chi_names:
        Q = np.array([pos[nm] for nm in chi_names if nm in pos])
        if len(Q):
            ax.scatter(Q[:, 0], Q[:, 1], Q[:, 2], s=95, facecolors="none",
                       edgecolors=S.ORANGE, linewidths=1.8, depthshade=False,
                       zorder=6)
    ax.set_axis_off()
    ax.set_title(label, fontsize=13, color=S.GRAY_D, pad=0)
    return pos


def main() -> None:
    S.init()
    PDBDIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_parquet(ROOT / "results/canonicalised.parquet")
    steer = pd.read_parquet(ROOT / "results/steering.parquet")
    dirs = fit_directions(train)
    picks, pool = select(steer)
    ae = Autoencoder(str(ROOT / "checkpoints/AE1_ucond_512.ckpt"))

    cases = []
    for _, row in picks.iterrows():
        path = ROOT / "data/structures" / f"{row.pid}.pdb"
        st = load_atom37(path)
        aa = np.array([AA_INDEX[r] for r in st["resname"]])
        X, M = np.nan_to_num(st["coords"]), st["mask"]
        i = int(row.resi)
        src, dst = row.transition.split("->")
        d, sd = dirs[(row.aa3, src, dst)]

        R = backbone_frame(X[i, 0], X[i, 1], X[i, 2])
        Xc = (X - X[i, 1]) @ R.T
        z = ae.encode(Xc, M, aa, st["resseq"])["mean"]
        ca_nm = Xc[:, 1, :] * 0.1
        ca_nm = ca_nm - ca_nm.mean(0)

        Zb = np.repeat(z[None], 2, axis=0)
        Zb[1, i, :] += DOSE * sd * d
        dec = ae.decode(Zb, ca_nm)
        c0, m0 = dec["coords_ang"][0], dec["atom_mask"][0]
        c1, m1 = dec["coords_ang"][1], dec["atom_mask"][1]

        chi_b = chi_angles(c0, m0, st["resname"])[i, 0]
        chi_a = chi_angles(c1, m1, st["resname"])[i, 0]
        ca_shift = float(np.linalg.norm(
            c1[i, ATOM37_INDEX["CA"]] - c0[i, ATOM37_INDEX["CA"]]))

        stem = f"{row.pid}_res{i}_{row.aa3}_{src}to{dst}"
        write_pdb(PDBDIR / f"{stem}_before.pdb", c0, m0, st["resname"],
                  st["resseq"], f"decoded, dose 0 ({stem})")
        write_pdb(PDBDIR / f"{stem}_after.pdb", c1, m1, st["resname"],
                  st["resseq"], f"decoded, dose {DOSE} ({stem})")

        cases.append(dict(
            pid=row.pid, resi=i, aa3=row.aa3, transition=row.transition,
            target=dst, chi1_crystal=float(row.chi1_true),
            chi1_before=float(chi_b), chi1_after=float(chi_a),
            state_before=str(rotamer_state(np.array([chi_b]))[0]),
            state_after=str(rotamer_state(np.array([chi_a]))[0]),
            decoded_identity_before=str(st["resname"][i]),
            decoded_identity_after=str(st["resname"][i]),
            identity_preserved=bool(dec["aatype"][1][i] == aa[i]),
            clashes_before=int(clash_count(c0, m0, i)),
            clashes_after=int(clash_count(c1, m1, i)),
            backbone_shift_A=float(backbone_shift(c0, c1, i)),
            ca_displacement_A=ca_shift,
            angular_error_from_ideal_deg=ang_err(chi_a, dst),
            structures=[f"fig3_structures/{stem}_before.pdb",
                        f"fig3_structures/{stem}_after.pdb"],
            _render=(c0, m0, c1, m1, st["resname"], i)))

    # ------------------------------------------------------------- render
    fig = plt.figure(figsize=(13.8, 8.4))
    for col, case in enumerate(cases):
        c0, m0, c1, m1, rn, i = case.pop("_render")
        # identical camera per column: centre on CB, fixed elev/azim, same span
        cb = c0[i, ATOM37_INDEX["CB"]] if m0[i, ATOM37_INDEX["CB"]] else c0[i, 1]
        span = 3.9
        for rowi, (cc, mm, colour, lab) in enumerate(
                ((c0, m0, S.GRAY_D, "before  (dose 0)"),
                 (c1, m1, S.GREEN, f"after  (dose {DOSE:.0f})"))):
            ax = fig.add_subplot(2, 3, rowi * 3 + col + 1, projection="3d")
            if rowi == 1:
                ghost(ax, c0, m0, rn, i)
            draw(ax, cc, mm, rn, i, colour, lab)
            ax.set_xlim(cb[0] - span, cb[0] + span)
            ax.set_ylim(cb[1] - span, cb[1] + span)
            ax.set_zlim(cb[2] - span, cb[2] + span)
            ax.view_init(elev=18, azim=-62)
            ax.set_box_aspect((1, 1, 1), zoom=1.55)
            if rowi == 0:
                ax.text2D(0.5, 1.12,
                          f"{case['aa3']} {case['resi']}  ·  {case['pid']}\n"
                          f"{case['transition']}",
                          transform=ax.transAxes, ha="center", va="bottom",
                          fontsize=14, color=S.BLACK, fontweight="bold")
            else:
                ax.text2D(0.5, -0.02,
                          f"$\\chi_1$: {case['chi1_before']:+.0f}° "
                          f"$\\rightarrow$ {case['chi1_after']:+.0f}°   "
                          f"(target {case['target']}, ideal "
                          f"{IDEAL[case['target']]:+.0f}°)\n"
                          f"identity kept · clashes "
                          f"{case['clashes_before']}$\\rightarrow$"
                          f"{case['clashes_after']} · C$\\alpha$ moved "
                          f"{case['ca_displacement_A']:.2e} Å",
                          transform=ax.transAxes, ha="center", va="top",
                          fontsize=11.5, color=S.GRAY_D)

    fig.text(0.5, 0.045,
             "Orange: the rotated C$\\alpha$–C$\\beta$ bond and the four atoms "
             "defining $\\chi_1$ (N–C$\\alpha$–C$\\beta$–X$\\gamma$). Gray: backbone, "
             "identical in both rows. Pale gray in the lower row: the "
             "pre-intervention side chain.\nIdentical camera within each column. "
             "Cases chosen by a fixed rule (median angular error among fully "
             "successful dose-6 cases of the three commonest residue types), "
             "not by appearance.",
             ha="center", va="top", fontsize=11.5, color=S.GRAY)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.91, bottom=0.145,
                        wspace=-0.02, hspace=0.10)
    paths = S.save(fig, OUT, "fig3_molecular_steering")
    meta = {"selection_rule": __doc__.split("Selection rule")[1].split("No PyMOL")[0].strip(),
            "n_fully_successful_dose6_cases": int(len(pool)),
            "dose": DOSE, "cases": cases,
            "rotamer_bins": "t: chi1>=120 or chi1<-120; p: 0<=chi1<120; m: -120<=chi1<0"}
    (OUT / "fig3_molecular_steering.json").write_text(json.dumps(meta, indent=2))
    for p in paths:
        print("wrote", p)
    print(json.dumps({k: v for k, v in meta.items() if k != "cases"}, indent=2))
    for c in cases:
        print(f"  {c['pid']} {c['aa3']}{c['resi']} {c['transition']}: "
              f"chi1 {c['chi1_before']:+.1f} -> {c['chi1_after']:+.1f}, "
              f"CA moved {c['ca_displacement_A']:.2e} A, "
              f"clashes {c['clashes_before']}->{c['clashes_after']}")


if __name__ == "__main__":
    main()
