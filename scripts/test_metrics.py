#!/usr/bin/env python
"""T4 unit tests: every metric against a case computed by hand.

Synthetic geometries with known answers, so a sign error or a unit error fails
here rather than surfacing as a surprising result in T3.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from laprot.constants import ATOM37_INDEX as AI
from latentrot import constants as C
from latentrot import metrics as M
from latentrot import rotamers as R

FAILED = []


def check(name, got, want, tol=1e-6):
    ok = (abs(got - want) <= tol) if isinstance(want, float) else (got == want)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: got {got!r}, want {want!r}")
    if not ok:
        FAILED.append(name)


def blank(L=3):
    return np.zeros((L, 37, 3)), np.zeros((L, 37), dtype=bool)


# ---------------------------------------------------------------- rotamers
print("rotamer labelling")
# chi1 = -65, chi2 = 175 is LEU mt exactly; mode_dist must be 0.
lab = R.classify(np.array(["LEU"]), np.array([[-65.0, 175.0, np.nan, np.nan]]))
check("LEU (-65,175) -> mt", lab["rotamer"][0], "mt")
check("mt mode_dist", lab["mode_dist"][0], 0.0)
# 40 deg away on chi2 only: still inside the window (boundary case, inclusive).
lab = R.classify(np.array(["LEU"]), np.array([[-65.0, 215.0, np.nan, np.nan]]))
check("LEU chi2 +40 -> mt (window is inclusive)", lab["rotamer"][0], "mt")
check("boundary mode_dist", lab["mode_dist"][0], 40.0, 1e-9)
# 41 deg away: outlier.
lab = R.classify(np.array(["LEU"]), np.array([[-65.0, 216.0, np.nan, np.nan]]))
check("LEU chi2 +41 -> outlier", lab["rotamer"][0], "outlier")
# Exactly between mt (-65,175) and tp (-177,65): outlier, and the bin shows it.
lab = R.classify(np.array(["LEU"]), np.array([[-121.0, 120.0, np.nan, np.nan]]))
check("LEU between wells -> outlier", lab["rotamer"][0], "outlier")
# chi2 = 120 is already in the t bin (|chi| >= 120), so the bin here is tt:
# the staggered partition and the library wells disagree about this side
# chain, which is exactly the case the two labels exist to expose.
check("between wells bin is still defined", lab["bin"][0], "tt")
# Wrapping: chi1 = 180 and chi1 = -180 are the same angle.
check("wrap180(180) == 180", float(R.wrap180(180.0)), 180.0)
check("wrap180(-180) == 180", float(R.wrap180(-180.0)), 180.0)
check("circ_dist(179, -179) == 2", float(R.circ_dist(179.0, -179.0)), 2.0, 1e-9)

# ---------------------------------------------------------- ideal Cbeta
print("ideal Cbeta")
# Place N/CA/C at the OpenFold rigid-group ideal positions for LEU; the
# construction must then reproduce that table's CB to within rounding.
rc_pos = {a: np.array(p) for a, _, p in
          C._openfold_rc().rigid_group_atom_positions["LEU"]}
cb = M.ideal_cb(rc_pos["N"], rc_pos["CA"], rc_pos["C"])
check("ideal_cb matches OpenFold rigid-group CB (<0.02 A)",
      float(np.linalg.norm(cb - rc_pos["CB"])) < 0.02, True)

# ------------------------------------------------- backbone displacement
print("backbone displacement")
coords, mask = blank(3)
for i in range(3):
    coords[i, AI["CA"]] = [3.8 * i, 0, 0]
    coords[i, AI["N"]] = [3.8 * i - 1.0, 0.5, 0]
    coords[i, AI["C"]] = [3.8 * i + 1.0, 0.5, 0]
    coords[i, AI["O"]] = [3.8 * i + 1.0, 1.7, 0]
    coords[i, AI["CB"]] = [3.8 * i, -1.0, 0.8]
    mask[i, [AI[a] for a in ("N", "CA", "C", "O", "CB")]] = True
dec = coords.copy()
# move N by 0.3 along z, C by 0.4, O by 0 -> RMSD = sqrt((0.09+0.16+0)/3)
dec[1, AI["N"], 2] += 0.3
dec[1, AI["C"], 2] += 0.4
r = M.backbone_displacement(dec, coords, mask, np.array([1, 2, 3]), 1)
check("N/C/O RMSD", r["bb_rmsd_NCO"], float(np.sqrt((0.09 + 0.16) / 3)), 1e-9)
check("cb_dev is 0 when CB did not move", r["cb_dev"], 0.0)
# Calpha moved -> must raise
dec2 = coords.copy()
dec2[1, AI["CA"], 0] += 0.01
try:
    M.backbone_displacement(dec2, coords, mask, np.array([1, 2, 3]), 1)
    check("moved Calpha raises", False, True)
except AssertionError:
    check("moved Calpha raises", True, True)

# ------------------------------------------------------------- geometry
print("geometry validity")
# Build a LEU with exact Engh-Huber bond lengths -> every bond z must be ~0.
bonds, angles = C.ideal_geometry()
coords, mask = blank(1)
L = 1.521   # CB-CG ideal for LEU
coords[0, AI["CA"]] = [0, 0, 0]
coords[0, AI["CB"]] = [bonds["LEU"][("CA", "CB")][0], 0, 0]
coords[0, AI["CG"]] = coords[0, AI["CB"]] + [L, 0, 0]
mask[0, [AI["CA"], AI["CB"], AI["CG"]]] = True
g = M.geometry_validity(coords, mask, np.array(["LEU"]), 0)
check("exact CB-CG bond gives z ~ 0", g["bond_z_max"] < 1e-6, True)
check("two ideal bonds counted", g["n_bonds"], 2)
# Stretch CB-CG by exactly one sd -> z = 1.
sd = bonds["LEU"][("CB", "CG")][1]
coords[0, AI["CG"]] = coords[0, AI["CB"]] + [L + sd, 0, 0]
g = M.geometry_validity(coords, mask, np.array(["LEU"]), 0)
check("one-sd stretch gives z = 1", g["bond_z_max"], 1.0, 1e-6)

# ------------------------------------------------------------- clashes
print("clashes")
# An isolated real leucine must have no clashes with itself. A hand-placed
# "plausible" side chain is not good enough for this check and neither are
# OpenFold's `rigid_group_atom_positions`, which are expressed per rigid
# group in each group's own local frame -- stacking them superimposes three
# different frames and produces a 2.9 A overlap. So the case is taken from a
# real 1.8 A crystal structure, and the claim being tested is exactly the one
# that matters: a physically valid leucine scores zero.
from latentrot import dataset as D

st = D.load_chain(D.download_pdb("1UBQ", "data/pdb"))
leu = int(np.flatnonzero(st["resname"] == "LEU")[0])
c0 = M.clashes(st["coords"], st["mask"], st["resname"], leu)
check("real leucine, whole structure, no clashes", c0["n_clashes"], 0)
check("pairs were actually examined", c0["n_pairs"] > 1000, True)
check("max overlap stays under the 0.4 A cut", c0["max_vdw_overlap"] < 0.4, True)

# Bonded and 1-3 pairs inside that same residue are what would otherwise
# dominate: CB-CG is 1.52 A, an overlap of 1.88. Force CD1 and CD2 (1-3
# through CG) to 2.0 A and confirm they stay excluded.
coords = st["coords"].copy()
coords[leu, AI["CD2"]] = coords[leu, AI["CD1"]] + [0, 2.0, 0]
check("1-3 pair CD1/CD2 excluded",
      M.clashes(coords, st["mask"], st["resname"], leu)["n_clashes"], 0)

# A single clean cross pair: strip two residues down so exactly one atom pair
# is in contact, otherwise the count measures the test geometry.
coords, mask = blank(3)
rn = np.array(["LEU"] * 3)
mask[0, [AI["CA"], AI["CB"], AI["CG"]]] = True
mask[2, [AI["CA"], AI["CG"]]] = True
coords[0, AI["CA"]] = [0, 0, 0]
coords[0, AI["CB"]] = [1.5, 0, 0]
coords[0, AI["CG"]] = [3.0, 0, 0]
coords[2, AI["CA"]] = [100.0, 0, 0]
coords[2, AI["CG"]] = [5.0, 0, 0]          # 2.0 A from CG(0), 3.5 from CB(0)
c0 = M.clashes(coords, mask, rn, 0)
check("placed contact gives 1 clash", c0["n_clashes"], 1)
check("overlap = 1.70+1.70-2.00", c0["max_vdw_overlap"], 1.40, 1e-9)
check("clash partner is residue 2", c0["clash_partner_resi"], 2)
# CB(0)-CG(2) sits at 3.5 A, overlap -0.1: below the cut, must not count.
check("sub-threshold contact not counted", c0["n_clashes"], 1)

# A 1-5 pair inside one residue IS counted, which is the behaviour that
# distinguishes per-pair graph distance from excluding the residue wholesale:
# MET's CE against its own N, five bonds away, placed at 1.90 A.
coords, mask = blank(3)
mask[0, [AI[a] for a in ("N", "CA", "CB", "CG", "SD", "CE")]] = True
coords[0, AI["N"]] = [0, 0, 0]
# CA is pushed to z = -1.0 so that CE-CA lands at 3.27 A (overlap 0.13,
# under the cut). At z = -0.6 it was 2.92 A, an overlap of 0.49, which the
# metric counted -- correctly, since CE-CA is four bonds. The point of this
# case is one counted pair, so the other near-contact is moved out of range
# rather than excused.
coords[0, AI["CA"]] = [1.5, 0, -1.0]
coords[0, AI["CB"]] = [2.0, 1.4, -1.0]
coords[0, AI["CG"]] = [3.5, 1.8, -1.0]
coords[0, AI["SD"]] = [3.6, 2.5, 0.9]
coords[0, AI["CE"]] = [0, 0, 1.9]
cm = M.clashes(coords, mask, np.array(["MET"] * 3), 0)
check("1-5 intra-residue pair IS counted", cm["n_clashes"], 1)
check("1-5 overlap = 1.70+1.55-1.90", cm["max_vdw_overlap"], 1.35, 1e-9)

# ------------------------------------------------- rotamer outlier fraction
print("rotamer outlier fraction")
# Build four residues directly from chi angles is circular; instead check the
# bookkeeping: ALA is unclassifiable and must be excluded from the
# denominator, not counted as a non-outlier.
coords, mask = blank(3)
for i in range(3):
    for a in ("N", "CA", "C", "CB"):
        coords[i, AI[a]] = [[0, 0, 0], [1.5, 0, 0], [2.0, 1.4, 0], [2.1, -0.8, 1.2]][
            ("N", "CA", "C", "CB").index(a)]
        coords[i, AI[a]] = coords[i, AI[a]] + [50.0 * i, 0, 0]
        mask[i, AI[a]] = True
frac = M.rotamer_outlier_fraction(coords, mask, np.array(["ALA", "ALA", "ALA"]))
check("all-ALA structure gives NaN, not 0", bool(np.isnan(frac)), True)

print()
if FAILED:
    print(f"{len(FAILED)} FAILED: {FAILED}")
    raise SystemExit(1)
print("all metric unit tests pass")
