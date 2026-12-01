"""Rotamer libraries, ideal covalent geometry, and van der Waals radii.

Three tables, three different jobs, three different provenances -- kept apart
on purpose so a number is never used with the wrong error bar.

`ROTAMER_LIBRARY` is the penultimate rotamer library (Lovell, Word, Richardson
& Richardson, Proteins 40:389-408, 2000), the library Dunbrack-style class
assignment is conventionally done against. Modal chi values only; the
population frequencies are not used, because this project measures the
frequencies in its own dataset and comparing the two is one of the sanity
checks in T1. Every mode in this table is re-measured empirically in
`reports/T1_ceiling.md`, so a wrong entry here shows up as a disagreement
rather than propagating silently.

`IDEAL_GEOMETRY` is Engh & Huber (Int. Tables Cryst. F, ch. 18.3, 2001) for
backbone bonds and angles. Residue-specific side-chain entries at that quality
are not reproduced here; side-chain bonds fall back on generic sp3 ideals and
are flagged `generic=True`, so a z-score computed against them is reported as
indicative rather than as an Engh-Huber z-score.

`VDW_RADII` is the MolProbity/Reduce set used by its clashscore.
"""
from __future__ import annotations

# --------------------------------------------------------------------------
# Rotamer library: modal chi values in degrees, in (-180, 180].
# Keys are the Dunbrack p/t/m names: p ~ +60, t ~ 180, m ~ -60, one letter per
# chi. A class is assigned only when EVERY chi is within the acceptance window
# of a mode; otherwise the residue is labelled `outlier` and kept.
# --------------------------------------------------------------------------
ROTAMER_LIBRARY: dict[str, dict[str, tuple[float, ...]]] = {
    "LEU": {
        "pp": (62.0, 80.0),
        "tp": (-177.0, 65.0),
        "tt": (-172.0, 145.0),
        "mp": (-85.0, 65.0),
        "mt": (-65.0, 175.0),
    },
    "VAL": {
        "p": (63.0,),
        "t": (175.0,),
        "m": (-60.0,),
    },
    "THR": {
        "p": (59.0,),
        "t": (-171.0,),
        "m": (-61.0,),
    },
    # MET has three chi angles; classes here are over (chi1, chi2) only, which
    # is what T6 steers. chi3 is recorded but not classified: it is a
    # near-free rotation about the C-S bond and binning it adds noise, not
    # information.
    "MET": {
        "pt": (62.0, 180.0),
        "tp": (-177.0, 65.0),
        "tt": (-177.0, 180.0),
        "mt": (-67.0, 180.0),
        "mm": (-65.0, -65.0),
    },
}

# Number of chi angles each residue type's rotamer class is defined over.
N_CHI_CLASSIFIED = {"LEU": 2, "VAL": 1, "THR": 1, "MET": 2}

# Acceptance half-window in degrees. Dunbrack-style assignment has no single
# canonical window; +/-40 deg is the value this project fixes, chosen because
# it is just under half the ~120 deg spacing between staggered chi1 wells, so
# the windows of two classes differing in one chi cannot overlap.
ACCEPT_WINDOW = 40.0

OUTLIER = "outlier"

# --------------------------------------------------------------------------
# Ideal covalent geometry and covalent topology.
#
# Sourced from the vendored OpenFold's `stereo_chemical_props.txt`, which is
# the Engh & Huber literature table (per-residue-type bond lengths and bond
# angles, each with a standard deviation, for all 21 types). Using it rather
# than a hand-copied subset means every side-chain z-score in T4 is a real
# Engh-Huber z-score, not a generic sp3 approximation, and it removes a table
# that would otherwise have to be trusted on this project's say-so.
#
# The same source supplies the covalent bond graph, which the clash metric
# needs in order to exclude bonded and 1-3 pairs for every residue type --
# including the neighbours of an edited residue, which can be any type.
# --------------------------------------------------------------------------
import functools


def _openfold_rc():
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    for p in (root / "vendor" / "shims", root / "vendor" / "la-proteina"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from openfold.np import residue_constants as rc
    return rc


@functools.lru_cache(maxsize=1)
def ideal_geometry():
    """(bonds, angles) keyed by residue name.

    bonds[aa]  -> {(a, b): (length_A, sd_A)}      undirected, both orders stored
    angles[aa] -> {(a, b, c): (angle_deg, sd_deg)} undirected in a/c
    """
    import math
    rc = _openfold_rc()
    res_bonds, _, res_angles = rc.load_stereo_chemical_props()
    bonds, angles = {}, {}
    for aa, bl in res_bonds.items():
        d = {}
        for b in bl:
            d[(b.atom1_name, b.atom2_name)] = (b.length, b.stddev)
            d[(b.atom2_name, b.atom1_name)] = (b.length, b.stddev)
        bonds[aa] = d
    for aa, al in res_angles.items():
        d = {}
        for a in al:
            deg = math.degrees(a.angle_rad)
            sd = math.degrees(a.stddev)
            d[(a.atom1_name, a.atom2_name, a.atom3name)] = (deg, sd)
            d[(a.atom3name, a.atom2_name, a.atom1_name)] = (deg, sd)
        angles[aa] = d
    return bonds, angles


@functools.lru_cache(maxsize=1)
def bond_graph():
    """aa -> {atom: set(bonded atoms)}, intra-residue covalent bonds only."""
    bonds, _ = ideal_geometry()
    graph = {}
    for aa, d in bonds.items():
        g = {}
        for a, b in d:
            g.setdefault(a, set()).add(b)
        graph[aa] = g
    return graph


# Inter-residue peptide bond C(i)-N(i+1): (trans, cis) lengths and the sd.
@functools.lru_cache(maxsize=1)
def peptide_bond():
    rc = _openfold_rc()
    return rc.between_res_bond_length_c_n, rc.between_res_bond_length_stddev_c_n


# --------------------------------------------------------------------------
# van der Waals radii, Angstrom (MolProbity / Reduce), taken from the same
# vendored table so there is one source of truth; `check_vdw` asserts the
# values this project documents are the ones actually in use.
# --------------------------------------------------------------------------
VDW_RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}
CLASH_OVERLAP = 0.4                  # MolProbity's "serious clash" threshold


def check_vdw() -> None:
    rc = _openfold_rc()
    assert rc.van_der_waals_radius == VDW_RADII, (
        rc.van_der_waals_radius, VDW_RADII)


# Ideal Cbeta position is fixed by the N/CA/C frame; the coefficients are the
# standard construction used by AlphaFold and trRosetta. Deviation beyond
# CB_DEV_OUTLIER is a MolProbity CBETADEV outlier.
CB_IDEAL_COEFFS = (-0.58273431, 0.56802827, -0.54067466)
CB_DEV_OUTLIER = 0.25                # Angstrom

# Improper dihedral N-C-CA-CB, which fixes the L-amino-acid chirality. A
# D-amino acid has the opposite sign. Value measured on natives in T4.
CB_CHIRALITY_SIGN = +1
