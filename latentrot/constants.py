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


# ==========================================================================
# Part B additions (PLAN_T8_T13). Everything below is new vocabulary for
# T8-T13 and nothing above it is changed, so every Part A number stays
# reproducible from the same module.
# ==========================================================================

# --------------------------------------------------------------------------
# chi counts, for T9's central regression.
#
# The count is "how many chi angles the residue type possesses", which is the
# quantity the fibered hypothesis predicts fiber dimension should track. It is
# NOT the same as `N_CHI_CLASSIFIED`, which is how many this project bins into
# rotamer classes (at most two, because a three-fold staggered bin is only
# meaningful for an sp3-sp3 bond).
#
# PRO is listed but is excluded from every chi-count regression: the pyrrolidine
# ring closure makes chi1 and chi2 non-independent, so it does not have two free
# degrees of freedom the way the count implies. It is reported on its own.
# --------------------------------------------------------------------------
N_CHI_TOTAL = {
    "GLY": 0, "ALA": 0,
    "VAL": 1, "SER": 1, "CYS": 1, "THR": 1,
    "LEU": 2, "ILE": 2, "ASP": 2, "ASN": 2, "PHE": 2, "TYR": 2,
    "HIS": 2, "TRP": 2, "PRO": 2,
    "MET": 3, "GLU": 3, "GLN": 3,
    "LYS": 4, "ARG": 4,
}
CHI_REGRESSION_EXCLUDE = ("PRO",)

# --------------------------------------------------------------------------
# Rotamer library entries for the four types T10 step 6 adds. Same source as
# the Part A entries (Lovell et al. 2000, penultimate library), same
# convention: modal chi only, classified over at most two chi.
#
# All four were chosen partly because both of their classified chi are about
# sp3-sp3 bonds, so the staggered p/t/m scheme the project already uses is the
# right scheme for them. That is not true of ASN/ASP/HIS/PHE/TYR/TRP chi2,
# whose terminal bond is not three-fold, which is why those types are not
# given library entries here rather than being given wrong ones.
# --------------------------------------------------------------------------
ROTAMER_LIBRARY.update({
    "SER": {
        "p": (64.0,),
        "t": (178.0,),
        "m": (-65.0,),
    },
    "ILE": {
        "pp": (62.0, 100.0),
        "pt": (62.0, 170.0),
        "tp": (-177.0, 66.0),
        "tt": (-177.0, 165.0),
        "mp": (-65.0, 100.0),
        "mt": (-65.0, 170.0),
        "mm": (-57.0, -60.0),
    },
    "GLN": {
        "pt": (62.0, 180.0),
        "tp": (-175.0, 65.0),
        "tt": (-177.0, 180.0),
        "mp": (-65.0, 85.0),
        "mt": (-67.0, 180.0),
        "mm": (-65.0, -65.0),
    },
    "LYS": {
        "pt": (62.0, 180.0),
        "tp": (-177.0, 68.0),
        "tt": (-177.0, 180.0),
        "mp": (-90.0, 68.0),
        "mt": (-67.0, 180.0),
        "mm": (-62.0, -68.0),
    },
})
N_CHI_CLASSIFIED.update({"SER": 1, "ILE": 2, "GLN": 2, "LYS": 2})

# --------------------------------------------------------------------------
# T8: where each residue type's chi atoms live in atom37, and which types
# therefore SHARE a slot.
#
# This table is the reason T8 is a well-posed experiment. atom37 gives the
# gamma position of different residue types different slots, so the coordinate
# head emits all of them at once from one latent and they are free to disagree.
# But several types share a slot, and for those the shadow readout cannot
# distinguish them -- a limitation that belongs in the table rather than in a
# footnote, so `SHADOW_CHI1_GROUPS` is keyed by the slot and lists every type
# that maps onto it.
# --------------------------------------------------------------------------

# chi1 = N-CA-CB-X. Group name is the gamma slot; members are the types.
SHADOW_CHI1_GROUPS = {
    "CG":  ("LEU", "MET", "PHE", "TYR", "TRP", "HIS", "ASP", "ASN",
            "GLU", "GLN", "LYS", "ARG", "PRO"),
    "CG1": ("VAL", "ILE"),
    "OG":  ("SER",),
    "OG1": ("THR",),
    "SG":  ("CYS",),
}

# chi2 = CA-CB-G-D. Group name is "<gamma>-<delta>".
SHADOW_CHI2_GROUPS = {
    "CG-CD1":  ("LEU", "PHE", "TYR", "TRP"),
    "CG-CD":   ("ARG", "GLN", "GLU", "LYS", "PRO"),
    "CG-SD":   ("MET",),
    "CG-OD1":  ("ASP", "ASN"),
    "CG-ND1":  ("HIS",),
    "CG1-CD1": ("ILE",),
}

# CB-gamma ideal bond lengths for T8 step 4, DERIVED from the vendored
# Engh-Huber table rather than hand-copied. The diagnostic's whole point is
# that the coordinate head was never told the residue type, so what it does
# with each slot has to be compared against a number it never received --- and
# a hand-copied number would be one more thing to trust on this project's say
# so. An earlier version of this block had the values typed in and they drifted
# from the table by up to 0.015 A, which is most of a standard deviation for
# the tighter bonds.
#
# A slot shared by several types (CG by thirteen of them) gets the mean over
# those types and the spread ACROSS types as a second uncertainty, because
# "is this slot at the right radius" has no single right answer when the types
# sharing it disagree by more than their own standard deviations: CG ranges
# from HIS at 1.492 A to LEU at 1.521 A.
@functools.lru_cache(maxsize=1)
def cb_gamma_ideal():
    """slot -> dict(length, sd_within_type, sd_across_types, types)."""
    import statistics
    bonds, _ = ideal_geometry()
    out = {}
    for slot, types in SHADOW_CHI1_GROUPS.items():
        hits = {aa: bonds[aa][("CB", slot)] for aa in types
                if aa in bonds and ("CB", slot) in bonds[aa]}
        if not hits:
            continue
        lens = [v[0] for v in hits.values()]
        out[slot] = dict(
            length=float(statistics.fmean(lens)),
            sd_within_type=float(statistics.fmean([v[1] for v in hits.values()])),
            sd_across_types=float(statistics.pstdev(lens)) if len(lens) > 1 else 0.0,
            types=sorted(hits),
            per_type={aa: (float(v[0]), float(v[1])) for aa, v in hits.items()},
        )
    return out


# T8 step 3's pre-registered decision line, in degrees of circular SD.
SHADOW_AGREEMENT_LINE = 15.0

# --------------------------------------------------------------------------
# T12: degenerate atom pairs.
#
# `SYMMETRIC_SWAPS` are relabellings that leave the molecule unchanged: the
# atoms are chemically equivalent and which one is called "1" is a decision
# made by whoever deposited the structure. A latent that respects physics must
# not move under these.
#
# A ring flip must swap BOTH pairs: swapping CD1<->CD2 alone would break the
# connectivity CD1-CE1-CZ-CE2-CD2 and would not be a relabelling of the same
# molecule. That is why the values are tuples of pairs rather than single
# pairs.
#
# `ASYMMETRIC_SWAPS` are the positive controls. They are the same geometric
# operation on chemically DISTINCT atoms, so they change the molecule and the
# latent should move. Two flavours are kept apart:
#   heteroatom  -- different elements (ASN O/N, GLN O/N, HIS ring)
#   prochiral   -- same element but diastereotopic, so the swap is a real
#                  conformational change of ~120 deg in chi2 (LEU, VAL)
# --------------------------------------------------------------------------
SYMMETRIC_SWAPS = {
    "PHE": (("CD1", "CD2"), ("CE1", "CE2")),
    "TYR": (("CD1", "CD2"), ("CE1", "CE2")),
    "ASP": (("OD1", "OD2"),),
    "GLU": (("OE1", "OE2"),),
    "ARG": (("NH1", "NH2"),),
}
ASYMMETRIC_SWAPS = {
    "ASN": (("OD1", "ND2"),),
    "GLN": (("OE1", "NE2"),),
    "HIS": (("ND1", "CD2"), ("CE1", "NE2")),
}
PROCHIRAL_SWAPS = {
    "LEU": (("CD1", "CD2"),),
    "VAL": (("CG1", "CG2"),),
}
NOOP_SWAP_TYPES = ("GLY", "ALA")

# The chi index (0-based) each symmetric swap makes 180-degree periodic, for
# the degeneracy-aware relabelling in T12 step 5. ARG's swap affects chi4,
# which this project never classifies, so it has no entry and is reported as
# chi-invariant by construction.
SWAP_PERIODIC_CHI = {"PHE": 1, "TYR": 1, "ASP": 1, "GLU": 2}


# --------------------------------------------------------------------------
# T9 step 4: the physico-chemical scales the latent centroid-distance matrix
# is correlated against.
#
# These are predictors in a correlation, never thresholds, so the choice of
# scale matters less than the fact that it is a standard one stated by name.
# Both are per-residue-type scalars and the comparison uses |difference|.
#
# RESIDUE_VOLUME: mean residue volume in cubic Angstrom (Zamyatnin, Prog.
#   Biophys. Mol. Biol. 24:107-123, 1972), the tabulation in common use.
# HYDROPATHY: Kyte & Doolittle, J. Mol. Biol. 157:105-132, 1982.
# --------------------------------------------------------------------------
RESIDUE_VOLUME = {
    "ALA": 88.6, "ARG": 173.4, "ASN": 114.1, "ASP": 111.1, "CYS": 108.5,
    "GLN": 143.8, "GLU": 138.4, "GLY": 60.1, "HIS": 153.2, "ILE": 166.7,
    "LEU": 166.7, "LYS": 168.6, "MET": 162.9, "PHE": 189.9, "PRO": 112.7,
    "SER": 89.0, "THR": 116.1, "TRP": 227.8, "TYR": 193.6, "VAL": 140.0,
}
HYDROPATHY = {
    "ALA": 1.8, "ARG": -4.5, "ASN": -3.5, "ASP": -3.5, "CYS": 2.5,
    "GLN": -3.5, "GLU": -3.5, "GLY": -0.4, "HIS": -3.2, "ILE": 4.5,
    "LEU": 3.8, "LYS": -3.9, "MET": 1.9, "PHE": 2.8, "PRO": -1.6,
    "SER": -0.8, "THR": -0.7, "TRP": -0.9, "TYR": -1.3, "VAL": 4.2,
}
