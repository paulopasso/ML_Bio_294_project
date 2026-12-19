"""Chi angles and Dunbrack-style rotamer classes.

Two labels are produced for every residue and both are kept everywhere:

  `bin`    the staggered p/t/m string, one letter per classified chi. Always
           defined when the chi angles are. This is a partition of the torus:
           it has no outlier category and it cannot fail.
  `rotamer` the nearest library mode, accepted only if every chi is within
           ACCEPT_WINDOW of it, else `outlier`. This is the label the project
           reports, because a side chain smeared between two wells must be
           visible rather than rounded into whichever well is closer.

Keeping both is what makes the smearing analysis in T3 possible: an edit that
moves `bin` without moving `rotamer` off `outlier` has pushed the side chain
across a bin boundary without landing it in a well.

Chi angles come from `laprot.features.chi_angles`, which Part A already
cross-validated against mdtraj to <2e-4 degrees; `crosscheck_chi` re-runs that
validation on demand so T1 can assert it rather than cite it.
"""
from __future__ import annotations

import numpy as np

from laprot.constants import CHI_ATOMS
from laprot.features import chi_angles, dihedral

from .constants import (ACCEPT_WINDOW, N_CHI_CLASSIFIED, OUTLIER,
                        ROTAMER_LIBRARY)


def wrap180(deg):
    """Wrap angles into (-180, 180]."""
    return -((-np.asarray(deg, dtype=float) + 180.0) % 360.0 - 180.0)


def circ_dist(a, b):
    """Absolute angular separation in degrees, 0..180."""
    return np.abs(wrap180(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def chi_bin(deg):
    """Dunbrack staggered bin of one chi: p=[0,120), t=[120,240), m=[240,360).

    Expressed on (-180, 180]: p = [0, 120), t = |chi| >= 120, m = [-120, 0).
    NaN maps to '' so an incomplete side chain is never silently binned.
    """
    deg = wrap180(deg)
    out = np.full(np.shape(deg), "", dtype=object)
    ok = ~np.isnan(deg)
    d = np.asarray(deg)[ok]
    out[ok] = np.where(np.abs(d) >= 120.0, "t", np.where(d >= 0.0, "p", "m"))
    return out


def classify(aa3, chi, window: float = ACCEPT_WINDOW):
    """Assign rotamer classes to an array of residues of one or many types.

    aa3:  (L,) three-letter residue names
    chi:  (L, 4) chi angles in degrees, NaN where undefined
    Returns dict with `rotamer` (L,), `bin` (L,), and `mode_dist` (L,) --- the
    largest per-chi deviation from the accepted mode, or from the nearest mode
    when the residue is an outlier. `mode_dist` is what quantifies "how far
    between wells" a side chain sits, and T3 uses it directly.
    """
    aa3 = np.asarray(aa3)
    chi = np.asarray(chi, dtype=float)
    L = len(aa3)
    rot = np.full(L, "", dtype=object)
    bins = np.full(L, "", dtype=object)
    dist = np.full(L, np.nan)

    for aa in np.unique(aa3):
        if aa not in ROTAMER_LIBRARY:
            continue
        k = N_CHI_CLASSIFIED[aa]
        rows = np.flatnonzero(aa3 == aa)
        sub = chi[rows, :k]
        complete = ~np.isnan(sub).any(1)

        # staggered bin label: one letter per classified chi
        letters = np.stack([chi_bin(sub[:, j]) for j in range(k)], axis=1)
        bins[rows] = ["".join(r) if all(r) else "" for r in letters]

        names = list(ROTAMER_LIBRARY[aa])
        modes = np.array([ROTAMER_LIBRARY[aa][n] for n in names])   # (M, k)
        # worst-chi deviation from each mode: a class is accepted only if the
        # whole side chain is in the well, not just chi1.
        dev = circ_dist(sub[:, None, :], modes[None, :, :]).max(-1)  # (L', M)
        nearest = np.argmin(np.where(np.isnan(dev), np.inf, dev), axis=1)
        best = dev[np.arange(len(rows)), nearest]
        dist[rows] = np.where(complete, best, np.nan)
        rot[rows] = [
            (names[n] if (c and b <= window) else (OUTLIER if c else ""))
            for n, b, c in zip(nearest, best, complete)
        ]
    return dict(rotamer=rot, bin=bins, mode_dist=dist)


def label(coords, mask, resname, window: float = ACCEPT_WINDOW):
    """chi angles plus rotamer labels for one structure's atom37 arrays."""
    chi = chi_angles(coords, mask, resname)
    out = classify(resname, chi, window)
    out["chi"] = chi
    return out


def sidechain_complete(mask, resname) -> np.ndarray:
    """True where every atom the residue's chi definitions need is present.

    `chi_angles` already returns NaN for an incomplete side chain, but T1 needs
    the predicate itself to report how many leucines were dropped and why.
    """
    from laprot.constants import ATOM37_INDEX
    resname = np.asarray(resname)
    ok = np.zeros(len(resname), dtype=bool)
    for i, aa in enumerate(resname):
        names = {a for quad in CHI_ATOMS.get(aa, []) for a in quad}
        if not names:
            continue
        ok[i] = all(mask[i, ATOM37_INDEX[a]] for a in names)
    return ok


def crosscheck_chi(coords, mask, resname, n: int = 100, seed: int = 0):
    """Validate `chi_angles` against an independent dihedral implementation.

    The second implementation builds the torsion from the signed angle between
    the two bond-plane normals about the central bond, sharing no code with
    `laprot.features.dihedral`, which instead projects the outer bonds onto
    the plane perpendicular to the central one and takes an arctan2.

    The leading minus sign is the IUPAC convention and is not cosmetic: an
    earlier version of this helper omitted it and so returned -phi. Because
    the comparison below also allows a 180 degree offset (for the pi-periodic
    chi angles that `chi_angles` folds), a sign error does not show up as a
    constant discrepancy but as |2*phi|, which looks like a plausible 80-90
    degree disagreement and is easy to mistake for a real bug in the thing
    being tested. It was caught because mdtraj agreed with the main
    implementation to 6e-4 degrees while this one did not. Over 2,000 random
    quadruples the corrected version agrees to 1.1e-13 degrees.

    Returns (max_abs_disagreement_deg, n_compared).
    """
    from laprot.constants import ATOM37_INDEX

    def dihedral_alt(p0, p1, p2, p3):
        b1, b2, b3 = p1 - p0, p2 - p1, p3 - p2
        n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
        n1 = n1 / np.linalg.norm(n1)
        n2 = n2 / np.linalg.norm(n2)
        m1 = np.cross(n1, b2 / np.linalg.norm(b2))
        return np.degrees(-np.arctan2(np.dot(m1, n2), np.dot(n1, n2)))

    chi = chi_angles(coords, mask, resname)
    rng = np.random.default_rng(seed)
    cand = [(i, k) for i in range(len(resname))
            for k in range(len(CHI_ATOMS.get(resname[i], [])))
            if not np.isnan(chi[i, k])]
    if not cand:
        return 0.0, 0
    pick = [cand[j] for j in rng.permutation(len(cand))[:n]]
    worst = 0.0
    for i, k in pick:
        idx = [ATOM37_INDEX[a] for a in CHI_ATOMS[resname[i]][k]]
        alt = dihedral_alt(*(coords[i, j] for j in idx))
        # compare modulo the periodicity `chi_angles` applied (pi-periodic chi
        # are folded there, so compare on the same circle)
        worst = max(worst, float(min(circ_dist(alt, chi[i, k]),
                                     circ_dist(alt + 180.0, chi[i, k]))))
    return worst, len(pick)
