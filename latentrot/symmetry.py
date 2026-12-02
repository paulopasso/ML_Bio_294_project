"""T12: is any of the eight-dimensional budget spent on atom-ordering bookkeeping?

Several side chains end in atoms that are physically indistinguishable but
arbitrarily ordered by whoever deposited the structure. PHE and TYR can have
their ring flipped (CD1/CD2 together with CE1/CE2), ASP its two carboxylate
oxygens swapped (OD1/OD2), GLU likewise (OE1/OE2), ARG its two terminal
nitrogens (NH1/NH2). Each of those relabellings describes the *same molecule*.
A latent that respects physics must not move under them, and anything it does
spend on them is capacity taken from eight dimensions that have real work to do.

The test needs no probe and no training. Encode the native structure; encode it
again with the degenerate pair swapped; measure how far the latent moved at
that residue. Three controls make the number readable:

  positive, heteroatom  the same geometric operation on chemically DISTINCT
                        atoms --- ASN's OD1/ND2, GLN's OE1/NE2, HIS's ring.
                        These change the molecule, so the latent SHOULD move,
                        and they establish that the measurement has any
                        sensitivity at all.
  positive, prochiral   LEU's CD1/CD2 and VAL's CG1/CG2. Same element, but
                        diastereotopic: swapping them is a real conformational
                        change of roughly 120 degrees in chi2. Kept separate
                        from the heteroatom controls because it is a different
                        kind of change and would otherwise inflate a single
                        "positive control" average.
  no-op                 re-encode with nothing swapped. Bitwise zero by
                        construction on a deterministic encoder, so it checks
                        the harness rather than the model --- and is reported
                        as such rather than as evidence of anything.
  off-target            swap a DIFFERENT residue's degenerate pair and measure
                        at residue i. This is the one that makes a nonzero
                        reading interpretable: the encoder has a receptive
                        field, so some of any displacement is non-locality
                        rather than ordering sensitivity.

A ring flip must swap BOTH pairs. Swapping CD1<->CD2 alone would break the
connectivity CD1-CE1-CZ-CE2-CD2 and would not be a relabelling of the same
molecule at all --- it would be a different, non-physical structure, and the
latent moving under it would prove nothing. `SYMMETRIC_SWAPS` stores tuples of
pairs for that reason.
"""
from __future__ import annotations

import numpy as np

from laprot.constants import ATOM37_INDEX, CHI_ATOMS

from .constants import (ASYMMETRIC_SWAPS, NOOP_SWAP_TYPES, PROCHIRAL_SWAPS,
                        SWAP_PERIODIC_CHI, SYMMETRIC_SWAPS)

ALL_SWAPS = {}
for _d, _kind in ((SYMMETRIC_SWAPS, "symmetric"),
                  (ASYMMETRIC_SWAPS, "asymmetric_heteroatom"),
                  (PROCHIRAL_SWAPS, "asymmetric_prochiral")):
    for _aa, _pairs in _d.items():
        ALL_SWAPS.setdefault(_aa, []).append((_kind, _pairs))


def swap_kinds(aa: str) -> list[tuple[str, tuple]]:
    """[(kind, pairs)] for a residue type; empty for GLY/ALA and the rest."""
    return list(ALL_SWAPS.get(aa, []))


def apply_swap(coords, mask, i: int, pairs) -> tuple[np.ndarray, np.ndarray]:
    """Swap the contents of the named atom37 slots at residue i only.

    Returns copies. Both the coordinates and the presence mask are swapped,
    because a swap where one of the two atoms is missing from the model is not
    a relabelling of the same molecule and must not be silently turned into
    one --- `swappable` is the predicate that rules those out.
    """
    c = np.array(coords, copy=True)
    m = np.array(mask, copy=True)
    for a, b in pairs:
        ja, jb = ATOM37_INDEX[a], ATOM37_INDEX[b]
        c[i, [ja, jb]] = c[i, [jb, ja]]
        m[i, [ja, jb]] = m[i, [jb, ja]]
    return c, m


def swappable(mask, i: int, pairs) -> bool:
    """True only when every atom in every pair is present in the model."""
    return all(mask[i, ATOM37_INDEX[a]] and mask[i, ATOM37_INDEX[b]]
               for a, b in pairs)


def displacement(z_ref: np.ndarray, z_swapped: np.ndarray) -> dict:
    """Relative and absolute latent displacement at one residue.

    The relative figure divides by ||z_ref||, which is the quantity Part A
    reported for the global-rotation test (a rotation moved z by ~87% of its
    norm), so the two are directly comparable. The absolute figure is kept
    because a residue with a small ||z|| would otherwise show a large relative
    displacement for a tiny absolute one.
    """
    a = np.asarray(z_ref, dtype=float)
    b = np.asarray(z_swapped, dtype=float)
    n = float(np.linalg.norm(a))
    delta = float(np.linalg.norm(b - a))
    cos = float(a @ b / (n * np.linalg.norm(b))) if n > 0 and np.linalg.norm(b) > 0 else np.nan
    return dict(swap_displacement=(delta / n if n > 0 else np.nan),
                swap_displacement_abs=delta, z_norm=n, cosine=cos)


# --------------------------------------------------------------------------
# degeneracy-aware chi, for step 5's correction to Part A
# --------------------------------------------------------------------------
def canonicalise_chi(aa: str, chi: np.ndarray) -> np.ndarray:
    """Fold the degenerate chi of a symmetric type into a single branch.

    For PHE, TYR and ASP that is chi2 and for GLU chi3: the two terminal atoms
    are equivalent, so chi and chi+180 describe the same physical side chain,
    and the representative chosen here is the one in [-90, 90).

    `laprot.features.chi_angles` already does this folding for exactly these
    angles, which is why Part A's chi2 for PHE/TYR/ASP was never ambiguous.
    The function is kept here anyway because step 5 has to demonstrate that
    rather than assert it, and because applying it to a type that does NOT
    need it must be a no-op --- which is what makes it usable as a check.
    """
    chi = np.array(chi, dtype=float, copy=True)
    k = SWAP_PERIODIC_CHI.get(aa)
    if k is None or chi.shape[-1] <= k:
        return chi
    chi[..., k] = (chi[..., k] + 90.0) % 180.0 - 90.0
    return chi


def ordering_label(coords, mask, i: int, aa: str) -> str:
    """Which of the two degenerate orderings the deposited model happens to use.

    Defined as the sign of the raw, UNFOLDED dihedral through the first atom of
    the first degenerate pair. This is the arbitrary bit: it carries no
    physical content, so a probe that can read it off the latent has found
    capacity being spent on deposition bookkeeping.

    Returns '' when the atoms needed are absent, so the caller drops the
    residue instead of guessing.
    """
    pairs = SYMMETRIC_SWAPS.get(aa)
    if not pairs or not swappable(mask, i, pairs):
        return ""
    quads = CHI_ATOMS.get(aa, [])
    k = SWAP_PERIODIC_CHI.get(aa)
    if k is None or k >= len(quads):
        return ""
    names = quads[k]
    if not all(mask[i, ATOM37_INDEX[a]] for a in names):
        return ""
    from laprot.features import dihedral
    v = float(dihedral(np.stack([coords[i, ATOM37_INDEX[a]] for a in names])[None])[0])
    return "pos" if v >= 0 else "neg"


def degenerate_equivalent(aa: str, rot_a: str, rot_b: str,
                          chi_a, chi_b, window: float = 40.0) -> bool:
    """Are two rotamer labels the same state up to a degenerate relabelling?

    Used by step 5 to ask whether any of Part A's reported rotamer changes were
    in fact a degenerate relabel. For the types Part A actually steered --- LEU,
    VAL, MET --- the answer is fixed in advance and is no: none of them appears
    in `SYMMETRIC_SWAPS`, so no relabelling of theirs leaves the molecule
    unchanged, and `SWAP_PERIODIC_CHI` has no entry for them. The function
    returns False for those types by that route rather than by special-casing
    them, so the conclusion is derived from the tables rather than asserted.
    """
    if aa not in SWAP_PERIODIC_CHI:
        return False
    ca = canonicalise_chi(aa, np.atleast_2d(chi_a))
    cb = canonicalise_chi(aa, np.atleast_2d(chi_b))
    k = SWAP_PERIODIC_CHI[aa]
    if ca.shape[-1] <= k:
        return False
    d = abs((ca[0, k] - cb[0, k] + 90.0) % 180.0 - 90.0)
    return bool(rot_a != rot_b and d <= window)


def variance_along(Z: np.ndarray, direction: np.ndarray) -> dict:
    """Share of a cloud's variance that lies along one direction.

    Step 4's cost estimate: if the swap-sensitive direction carries a
    measurable share of a type's within-class variance, that share is the part
    of the budget spent on a label with no physical content. Expressed as a
    fraction of total within-class variance, which is what makes it comparable
    to T9's `fiber_dim`.
    """
    Z = np.asarray(Z, dtype=float)
    Z = Z[np.isfinite(Z).all(1)]
    d = np.asarray(direction, dtype=float)
    nd = np.linalg.norm(d)
    if len(Z) < 3 or nd <= 0:
        return dict(n=int(len(Z)), error="too few")
    d = d / nd
    c = Z - Z.mean(0)
    along = float(np.var(c @ d))
    total = float(np.trace(np.cov(Z, rowvar=False, bias=True)))
    return dict(n=int(len(Z)), variance_along=along, total_variance=total,
                fraction=float(along / total) if total > 0 else np.nan,
                isotropic_expectation=float(1.0 / Z.shape[1]))


__all__ = ["ALL_SWAPS", "swap_kinds", "apply_swap", "swappable",
           "displacement", "canonicalise_chi", "ordering_label",
           "degenerate_equivalent", "variance_along", "NOOP_SWAP_TYPES"]
