#!/usr/bin/env python
"""hpatch: the published, area-based hydrophobic-patch statistic.

Jacak, Leaver-Fay & Kuhlman, "Computational protein design with explicit
consideration of surface hydrophobic patches", Proteins 2012;80(3):825-838,
PMID 22223219. Rosetta v3.3 as `hpatch`.

WHY IT SETTLES OUR RETRACTION. Our metric counted RESIDUES from a hand-picked
alphabet, and that is exactly what broke: alanine scores a full residue while
carrying 0.232 Phe-equivalents of hydrophobicity, and MPNN loads high-noise
backbones with 14.3% alanine against 7.5% in crystals. hpatch cannot have that
failure mode by construction:

  * it works on PER-ATOM SASA, not residues;
  * "hydrophobic" is an ELEMENT property (carbon, sulfur), not a residue
    alphabet, so there is no 9-set/6-set choice to flip a ranking;
  * patches are scored by AREA. Alanine inflates a residue count but
    contributes almost no hydrophobic area -- its only sidechain atom is CB.

It is also atom-level, which is Lijnzaad's answer to the residue-level
over-merging problem we have been working around all along.

Its stated motivation is our own governing distinction, published thirteen
years earlier: "The surfaces of most native proteins do not expose large
amounts of hydrophobic surface area ... even though, generally, about 30% of
the surface-exposed residues are hydrophobic", while designed proteins "do tend
to expose large amounts". That is "composition is solved, placement is not".
We cite it; we do not claim it.

IMPLEMENTATION, AND WHERE THE PAPER LEAVES ROOM. Implemented as the paper
states: per-atom SASA, exposed nonpolar atoms joined into connected components
when their solvent-accessible surfaces are adjacent, each patch scored by its
summed area. Three choices the text does not pin down numerically are made
explicit here and swept rather than guessed silently:

  A1 ADJACENCY. "Surfaces adjacent" is implemented as overlap of the
     probe-expanded spheres: d_ij <= r_i + r_j + 2*r_probe, with mdtraj's own
     radii and probe (1.4 A) so the geometry matches the SASA calculation that
     produced the areas. Swept via `tol`.
  A2 EXPOSURE FLOOR. An atom counts as exposed when its SASA exceeds
     `min_atom_sasa`. The paper implies > 0; a small floor is swept because at
     exactly 0 a single grid point can bridge two patches.
  A3 NONPOLAR SET. Carbon and sulfur. Whether backbone carbons belong is not
     stated; both variants are computed (`hpatch_*` all atoms,
     `hpatch_sc_*` sidechain-only) and reported side by side.

THE RATIO MATTERS AS MUCH AS THE MAXIMUM. By the principle established in
section 3.19 -- a quantity whose maximum is attained by noise cannot be read as
distance-from-natural -- the raw patch AREA is an "amount" quantity and may well
be maximised by a permuted sequence. So the nonpolar FRACTION of exposed area
is computed beside it: that is a discrimination quantity with a known
no-information point, and it is the one expected to survive the null test.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

PROBE = 1.4                      # A, mdtraj's default probe radius
NONPOLAR = ("C", "S")
BACKBONE = {"N", "CA", "C", "O", "OXT"}


def _components(xyz, rad, tol):
    """Union-find over atoms whose probe-expanded spheres overlap."""
    n = len(xyz)
    if n == 0:
        return np.zeros(0, dtype=int)
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    cut = rad[:, None] + rad[None] + 2 * PROBE + tol
    adj = (d <= cut)
    np.fill_diagonal(adj, False)
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in zip(*np.nonzero(np.triu(adj))):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    return np.array([find(i) for i in range(n)])


# The parameter grid. Rather than TUNE A1 and A2 to reproduce a remembered
# literature value -- which would be choosing a setting after seeing the answer,
# the exact move that discredited our own strict set -- every conclusion is
# evaluated at all four points. If the comb-vs-B4 contrast and the null test
# agree across the grid, the ambiguity does not matter and no choice is needed.
# Spanning the regimes found by calibrating on natives alone: at (0, 0) the
# literal expanded-sphere criterion percolates the whole surface into one
# component (natives included, which contradicts the paper's own claim that
# natives are not one big patch, so the literal reading cannot be theirs);
# tightening fragments them.
GRID = ((0.0, 0.0), (-1.0, 5.0), (-1.5, 5.0), (-2.0, 0.0))


def hpatch_atoms(X, M, aa):
    """Per-atom SASA and geometry: the expensive part, computed ONCE."""
    import mdtraj as md
    from mdtraj.geometry.sasa import _ATOMIC_RADII
    from laprot import knob

    with tempfile.TemporaryDirectory() as td:
        q = Path(td) / "s.pdb"
        knob.write_pdb(q, X, M, aa)
        t = md.load(str(q))
        pr = t.atom_slice(t.topology.select("protein"))
        area = md.shrake_rupley(pr, mode="atom")[0] * 100.0      # nm^2 -> A^2
        atoms = list(pr.topology.atoms)
        xyz = pr.xyz[0] * 10.0                                   # nm -> A
    elem = np.array([a.element.symbol for a in atoms], dtype=object)
    names = np.array([a.name for a in atoms], dtype=object)
    rad = np.array([_ATOMIC_RADII.get(e, 0.17) * 10.0 for e in elem])
    return dict(area=area, xyz=xyz, rad=rad,
                nonpolar=np.isin(elem, NONPOLAR),
                sidechain=~np.isin(names, list(BACKBONE)), n=len(aa))


def hpatch_from_atoms(A, tol=0.0, min_atom_sasa=0.0):
    """Patch statistics from pre-computed atom data, for one grid point."""
    area, xyz, rad = A["area"], A["xyz"], A["rad"]
    exposed = area > min_atom_sasa
    out = {}
    total_exposed = float(area[exposed].sum())
    out["sasa_total"] = total_exposed
    for pref, extra in (("hpatch", np.ones(len(area), bool)),
                        ("hpatch_sc", A["sidechain"])):
        sel = A["nonpolar"] & exposed & extra
        idx = np.flatnonzero(sel)
        tot = float(area[idx].sum())
        if len(idx):
            lab = _components(xyz[idx], rad[idx], tol)
            areas = np.array([area[idx[lab == u]].sum()
                              for u in np.unique(lab)], dtype=float)
            areas = np.sort(areas)[::-1]
        else:
            areas = np.zeros(0)
        out[f"{pref}_max"] = float(areas[0]) if len(areas) else 0.0
        out[f"{pref}_total"] = tot
        out[f"{pref}_n"] = int(len(areas))
        out[f"{pref}_n_ge50"] = int((areas >= 50.0).sum())
        out[f"{pref}_top3"] = float(areas[:3].sum()) if len(areas) else 0.0
        out[f"{pref}_frac"] = (tot / total_exposed
                               if total_exposed > 0 else np.nan)
        out[f"{pref}_max_per_res"] = out[f"{pref}_max"] / max(A["n"], 1)
    return out


def hpatch_grid(X, M, aa, grid=GRID):
    """Every grid point for one structure, flattened with suffixed keys.

    `*_frac` is reported once without a suffix as well, because it depends on
    neither ambiguity: it is the nonpolar SHARE of exposed area, which needs no
    adjacency rule at all. That is the discrimination quantity, and by section
    3.19's principle it is the one that can legitimately be read as distance
    from natural.
    """
    A = hpatch_atoms(X, M, aa)
    out = {}
    for tol, floor in grid:
        sfx = f"_t{tol:g}_f{floor:g}".replace(".", "p").replace("-", "m")
        for k, v in hpatch_from_atoms(A, tol, floor).items():
            out[k + sfx] = v
    base = hpatch_from_atoms(A, 0.0, 0.0)
    for k in ("hpatch_frac", "hpatch_sc_frac", "hpatch_total",
              "hpatch_sc_total", "sasa_total"):
        out[k] = base[k]
    return out


def hpatch(X, M, aa, tol=0.0, min_atom_sasa=0.0):
    """Single-grid-point convenience wrapper (used by the self-check)."""
    import mdtraj as md
    from mdtraj.geometry.sasa import _ATOMIC_RADII
    from laprot import knob

    with tempfile.TemporaryDirectory() as td:
        q = Path(td) / "s.pdb"
        knob.write_pdb(q, X, M, aa)
        t = md.load(str(q))
        pr = t.atom_slice(t.topology.select("protein"))
        area = md.shrake_rupley(pr, mode="atom")[0] * 100.0      # nm^2 -> A^2
        atoms = list(pr.topology.atoms)
        xyz = pr.xyz[0] * 10.0                                   # nm -> A

    elem = np.array([a.element.symbol for a in atoms], dtype=object)
    names = np.array([a.name for a in atoms], dtype=object)
    rad = np.array([_ATOMIC_RADII.get(e, 0.17) * 10.0 for e in elem])
    nonpolar = np.isin(elem, NONPOLAR)
    sidechain = ~np.isin(names, list(BACKBONE))
    exposed = area > min_atom_sasa

    out = {}
    total_exposed = float(area[exposed].sum())
    out["sasa_total"] = total_exposed
    for pref, extra in (("hpatch", np.ones(len(atoms), bool)),
                        ("hpatch_sc", sidechain)):
        sel = nonpolar & exposed & extra
        idx = np.flatnonzero(sel)
        tot = float(area[idx].sum())
        if len(idx):
            lab = _components(xyz[idx], rad[idx], tol)
            areas = np.array([area[idx[lab == u]].sum()
                              for u in np.unique(lab)], dtype=float)
            areas.sort()
            areas = areas[::-1]
        else:
            areas = np.zeros(0)
        out[f"{pref}_max"] = float(areas[0]) if len(areas) else 0.0
        out[f"{pref}_total"] = tot
        out[f"{pref}_n"] = int(len(areas))
        out[f"{pref}_n_ge50"] = int((areas >= 50.0).sum())
        out[f"{pref}_top3"] = float(areas[:3].sum()) if len(areas) else 0.0
        # the DISCRIMINATION quantity: what share of exposed area is nonpolar.
        # No-information point is the nonpolar share of the whole surface, so
        # a sequence with no core sits high and a real protein lower.
        out[f"{pref}_frac"] = (tot / total_exposed
                               if total_exposed > 0 else np.nan)
        # size-normalised, so it is comparable across lengths
        out[f"{pref}_max_per_res"] = float(out[f"{pref}_max"]) / max(len(aa), 1)
    return out


if __name__ == "__main__":
    # self-check on one crystal: the published expectation is that natives do
    # NOT carry large hydrophobic patches, so hpatch_max should be modest and
    # the nonpolar fraction of exposed area should sit well below 1.
    import a5_b4 as B4
    for tag, X, M, aa in B4.A5.reference_structures("data/crystal", None, 3):
        r = hpatch(X, M, aa)
        print(f"{tag}: L={len(aa)} hpatch_max={r['hpatch_max']:.1f} A^2  "
              f"total={r['hpatch_total']:.1f}  frac={r['hpatch_frac']:.3f}  "
              f"n={r['hpatch_n']}  sc_max={r['hpatch_sc_max']:.1f}")
