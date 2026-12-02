"""T4 metrics: rotamer state, backbone displacement, geometry, clashes.

Every public function takes a decoded structure and its native counterpart and
returns a flat dict of scalars, so a row of `results/*.parquet` is a dict
merge and nothing is computed only in memory.

Three design points that decide whether the numbers mean anything:

* **Geometry validity is the trap-catcher.** The decoder emits a conditional
  mean over a factorized unit-variance Gaussian, so it can place a side chain
  that lands inside a rotamer window while being covalently impossible --- a
  CG at 1.3 A from CB, or a CD1-CG-CD2 angle of 95 deg. A rotamer-class rate
  reported without bond and angle z-scores beside it is not a measurement of
  conformation. z-scores are against Engh & Huber, per residue type, from the
  vendored table (see `constants.ideal_geometry`).

* **Clashes need the native baseline to mean anything.** A real 2.0 A crystal
  structure has nonzero MolProbity clashes. "The edit introduced no clashes"
  is only informative against "the native had this many", so every clash count
  here is computed identically on native, reconstruction and edit, and the
  three are reported together.

* **Calpha invariance is asserted, not assumed.** `backbone_displacement`
  fails loudly if Calpha moved, because the whole "backbone held fixed" claim
  rests on it --- and it then measures N, C, O and Cbeta, which are decoded
  and are free to move.
"""
from __future__ import annotations

import functools

import numpy as np

from laprot.constants import ATOM37, ATOM37_INDEX, CHI_ATOMS
from laprot.features import backbone_torsions, dihedral

from . import rotamers as R
from .constants import (CB_DEV_OUTLIER, CB_IDEAL_COEFFS, CLASH_OVERLAP,
                        VDW_RADII, bond_graph, ideal_geometry, peptide_bond)

iN, iCA, iC, iO, iCB = (ATOM37_INDEX[a] for a in ("N", "CA", "C", "O", "CB"))
NCO = [iN, iC, iO]
BACKBONE = [iN, iCA, iC, iO]
# Element of each atom37 slot. Unambiguous: atom37 names start with the
# element symbol, and OXT is oxygen.
ATOM37_ELEMENT = [a[0] for a in ATOM37]
ATOM37_VDW = np.array([VDW_RADII[e] for e in ATOM37_ELEMENT])


# --------------------------------------------------------------------------
# 1. rotamer state
# --------------------------------------------------------------------------
def rotamer_state(coords, mask, resname, i: int, prefix: str = "") -> dict:
    """chi1/chi2, class, staggered bin, and distance to the nearest well.

    Uses T1's labeller unchanged, so a class here and a class in
    `results/ceiling.parquet` cannot disagree.
    """
    lab = R.label(coords[i:i + 1], mask[i:i + 1], resname[i:i + 1])
    return {
        f"{prefix}chi1": float(lab["chi"][0, 0]),
        f"{prefix}chi2": float(lab["chi"][0, 1]),
        f"{prefix}rotamer": lab["rotamer"][0],
        f"{prefix}bin": lab["bin"][0],
        f"{prefix}mode_dist": float(lab["mode_dist"][0]),
    }


def rotamer_outlier_fraction(coords, mask, resname) -> float:
    """Fraction of classifiable residues that fall outside every library well."""
    lab = R.label(coords, mask, resname)
    rot = lab["rotamer"]
    ok = np.array([r != "" for r in rot])
    if not ok.any():
        return np.nan
    return float((rot[ok] == "outlier").mean())


# --------------------------------------------------------------------------
# 2. backbone displacement
# --------------------------------------------------------------------------
def ideal_cb(N, CA, C) -> np.ndarray:
    """Ideal Cbeta from the backbone frame (AlphaFold/trRosetta construction)."""
    b = CA - N
    c = C - CA
    a = np.cross(b, c)
    k1, k2, k3 = CB_IDEAL_COEFFS
    return k1 * a + k2 * b + k3 * c + CA


def backbone_displacement(dec_coords, nat_coords, mask, resseq, i: int,
                          ca_tol: float = 1e-3, torsions=None) -> dict:
    """N/C/O RMSD, Cbeta deviation, and phi/psi shifts at residue i and +/-2.

    `ca_tol` is in Angstrom and generous by three orders of magnitude relative
    to the float32 round-off the smoke test measured (1.8e-6 A); it is a
    tripwire for a wiring mistake, not a precision test.
    """
    ca_shift = float(np.linalg.norm(dec_coords[:, iCA] - nat_coords[:, iCA], axis=-1).max())
    if not np.isfinite(ca_shift) or ca_shift > ca_tol:
        raise AssertionError(
            f"Calpha moved by {ca_shift:.3g} A (> {ca_tol} A): the decoder is "
            "supposed to copy it, so this is a bug in the harness, not a result")

    present = mask[i, NCO]
    sel = [k for k, p in zip(NCO, present) if p]
    bb = (float(np.sqrt(((dec_coords[i, sel] - nat_coords[i, sel]) ** 2).sum(-1).mean()))
          if sel else np.nan)

    # Cbeta: deviation from native, and from the ideal position its own
    # backbone implies. The second is the MolProbity-style quantity and it
    # does not need the native side chain to exist.
    cb_nat = float(np.linalg.norm(dec_coords[i, iCB] - nat_coords[i, iCB])) \
        if mask[i, iCB] else np.nan
    cb_ideal = np.nan
    if mask[i, iN] and mask[i, iC]:
        cb_ideal = float(np.linalg.norm(
            dec_coords[i, iCB] - ideal_cb(dec_coords[i, iN], dec_coords[i, iCA],
                                          dec_coords[i, iC])))

    # phi/psi are a whole-chain computation; T1 and T3 ask for them once per
    # residue over the same structure, so the caller passes them in.
    if torsions is None:
        tor_d = backbone_torsions(dec_coords, mask, resseq)
        tor_n = backbone_torsions(nat_coords, mask, resseq)
    else:
        tor_d, tor_n = torsions
    phi_s = float(abs(R.wrap180(tor_d["phi"][i] - tor_n["phi"][i])))
    psi_s = float(abs(R.wrap180(tor_d["psi"][i] - tor_n["psi"][i])))
    nb = [j for j in range(max(0, i - 2), min(len(mask), i + 3)) if j != i]
    nb_phi = [abs(R.wrap180(tor_d["phi"][j] - tor_n["phi"][j])) for j in nb]
    nb_psi = [abs(R.wrap180(tor_d["psi"][j] - tor_n["psi"][j])) for j in nb]

    return dict(
        bb_rmsd_NCO=bb,
        cb_dev=cb_nat,
        cb_dev_ideal=cb_ideal,
        cb_dev_outlier=bool(cb_ideal > CB_DEV_OUTLIER) if np.isfinite(cb_ideal) else False,
        ca_max_shift=ca_shift,
        phi_shift=phi_s, psi_shift=psi_s,
        phi_shift_nb=float(np.nanmax(nb_phi)) if nb_phi else np.nan,
        psi_shift_nb=float(np.nanmax(nb_psi)) if nb_psi else np.nan,
    )


def sidechain_rmsd(dec_coords, nat_coords, mask, resname, i: int) -> float:
    """Heavy-atom RMSD over the chi-defining side-chain atoms of residue i.

    Restricted to the chi atoms rather than all side-chain slots so that the
    number is comparable across residues and is not diluted by atoms that no
    chi angle constrains.
    """
    names = {a for quad in CHI_ATOMS.get(resname[i], []) for a in quad} - {"N", "CA"}
    idx = [ATOM37_INDEX[a] for a in names if mask[i, ATOM37_INDEX[a]]]
    if not idx:
        return np.nan
    return float(np.sqrt(((dec_coords[i, idx] - nat_coords[i, idx]) ** 2).sum(-1).mean()))


# --------------------------------------------------------------------------
# 3. geometry validity
# --------------------------------------------------------------------------
def geometry_validity(coords, mask, resname, i: int) -> dict:
    """Engh-Huber bond-length and bond-angle z-scores at residue i.

    Reports max and mean |z| over bonds and over angles separately, plus the
    Cbeta improper-dihedral chirality check. Backbone and side chain are also
    split out, because a decoder that gets the backbone right and the side
    chain wrong is a different failure from one that gets both wrong.
    """
    bonds, angles = ideal_geometry()
    aa = resname[i]
    bt, at = bonds.get(aa, {}), angles.get(aa, {})
    sc_atoms = {a for quad in CHI_ATOMS.get(aa, []) for a in quad} - {"N", "CA", "C", "O"}

    bz, bz_sc, az, az_sc = [], [], [], []
    seen = set()
    for (a, b), (mu, sd) in bt.items():
        if (b, a) in seen:
            continue
        seen.add((a, b))
        ja, jb = ATOM37_INDEX.get(a), ATOM37_INDEX.get(b)
        if ja is None or jb is None or not (mask[i, ja] and mask[i, jb]):
            continue
        z = (np.linalg.norm(coords[i, ja] - coords[i, jb]) - mu) / sd
        bz.append(abs(float(z)))
        if a in sc_atoms or b in sc_atoms:
            bz_sc.append(abs(float(z)))

    seen = set()
    for (a, b, c), (mu, sd) in at.items():
        if (c, b, a) in seen:
            continue
        seen.add((a, b, c))
        j = [ATOM37_INDEX.get(x) for x in (a, b, c)]
        if any(x is None for x in j) or not all(mask[i, x] for x in j):
            continue
        v1 = coords[i, j[0]] - coords[i, j[1]]
        v2 = coords[i, j[2]] - coords[i, j[1]]
        cosang = v1.dot(v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        z = (ang - mu) / sd
        az.append(abs(float(z)))
        if a in sc_atoms or c in sc_atoms:
            az_sc.append(abs(float(z)))

    # Cbeta chirality: improper dihedral N-C-CA-CB. L-amino acids are positive.
    chir = np.nan
    if all(mask[i, k] for k in (iN, iC, iCA, iCB)):
        chir = float(dihedral(np.stack([coords[i, iN], coords[i, iC],
                                        coords[i, iCA], coords[i, iCB]])[None])[0])

    f = lambda v, g: (float(g(v)) if v else np.nan)
    return dict(
        bond_z_max=f(bz, np.max), bond_z_mean=f(bz, np.mean),
        angle_z_max=f(az, np.max), angle_z_mean=f(az, np.mean),
        bond_z_max_sc=f(bz_sc, np.max), angle_z_max_sc=f(az_sc, np.max),
        n_bonds=len(bz), n_angles=len(az),
        cb_improper=chir,
        cb_chirality_ok=bool(chir > 0) if np.isfinite(chir) else False,
    )


def peptide_bond_z(coords, mask, resseq) -> np.ndarray:
    """|z| of every C(i)-N(i+1) bond against the trans ideal. NaN at breaks."""
    (trans, _), (sd, _) = peptide_bond()
    L = len(coords)
    out = np.full(L - 1, np.nan)
    for i in range(L - 1):
        if resseq[i + 1] - resseq[i] != 1:
            continue
        if mask[i, iC] and mask[i + 1, iN]:
            d = np.linalg.norm(coords[i, iC] - coords[i + 1, iN])
            out[i] = abs((d - trans) / sd)
    return out


# --------------------------------------------------------------------------
# 4. clashes
# --------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _graph_distance_matrix(aa: str) -> np.ndarray:
    """(37, 37) covalent graph distance between atom37 slots for residue `aa`.

    Unreachable pairs get a large sentinel. Cached per residue type, which
    turns the clash exclusion from a Python loop over every atom in the
    structure into one fancy-index lookup --- the difference between ~90 s and
    ~10 s per chain once T3 and T5 are calling this a few hundred thousand
    times.
    """
    BIG = 99
    g = bond_graph().get(aa, {})
    out = np.full((37, 37), BIG, dtype=np.int16)
    np.fill_diagonal(out, 0)
    for name, j in ATOM37_INDEX.items():
        if name not in g:
            continue
        dist = {name: 0}
        frontier = {name}
        d = 0
        while frontier and d < 6:
            d += 1
            nxt = set()
            for node in frontier:
                for nb in g.get(node, set()):
                    if nb not in dist:
                        dist[nb] = d
                        nxt.add(nb)
            frontier = nxt
        for other, dd in dist.items():
            k = ATOM37_INDEX.get(other)
            if k is not None:
                out[j, k] = dd
    return out


def clashes(coords, mask, resname, i: int,
            overlap_cut: float = CLASH_OVERLAP) -> dict:
    """MolProbity-style heavy-atom overlaps for residue i's side chain.

    overlap = r_vdw(a) + r_vdw(b) - d(a, b); counted as a clash above
    `overlap_cut`. Inside residue i, pairs at covalent graph distance <= 2
    (bonded and 1-3) are excluded, per pair on the real topology, so a
    genuine long-range intra-residue contact -- MET's CE against its own N,
    for instance -- is still counted. Pairs in other residues are all kept:
    the shortest covalent path from a side-chain atom to any atom of another
    residue is 1-4 or longer, which MolProbity counts.
    """
    aa = resname[i]
    names = {a for quad in CHI_ATOMS.get(aa, []) for a in quad} - {"N", "CA"}
    side = [ATOM37_INDEX[a] for a in names if mask[i, ATOM37_INDEX[a]]]
    empty = dict(n_clashes=0, max_vdw_overlap=0.0, n_pairs=0,
                 clash_partner_resi=-1)
    if not side:
        return empty
    side = np.array(sorted(side))

    rj, aj = np.nonzero(mask)
    d = np.linalg.norm(coords[i, side][:, None, :] - coords[rj, aj][None, :, :],
                       axis=-1)
    ov = (ATOM37_VDW[side][:, None] + ATOM37_VDW[aj][None, :]) - d

    gd = _graph_distance_matrix(aa)
    excluded = (rj[None, :] == i) & (gd[side[:, None], aj[None, :]] <= 2)
    keep = ~excluded & np.isfinite(ov)
    if not keep.any():
        return empty
    ov = np.where(keep, ov, -np.inf)

    n = int((ov > overlap_cut).sum())
    k = int(np.argmax(ov))
    return dict(
        n_clashes=n,
        max_vdw_overlap=float(max(ov.max(), 0.0)),
        n_pairs=int(keep.sum()),
        clash_partner_resi=int(rj[k % ov.shape[1]]) if n else -1,
    )


# --------------------------------------------------------------------------
# 5. one call for a whole row
# --------------------------------------------------------------------------
def torsion_pair(dec_coords, nat_coords, mask, resseq):
    """Precompute (decoded, native) phi/psi for a structure, for `all_metrics`."""
    return (backbone_torsions(dec_coords, mask, resseq),
            backbone_torsions(nat_coords, mask, resseq))


def all_metrics(dec_coords, dec_mask, dec_resname,
                nat_coords, nat_mask, nat_resname, resseq, i: int,
                torsions=None) -> dict:
    """Every T4 metric for residue i, as one flat dict.

    `dec_resname` is the sequence the metrics are computed *under* --- the
    decoded sequence normally, or the native one in the forced-sequence
    ablation. Native-side metrics always use `nat_resname`.
    """
    out = {}
    out.update(rotamer_state(dec_coords, dec_mask, dec_resname, i, "decoded_"))
    out.update(rotamer_state(nat_coords, nat_mask, nat_resname, i, "native_"))
    out.update(backbone_displacement(dec_coords, nat_coords, nat_mask, resseq, i,
                                     torsions=torsions))
    out.update(geometry_validity(dec_coords, dec_mask, dec_resname, i))
    out.update(clashes(dec_coords, dec_mask, dec_resname, i))
    nat_cl = clashes(nat_coords, nat_mask, nat_resname, i)
    out["n_clashes_native"] = nat_cl["n_clashes"]
    out["max_vdw_overlap_native"] = nat_cl["max_vdw_overlap"]
    out["sc_rmsd"] = sidechain_rmsd(dec_coords, nat_coords,
                                    nat_mask & dec_mask, nat_resname, i)
    out["rotamer_outlier"] = out["decoded_rotamer"] == "outlier"
    for k in ("chi1", "chi2"):
        out[f"{k}_err"] = float(abs(R.wrap180(out[f"decoded_{k}"] - out[f"native_{k}"])))
    return out
