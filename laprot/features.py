"""Per-residue biophysical features computed directly from structure.

The canonical container is the Atom37 tensor, because that is exactly what
La-Proteina's encoder consumes -- so one representation serves both the
biology (torsions, DSSP, SASA) and the model (latent extraction).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .constants import (AA3, ATOM37, ATOM37_INDEX, CHI_ATOMS, CHI_PI_PERIODIC,
                        DSSP8_TO_3, MAX_ASA, THREE_TO_ONE)

# Side chain = everything that is not main chain. CB sits at atom37 index 3,
# BEFORE the backbone O at index 4, so "columns 5 onwards" is not the side
# chain: it drops every CB and counts the C-terminal OXT.
SIDECHAIN_SLOTS = [i for i, a in enumerate(ATOM37)
                   if a not in ("N", "CA", "C", "O", "OXT")]


def dihedral(p: np.ndarray) -> np.ndarray:
    """Signed IUPAC dihedral in degrees for point quadruples of shape (..., 4, 3)."""
    b0 = p[..., 0, :] - p[..., 1, :]
    b1 = p[..., 2, :] - p[..., 1, :]
    b2 = p[..., 3, :] - p[..., 2, :]
    b1 = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - (b0 * b1).sum(-1, keepdims=True) * b1
    w = b2 - (b2 * b1).sum(-1, keepdims=True) * b1
    x = (v * w).sum(-1)
    y = (np.cross(b1, v) * w).sum(-1)
    return np.degrees(np.arctan2(y, x))


def load_atom37(pdb_path) -> dict:
    """Parse a single-chain PDB into Atom37 arrays. Returns coords in ANGSTROM."""
    from Bio.PDB import PDBParser

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = next(PDBParser(QUIET=True).get_structure("s", str(pdb_path)).get_models())
    chain = next(model.get_chains())
    residues = [r for r in chain if r.get_resname() in AA3 and "CA" in r]

    L = len(residues)
    coords = np.full((L, 37, 3), np.nan, dtype=np.float64)
    mask = np.zeros((L, 37), dtype=bool)
    for i, res in enumerate(residues):
        for atom in res:
            j = ATOM37_INDEX.get(atom.get_name())
            if j is not None and not mask[i, j]:
                coords[i, j] = atom.get_coord()
                mask[i, j] = True
    return dict(
        coords=coords,
        mask=mask,
        resname=np.array([r.get_resname() for r in residues]),
        resseq=np.array([r.get_id()[1] for r in residues]),
        # AFDB stores per-residue pLDDT in the B-factor column. For an
        # EXPERIMENTAL structure this same column is the crystallographic
        # temperature factor, where the scale is reversed (low B is good) and
        # unbounded, so a `plddt >= x` filter is meaningless there. Callers
        # that filter on it must apply it to AFDB inputs only.
        plddt=np.array([r["CA"].get_bfactor() for r in residues]),
    )


def backbone_torsions(coords, mask, resseq=None) -> dict:
    """phi/psi/omega in degrees; NaN where the quadruple is incomplete.

    Torsions spanning a chain break are NaN, not garbage: a jump in residue
    numbering means the two residues are not peptide-bonded.
    """
    N, CA, C = (coords[:, ATOM37_INDEX[a]] for a in ("N", "CA", "C"))
    ok = mask[:, [ATOM37_INDEX[a] for a in ("N", "CA", "C")]].all(1)
    L = len(coords)
    out = {}

    def _calc(quads, valid):
        a = np.full(L, np.nan)
        if valid.any():
            a[valid] = dihedral(quads[valid])
        return a

    i = np.arange(L)
    bonded = np.ones(L, dtype=bool)  # bonded[i]: residue i-1 and i are adjacent
    if resseq is not None and L > 1:
        bonded[1:] = np.diff(resseq) == 1
    has_prev = (i > 0) & ok & np.roll(ok, 1) & bonded
    has_next = (i < L - 1) & ok & np.roll(ok, -1) & np.roll(bonded, -1)
    # phi: C(i-1) N(i) CA(i) C(i)
    out["phi"] = _calc(np.stack([np.roll(C, 1, 0), N, CA, C], 1), has_prev)
    # psi: N(i) CA(i) C(i) N(i+1)
    out["psi"] = _calc(np.stack([N, CA, C, np.roll(N, -1, 0)], 1), has_next)
    # omega: CA(i-1) C(i-1) N(i) CA(i)
    out["omega"] = _calc(
        np.stack([np.roll(CA, 1, 0), np.roll(C, 1, 0), N, CA], 1), has_prev)
    return out


def chi_angles(coords, mask, resname) -> np.ndarray:
    """(L, 4) chi angles in degrees, NaN where undefined or atoms missing.

    Pi-periodic chi angles (ASP chi2, GLU chi3, PHE chi2, TYR chi2) are folded
    into [-90, 90): their two branch atoms are chemically equivalent, so the
    raw value carries an arbitrary 180-degree ambiguity.

    `resname` is coerced to an array on purpose. The comparison below is
    vectorised, so a PYTHON LIST makes `resname == aa` the scalar False,
    `np.flatnonzero` returns nothing, and every chi comes back NaN -- a silent
    all-missing result that looks like a structure with no side chains rather
    than like a bug. That cost an afternoon once; now it cannot happen.
    """
    resname = np.asarray(resname, dtype=object)
    L = len(coords)
    assert len(resname) == L, f"{len(resname)} resnames for {L} residues"
    chi = np.full((L, 4), np.nan)
    for aa in set(resname) & set(CHI_ATOMS):
        rows = np.flatnonzero(resname == aa)
        for k, names in enumerate(CHI_ATOMS[aa]):
            idx = [ATOM37_INDEX[n] for n in names]
            present = mask[np.ix_(rows, idx)].all(1)
            sel = rows[present]
            if sel.size:
                chi[sel, k] = dihedral(coords[np.ix_(sel, idx)])
        for k in CHI_PI_PERIODIC.get(aa, []):
            chi[rows, k] = (chi[rows, k] + 90.0) % 180.0 - 90.0
    return chi


def rotamer_state(chi1: np.ndarray) -> np.ndarray:
    """Dunbrack p/t/m bin of chi1: p ~ +60, t ~ 180, m ~ -60. '' if undefined."""
    state = np.full(len(chi1), "", dtype=object)
    ok = ~np.isnan(chi1)
    c = chi1[ok]
    state[ok] = np.where(c >= 120, "t", np.where(c >= 0, "p", np.where(c >= -120, "m", "t")))
    return state


def dssp_and_sasa(pdb_path, n_res: int) -> dict:
    """DSSP 8-state codes and Shrake-Rupley per-residue SASA (A^2) via mdtraj."""
    import mdtraj as md

    traj = md.load(str(pdb_path))
    protein = traj.atom_slice(traj.topology.select("protein"))
    ss8 = md.compute_dssp(protein, simplified=False)[0]
    sasa = md.shrake_rupley(protein, mode="residue")[0] * 100.0  # nm^2 -> A^2
    if len(ss8) != n_res:
        raise ValueError(f"{pdb_path}: mdtraj saw {len(ss8)} residues, Biopython {n_res}")
    return dict(ss8=ss8, sasa=sasa)


def residue_table(pdb_path, pid: str | None = None) -> pd.DataFrame:
    """One row per residue with identity, torsions, rotamer state, DSSP, SASA, pLDDT."""
    st = load_atom37(pdb_path)
    coords, mask, resname = st["coords"], st["mask"], st["resname"]
    chi = chi_angles(coords, mask, resname)
    geo = dssp_and_sasa(pdb_path, len(resname))

    df = pd.DataFrame(dict(
        pid=pid or str(pdb_path).split("/")[-1].split(".")[0],
        idx=np.arange(len(resname)),
        resseq=st["resseq"],
        aa=[THREE_TO_ONE[r] for r in resname],
        aa3=resname,
        plddt=st["plddt"],
        **backbone_torsions(coords, mask, st["resseq"]),
        ss8=np.where(geo["ss8"] == " ", "C", geo["ss8"]),
        sasa=geo["sasa"],
        n_sidechain_atoms=mask[:, SIDECHAIN_SLOTS].sum(1),
    ))
    for k in range(4):
        df[f"chi{k + 1}"] = chi[:, k]
    df["rotamer"] = rotamer_state(chi[:, 0])
    df["ss3"] = df.ss8.map(DSSP8_TO_3)
    df["rsa"] = df.sasa / df.aa3.map(MAX_ASA)
    df["buried"] = df.rsa < 0.25
    return df


def ca_trace_features(ca: np.ndarray, resseq=None) -> tuple[np.ndarray, list[str]]:
    """Local CA-trace descriptor, the fair baseline for "what the decoder knows".

    The decoder is handed the whole Ca trace alongside z, so any property that
    the Ca trace already determines is not evidence that z encodes it. These
    are the quantities classical Ca-only secondary-structure assignment uses
    (cf. P-SEA: Labesse et al. 1997) -- the i,i+2 / i,i+3 / i,i+4 distances
    plus the Ca pseudo-bond-angle and pseudo-dihedral -- with a local-density
    term as a burial proxy.
    """
    L = len(ca)
    cols: dict[str, np.ndarray] = {}

    def shifted(k):
        """CA(i+k), NaN where out of range or across a numbering gap."""
        out = np.full((L, 3), np.nan)
        lo, hi = max(0, -k), min(L, L - k)
        out[lo:hi] = ca[lo + k:hi + k]
        if resseq is not None:
            step = np.full(L, np.nan)
            step[lo:hi] = resseq[lo + k:hi + k] - resseq[lo:hi]
            out[step != k] = np.nan
        return out

    for k in (-4, -3, -2, 2, 3, 4):
        cols[f"ca_d{k:+d}"] = np.linalg.norm(shifted(k) - ca, axis=-1)

    # pseudo-bond angle CA(i-1)-CA(i)-CA(i+1)
    a, b = shifted(-1) - ca, shifted(1) - ca
    cosang = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    cols["ca_angle"] = np.degrees(np.arccos(np.clip(cosang, -1, 1)))

    # pseudo-dihedrals over four consecutive CAs
    for off, name in (((-1, 0, 1, 2), "ca_tau_a"), ((-2, -1, 0, 1), "ca_tau_b")):
        quad = np.stack([shifted(k) if k else ca for k in off], axis=1)
        d = np.full(L, np.nan)
        ok = ~np.isnan(quad).any((1, 2))
        if ok.any():
            d[ok] = dihedral(quad[ok])
        cols[name] = d

    # local CA density: burial proxy available from the trace alone
    dist = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    for r in (8.0, 10.0, 12.0):
        cols[f"ca_nbr{int(r)}"] = (dist < r).sum(1) - 1.0

    names = list(cols)
    return np.stack([cols[n] for n in names], axis=1), names
