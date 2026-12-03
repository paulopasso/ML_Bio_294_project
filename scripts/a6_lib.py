#!/usr/bin/env python
"""AGENT 6 / independent metric implementations for the adversarial audit.

Deliberately shares NO metric code with the rest of the project:

  SASA            Bio.PDB.SASA.ShrakeRupley   (project: mdtraj.shrake_rupley)
  RSA denominator Tien et al. 2013 theoretical table, typed in here by hand
  parsing         my own PDB ATOM-record reader (project: laprot.features)
  clustering      scipy.sparse.csgraph        (project: hand-rolled BFS)
  bootstrap       my own, protein-level

The only things imported from the project are *data* tables that cannot be
reinvented: the atom37 name ordering and which atoms each residue type owns.
Both are diffed against independent sources in scripts/a6_controls.py.
"""
from __future__ import annotations

import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

# --- data tables (not metric logic) --------------------------------------
from laprot.constants import ATOM37, ATOM37_INDEX  # noqa: E402

ONE = dict(zip("ARNDCQEGHILKMFPSTWYV",
               "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO "
               "SER THR TRP TYR VAL".split()))
THREE = {v: k for k, v in ONE.items()}
AA3_ORDER = ("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO "
             "SER THR TRP TYR VAL").split()
# openfold / AlphaFold aatype ordering is alphabetical by THREE-letter code,
# i.e. one-letter "ARNDCQEGHILKMFPSTWYV". My first guess here was the
# one-letter alphabetical order and control C0b caught it; see AGENT-6-audit.md.
AATYPE_ORDER = [ONE[c] for c in "ARNDCQEGHILKMFPSTWYV"]

# Tien, Meyer, Sindhikara, Sauer & Yang (2013) PLoS ONE 8:e80635,
# THEORETICAL Gly-X-Gly maximum accessible surface area, A^2. Typed from the
# published table; RSA > 1 is therefore legitimate.
MAXASA_TIEN = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 225.0, "GLU": 223.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}

# canonical hydrophobic set used by the project's patch metric
HYD9 = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "CYS"}
# stricter set, no PRO/CYS/ALA
HYD6 = {"VAL", "LEU", "ILE", "MET", "PHE", "TRP"}
# Kyte-Doolittle > 1.8
HYD_KD = {"ILE", "VAL", "LEU", "PHE", "CYS", "MET", "ALA"}

iN, iCA, iC, iO, iCB = (ATOM37_INDEX[a] for a in ("N", "CA", "C", "O", "CB"))
BB5 = [iN, iCA, iC, iO, iCB]


# ---------------------------------------------------------------- parsing
def read_pdb(path, chain=None):
    """My own ATOM-record parser -> dict of per-residue heavy-atom arrays.

    Keeps the FIRST altloc seen per (resid, atom name), drops hydrogens and
    waters, stops at the first ENDMDL. Returns residues in file order for the
    chosen chain (default: the first chain carrying >= 32 standard residues
    with a CA).
    """
    recs = {}          # (chain, resseq, icode) -> dict
    order = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM"):
            continue
        name = line[12:16].strip()
        if not name or name[0] == "H" or (len(name) > 1 and name[0].isdigit()
                                          and name[1] == "H"):
            continue
        resn = line[17:20].strip()
        if resn not in MAXASA_TIEN:
            continue
        ch = line[21]
        key = (ch, line[22:26].strip(), line[26])
        if key not in recs:
            recs[key] = dict(chain=ch, resname=resn, atoms={})
            order.append(key)
        a = recs[key]["atoms"]
        if name in a:
            continue                      # first altloc wins
        a[name] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
    if chain is None:
        counts = {}
        for k in order:
            r = recs[k]
            if "CA" in r["atoms"]:
                counts[r["chain"]] = counts.get(r["chain"], 0) + 1
        chain = next((c for c in dict.fromkeys(recs[k]["chain"] for k in order)
                      if counts.get(c, 0) >= 32), None)
        if chain is None:
            return None
    keep = [k for k in order if recs[k]["chain"] == chain
            and "CA" in recs[k]["atoms"]]
    if not keep:
        return None
    return dict(
        names=np.array([recs[k]["resname"] for k in keep], dtype=object),
        atoms=[recs[k]["atoms"] for k in keep],
        chain=chain)


def from_atom37(coords, aatype, aa_order=AATYPE_ORDER, atom_mask=None):
    """atom37 array + aatype -> the same per-residue dict shape.

    atom_mask defaults to the ideal mask for the predicted identity (which is
    what the project uses); pass one explicitly to test alternatives.
    """
    from laprot.encoder import _add_paths
    _add_paths()
    from openfold.np import residue_constants as rc
    aa = np.clip(np.asarray(aatype).astype(int), 0, 19)
    m = (rc.restype_atom37_mask[aa].astype(bool) if atom_mask is None
         else np.asarray(atom_mask).astype(bool))
    names, atoms = [], []
    for i in range(len(aa)):
        names.append(aa_order[aa[i]])
        d = {}
        for j in range(37):
            if not m[i, j]:
                continue
            x = coords[i, j]
            if not np.isfinite(x).all():
                continue
            d[ATOM37[j]] = (float(x[0]), float(x[1]), float(x[2]))
        atoms.append(d)
    return dict(names=np.array(names, dtype=object), atoms=atoms, chain="A")


# ------------------------------------------------------------------- SASA
_RADII = None


def sasa_biopython(st, subset=None, n_points=480):
    """Per-residue SASA via Bio.PDB.SASA.ShrakeRupley, independent of mdtraj.

    subset: optional iterable of atom names to restrict to (e.g. BB-only).
    """
    from Bio.PDB.Structure import Structure
    from Bio.PDB.Model import Model
    from Bio.PDB.Chain import Chain
    from Bio.PDB.Residue import Residue
    from Bio.PDB.Atom import Atom
    from Bio.PDB.SASA import ShrakeRupley

    s = Structure("a6"); mo = Model(0); ch = Chain("A")
    s.add(mo); mo.add(ch)
    res_objs = []
    for i, (nm, at) in enumerate(zip(st["names"], st["atoms"])):
        r = Residue((" ", i + 1, " "), nm, "")
        for an, xyz in at.items():
            if subset is not None and an not in subset:
                continue
            el = an[0]
            r.add(Atom(an, np.array(xyz, float), 0.0, 1.0, " ",
                       f"{an:<4s}", i * 100 + len(r), element=el))
        ch.add(r)
        res_objs.append(r)
    ShrakeRupley(probe_radius=1.40, n_points=n_points).compute(s, level="R")
    return np.array([getattr(r, "sasa", 0.0) for r in res_objs], float)


def rsa_of(st, subset=None):
    sasa = sasa_biopython(st, subset=subset)
    denom = np.array([MAXASA_TIEN[n] for n in st["names"]], float)
    return sasa, sasa / denom


# -------------------------------------------------------------- geometry
def cb_points(st):
    """CB coordinate per residue, CA where there is no CB (GLY)."""
    out = np.full((len(st["names"]), 3), np.nan)
    for i, at in enumerate(st["atoms"]):
        p = at.get("CB", at.get("CA"))
        if p is not None:
            out[i] = p
    return out


def nbr_count(st, cut=10.0):
    """Identity-free burial: CB neighbours within `cut` A."""
    cb = cb_points(st)
    ok = np.isfinite(cb).all(1)
    d = np.linalg.norm(cb[ok][:, None] - cb[ok][None], axis=-1)
    c = np.full(len(cb), np.nan)
    c[ok] = (d < cut).sum(1) - 1
    return c


def patch_sizes(cb, sel, link=8.0):
    """Single-linkage cluster sizes, via scipy connected components."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    idx = np.flatnonzero(sel)
    if idx.size == 0:
        return []
    P = cb[idx]
    A = (np.linalg.norm(P[:, None] - P[None], axis=-1) <= link)
    n, lab = connected_components(csr_matrix(A), directed=False)
    return sorted((int((lab == k).sum()) for k in range(n)), reverse=True)


# ------------------------------------------------------------- statistics
def boot_mean(v, n=4000, seed=12345):
    """Protein-level percentile bootstrap of a mean."""
    rg = np.random.default_rng(seed)
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return float("nan"), float("nan"), float("nan")
    b = v[rg.integers(0, v.size, (n, v.size))].mean(1)
    return float(v.mean()), *np.percentile(b, [2.5, 97.5])


def boot_fn(items, fn, n=4000, seed=12345):
    """Protein-level bootstrap of an arbitrary statistic over a list."""
    rg = np.random.default_rng(seed)
    items = list(items)
    pt = fn(items)
    b = np.array([fn([items[i] for i in rg.integers(0, len(items), len(items))])
                  for _ in range(n)], float)
    b = b[np.isfinite(b)]
    return float(pt), *np.percentile(b, [2.5, 97.5])
