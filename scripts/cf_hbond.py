"""A real hydrogen-bond definition, with an angular criterion.

The project's existing `audit_structural.analyse` counts, for each SIDE-CHAIN
polar atom, how many neighbouring residues carry any N/O within 3.5 A. It has
no angular term and it cannot see backbone-backbone hydrogen bonds at all,
because the focal atom must be a side-chain atom. Every "H-bond" number in the
project, including the -31% headline, comes from that quantity.

A first attempt here used a heavy-atom antecedent angle with a 90 degree cut
for all donors. It FAILED its own validation on natural crystals: the
backbone-backbone separation spectrum peaked at |i-j| = 2 instead of the
alpha-helical i -> i+4, and dropping the angle term changed the count by only
3%, i.e. the criterion was barely filtering anything. That attempt is recorded
in RESEARCH-LOG-chemical-feasibility.md rather than silently replaced.

What is implemented now distinguishes the two cases by how well the hydrogen's
position is known:

  * Backbone N-H donors. The amide hydrogen's position is determined by the
    heavy atoms, so it is CONSTRUCTED --
        H = N + 1.01 * unit( -( unit(C_prev - N) + unit(CA - N) ) )
    -- and the bond requires
        donor-acceptor distance <= 3.5 A  and  angle(N-H...A) >= 120 deg.

  * Side-chain donors. Hydroxyls and amines are rotatable or planar-ambiguous,
    so the hydrogen cannot be placed reliably. These use the heavy-atom
    surrogate, angle(antecedent-D-A) >= 110 deg, which is the usual practice
    when H positions are unavailable.

Backbone-backbone bonds are additionally cross-checked against the
Kabsch-Sander electrostatic criterion (DSSP), E < -0.5 kcal/mol, which is the
reference standard for backbone hydrogen bonding. Agreement between the two is
reported by the validation script.

Every bond is classified bb/sc on each side, buried/exposed, and by sequence
separation, so the decomposition Phase A1 asks for is available directly.
"""
import numpy as np

from laprot.constants import AA3, ATOM37, ATOM37_INDEX as A37

DIST_CUT = 3.5
ANGLE_CUT_H = 120.0        # backbone N-H donors, with the H constructed
ANGLE_CUT_HEAVY = 110.0    # side-chain donors, heavy-atom surrogate
NH_LEN = 1.01
KS_CUT = -0.5              # Kabsch-Sander (DSSP) energy, kcal/mol
BB_ATOMS = {"N", "CA", "C", "O", "OXT"}

# donor -> its covalent antecedent, per residue type where it is ambiguous
_ANTE = {
    "N": "CA", "OXT": "C", "O": "C",
    "OG": "CB", "OG1": "CB", "OH": "CZ",
    "ND2": "CG", "OD1": "CG", "OD2": "CG",
    "OE1": "CD", "OE2": "CD",
    "NE": "CD", "NH1": "CZ", "NH2": "CZ", "NZ": "CE",
    "NE1": "CD1",
}
_ANTE_BY_RES = {
    ("GLN", "NE2"): "CD", ("GLN", "OE1"): "CD",
    ("GLU", "OE1"): "CD", ("GLU", "OE2"): "CD",
    ("HIS", "ND1"): "CG", ("HIS", "NE2"): "CD2",
    ("ASN", "OD1"): "CG", ("ASN", "ND2"): "CG",
    ("ASP", "OD1"): "CG", ("ASP", "OD2"): "CG",
}

# side-chain donors (carry a polar hydrogen) and acceptors (lone pair)
SC_DONOR = {
    "SER": ["OG"], "THR": ["OG1"], "TYR": ["OH"], "CYS": [],
    "ASN": ["ND2"], "GLN": ["NE2"], "LYS": ["NZ"],
    "ARG": ["NE", "NH1", "NH2"], "HIS": ["ND1", "NE2"], "TRP": ["NE1"],
}
SC_ACCEPT = {
    "SER": ["OG"], "THR": ["OG1"], "TYR": ["OH"],
    "ASN": ["OD1"], "GLN": ["OE1"],
    "ASP": ["OD1", "OD2"], "GLU": ["OE1", "OE2"],
    "HIS": ["ND1", "NE2"],
}


def _ante(res, atom):
    return _ANTE_BY_RES.get((res, atom), _ANTE.get(atom))


def amide_h(X, am, aa):
    """Construct the backbone amide hydrogen for every residue.

    H sits opposite the bisector of the C(i-1)-N-CA(i) angle, 1.01 A from N.
    Residue 0 and proline have none; those entries are NaN and are skipped.
    """
    X = np.asarray(X, float)
    L = len(aa)
    Hp = np.full((L, 3), np.nan)
    iN, iCA, iC = A37["N"], A37["CA"], A37["C"]
    for i in range(1, L):
        res = AA3[int(aa[i])] if int(aa[i]) < len(AA3) else "GLY"
        if res == "PRO":
            continue
        if not (am[i, iN] and am[i, iCA] and am[i - 1, iC]):
            continue
        v1 = X[i - 1, iC] - X[i, iN]
        v2 = X[i, iCA] - X[i, iN]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            continue
        b = v1 / n1 + v2 / n2
        nb = np.linalg.norm(b)
        if nb < 1e-6:
            continue
        Hp[i] = X[i, iN] - NH_LEN * b / nb
    return Hp


def kabsch_sander(X, am, aa, Hp):
    """DSSP backbone H-bond energy, kcal/mol, for every (donor i, acceptor j).

    E = 332 * 0.084 * (1/r_ON + 1/r_CH - 1/r_OH - 1/r_CN)
    """
    iN, iC, iO = A37["N"], A37["C"], A37["O"]
    L = len(aa)
    N, C, O = X[:, iN], X[:, iC], X[:, iO]
    E = np.full((L, L), np.inf)
    okd = np.isfinite(Hp).all(1) & am[:, iN]
    oka = am[:, iC] & am[:, iO]
    for i in np.flatnonzero(okd):
        for j in np.flatnonzero(oka):
            if abs(i - j) < 2:
                continue
            rON = np.linalg.norm(O[j] - N[i])
            rCH = np.linalg.norm(Hp[i] - C[j])
            rOH = np.linalg.norm(O[j] - Hp[i])
            rCN = np.linalg.norm(C[j] - N[i])
            if min(rON, rCH, rOH, rCN) < 1e-6 or rON > 6.0:
                continue
            E[i, j] = 27.888 * (1 / rON + 1 / rCH - 1 / rOH - 1 / rCN)
    return E


def donors_acceptors(aa, am):
    """-> lists of (residue index, atom37 index, antecedent index, 'bb'|'sc')."""
    don, acc = [], []
    for i, a in enumerate(aa):
        res = AA3[int(a)] if int(a) < len(AA3) else "GLY"
        if res != "PRO" and am[i, A37["N"]] and am[i, A37["CA"]]:
            don.append((i, A37["N"], A37["CA"], "bb"))
        if am[i, A37["O"]] and am[i, A37["C"]]:
            acc.append((i, A37["O"], A37["C"], "bb"))
        for nm in SC_DONOR.get(res, []):
            k, p = A37.get(nm), _ante(res, nm)
            if k is not None and p in A37 and am[i, k] and am[i, A37[p]]:
                don.append((i, k, A37[p], "sc"))
        for nm in SC_ACCEPT.get(res, []):
            k, p = A37.get(nm), _ante(res, nm)
            if k is not None and p in A37 and am[i, k] and am[i, A37[p]]:
                acc.append((i, k, A37[p], "sc"))
    return don, acc


def hbonds(X, am, aa, rsa=None, buried_rsa=0.25, min_sep=2):
    """Every hydrogen bond in the structure, with its classification.

    min_sep: |i-j| must be at least this. 2 admits the i->i+4 helical bond and
    the i->i+3 of a 3-10 helix while excluding covalent neighbours.
    Returns a list of dicts, one per bond.
    """
    X = np.asarray(X, float)
    aa = np.asarray(aa).astype(int)
    am = np.asarray(am)
    don, acc = donors_acceptors(aa, am)
    if not don or not acc:
        return []
    Hp = amide_h(X, am, aa)
    di = np.array([d[0] for d in don])
    dx = np.array([X[d[0], d[1]] for d in don])
    da = np.array([X[d[0], d[2]] for d in don])
    ai = np.array([a[0] for a in acc])
    ax = np.array([X[a[0], a[1]] for a in acc])

    D = np.linalg.norm(dx[:, None] - ax[None], axis=-1)
    sep = np.abs(di[:, None] - ai[None])
    cand = (D <= DIST_CUT) & (sep >= min_sep) & (D > 1e-6)

    out = []
    for p, q in zip(*np.nonzero(cand)):
        i, j = don[p][0], acc[q][0]
        if don[p][3] == "bb":
            # the amide hydrogen is determined by the heavy atoms: use it
            if not np.isfinite(Hp[i]).all():
                continue
            v1, v2 = dx[p] - Hp[i], ax[q] - Hp[i]
            cut = ANGLE_CUT_H
        else:
            # rotatable or planar-ambiguous donor: heavy-atom surrogate
            v1, v2 = da[p] - dx[p], ax[q] - dx[p]
            cut = ANGLE_CUT_HEAVY
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            continue
        ang = np.degrees(np.arccos(np.clip(v1 @ v2 / (n1 * n2), -1, 1)))
        if ang < cut:
            continue
        kind = f"{don[p][3]}-{acc[q][3]}"
        if kind == "sc-bb" or kind == "bb-sc":
            kind = "bb-sc"
        bur = None
        if rsa is not None:
            bur = bool(rsa[i] < buried_rsa and rsa[j] < buried_rsa)
        out.append(dict(don_res=int(i), acc_res=int(j),
                        don_atom=ATOM37[don[p][1]], acc_atom=ATOM37[acc[q][1]],
                        kind=kind, dist=float(D[p, q]), angle=float(ang),
                        sep=int(abs(i - j)), buried=bur))
    return out


def summarise(bonds, L, targeted=None):
    """Counts per residue, by class. `targeted` = set of intervened residues."""
    s = {f"hb_{k}": 0.0 for k in ("total", "bb-bb", "bb-sc", "sc-sc",
                                  "buried", "exposed", "targeted",
                                  "untargeted")}
    dists, angs = [], []
    for b in bonds:
        s["hb_total"] += 1
        s[f"hb_{b['kind']}"] = s.get(f"hb_{b['kind']}", 0.0) + 1
        if b["buried"] is not None:
            s["hb_buried" if b["buried"] else "hb_exposed"] += 1
        if targeted is not None:
            hit = b["don_res"] in targeted or b["acc_res"] in targeted
            s["hb_targeted" if hit else "hb_untargeted"] += 1
        dists.append(b["dist"])
        angs.append(b["angle"])
    out = {k: v / L for k, v in s.items()}
    out["hb_mean_dist"] = float(np.mean(dists)) if dists else np.nan
    out["hb_mean_angle"] = float(np.mean(angs)) if angs else np.nan
    return out


def bond_set(bonds):
    """Hashable identity of each bond, for lost/formed set arithmetic."""
    return {(b["don_res"], b["don_atom"], b["acc_res"], b["acc_atom"])
            for b in bonds}
