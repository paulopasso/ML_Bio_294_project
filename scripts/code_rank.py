#!/usr/bin/env python
"""Three questions the rest of the report leaves open about the code itself.

1. RANK. Section 4 finds the decoder's pullback metric has a participation
   ratio of ~3 of 8: three directions do 93% of the geometric work. It is
   tempting to read that as "three useful dimensions". That conflates the rank
   of the decoder's GEOMETRY with the rank of the CODE. Project `z` onto the
   decoder's own eigenbasis (which is canonical, unlike the raw axes) and ask
   what each subspace knows. If identity needs all eight, no dimension is
   spare, whatever the spectrum looks like.

2. CONTEXT. Section 2's decoder reaches 2.15 deg on chi1 while section 3's
   probes stall near 33 deg. We call that an accessibility gap, but the
   decoder also sees every residue's latent and the whole Ca trace, while the
   probes see one residue and a 12-number window. The gap could be CONTEXT
   rather than legibility. Give a probe genuinely non-local context -- the
   latents of the nearest residues in SPACE, sequence-separation > 2 -- and
   find out. No rung in section 3 had this.

3. CHEMISTRY. `z` separates the 20 residue types at 0.999 with a linear
   probe. Is that geometry chemically ordered, or an arbitrary codebook that
   merely separates? Correlate inter-type latent distance against volume and
   hydrophobicity, and look at which types are each other's nearest neighbours.

    python scripts/code_rank.py --n-proteins 700
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from laprot.circular import angle_error, from_sincos, to_sincos
from laprot.constants import AA3, ROTAMER_RESIDUES
from laprot.labels import defined
from laprot.probes import (CA_COLS, LATENT_COLS, NEIGHBOUR_COLS,
                           add_neighbour_latents)

# Side-chain volumes (A^3, Zamyatnin 1972) and Kyte-Doolittle hydropathy.
VOLUME = dict(ALA=88.6, ARG=173.4, ASN=114.1, ASP=111.1, CYS=108.5, GLN=143.8,
              GLU=138.4, GLY=60.1, HIS=153.2, ILE=166.7, LEU=166.7, LYS=168.6,
              MET=162.9, PHE=189.9, PRO=112.7, SER=89.0, THR=116.1, TRP=227.8,
              TYR=193.6, VAL=140.0)
HYDROPATHY = dict(ALA=1.8, ARG=-4.5, ASN=-3.5, ASP=-3.5, CYS=2.5, GLN=-3.5,
                  GLU=-3.5, GLY=-0.4, HIS=-3.2, ILE=4.5, LEU=3.8, LYS=-3.9,
                  MET=1.9, PHE=2.8, PRO=-1.6, SER=-0.8, THR=-0.7, TRP=-0.9,
                  TYR=-1.3, VAL=4.2)
SPATIAL_K = 6
SEQ_EXCLUDE = 2


def _folds(s: pd.DataFrame, n_splits: int = 5):
    return list(GroupKFold(n_splits=n_splits).split(s, np.zeros(len(s)),
                                                    s.pid.to_numpy()))


def _acc(X, y, folds, linear: bool) -> float:
    pred = np.empty(len(y), dtype=object)
    for tr, te in folds:
        m = (LogisticRegression(max_iter=2000) if linear else
             HistGradientBoostingClassifier(max_iter=200, random_state=0))
        pred[te] = m.fit(X[tr], y[tr]).predict(X[te])
    return float((pred == y).mean())


def _mae(X, y, folds) -> float:
    Y, pred = to_sincos(y), np.zeros((len(y), 2))
    for tr, te in folds:
        for j in range(2):
            pred[te, j] = HistGradientBoostingRegressor(
                max_iter=200, random_state=0).fit(X[tr], Y[tr, j]).predict(X[te])
    return float(np.abs(angle_error(from_sincos(pred), y)).mean())


def _sample(df, target, n, seed=0):
    s = df[defined(df[target])]
    if target in ("rotamer", "chi1"):
        s = s[s.aa3.isin(ROTAMER_RESIDUES)]
    if len(s) > n:
        s = s.iloc[np.random.default_rng(seed).choice(len(s), n, replace=False)]
    return s


def rank(df: pd.DataFrame, basis: Path, spectrum: Path, n_rows: int) -> pd.DataFrame:
    """What does each subspace of the decoder's eigenbasis know?"""
    V = np.load(basis)
    sp = pd.read_csv(spectrum)
    d = df.copy()
    # jacobian.py reverses eigh's ascending order, so column k is direction k.
    P = d[LATENT_COLS].to_numpy(float) @ V
    for k in range(8):
        d[f"p{k}"] = P[:, k]
    share = sp.share.to_numpy()
    subs = {"top-3": [0, 1, 2], "mid-2": [3, 4], "bottom-3": [5, 6, 7],
            "all 8": list(range(8))}
    out = []
    for target in ("aa3", "rotamer"):
        s = _sample(d, target, n_rows)
        y, folds = s[target].to_numpy(), _folds(s)
        maj = float(pd.Series(y).value_counts(normalize=True).iloc[0])
        for name, idx in subs.items():
            X = StandardScaler().fit_transform(s[[f"p{k}" for k in idx]].to_numpy())
            out.append(dict(target=target, subspace=name, n_dims=len(idx),
                            motion_share=float(share[idx].sum()), n_rows=len(s),
                            majority=maj,
                            accuracy_linear=_acc(X, y, folds, True),
                            accuracy_gbm=_acc(X, y, folds, False)))
    return pd.DataFrame(out)


def _ca_coords(pdb: Path) -> dict[int, np.ndarray]:
    out = {}
    for ln in pdb.read_text().splitlines():
        if ln.startswith("ATOM") and ln[12:16].strip() == "CA":
            out[int(ln[22:26])] = np.array([float(ln[30:38]), float(ln[38:46]),
                                            float(ln[46:54])])
    return out


def spatial_neighbours(df: pd.DataFrame, structures: Path) -> pd.DataFrame:
    """Attach the latents of the K nearest residues in SPACE, not in sequence.

    Sequence-local hits are excluded (|delta resseq| > SEQ_EXCLUDE), so these
    carry contact information that no sequence-window feature can.
    """
    rows = []
    for pid, grp in df.groupby("pid", sort=False):
        f = structures / f"{pid}.pdb"
        if not f.exists():
            continue
        ca = _ca_coords(f)
        grp = grp[grp.resseq.isin(ca.keys())]
        if len(grp) < SPATIAL_K + 6:
            continue
        xyz = np.stack([ca[r] for r in grp.resseq])
        seq, zs = grp.resseq.to_numpy(), grp[LATENT_COLS].to_numpy(float)
        nn = cKDTree(xyz).query(xyz, k=min(len(grp), 4 * SPATIAL_K + 8))[1]
        feat = np.full((len(grp), SPATIAL_K * 9), np.nan)
        for i in range(len(grp)):
            cand = [j for j in nn[i] if abs(seq[j] - seq[i]) > SEQ_EXCLUDE][:SPATIAL_K]
            if len(cand) < SPATIAL_K:
                continue
            feat[i, :SPATIAL_K * 8] = zs[cand].ravel()
            feat[i, SPATIAL_K * 8:] = np.linalg.norm(xyz[cand] - xyz[i], axis=1)
        sub = grp.copy()
        for c in range(SPATIAL_K * 8):
            sub[f"sz{c}"] = feat[:, c]
        for c in range(SPATIAL_K):
            sub[f"sd{c}"] = feat[:, SPATIAL_K * 8 + c]
        rows.append(sub)
    return pd.concat(rows, ignore_index=True)


def context(df: pd.DataFrame, structures: Path, n_rows: int) -> pd.DataFrame:
    sp_cols = ([f"sz{c}" for c in range(SPATIAL_K * 8)] +
               [f"sd{c}" for c in range(SPATIAL_K)])
    d = spatial_neighbours(df, structures)
    d = d.sort_values(["pid", "resseq"], kind="stable").reset_index(drop=True)
    d = add_neighbour_latents(d)
    blocks = {
        "z + local Ca (the 3a rung)": LATENT_COLS + CA_COLS,
        "+ sequence neighbour z (i+-1,+-2)": LATENT_COLS + CA_COLS + NEIGHBOUR_COLS,
        "+ spatial neighbour z": LATENT_COLS + CA_COLS + sp_cols,
        "+ spatial and sequence": LATENT_COLS + CA_COLS + sp_cols + NEIGHBOUR_COLS,
        "spatial neighbour z alone": sp_cols,
    }
    d = d.dropna(subset=sorted({c for v in blocks.values() for c in v}))
    print(f"  context: {d.pid.nunique()} proteins, {len(d):,} residues with "
          f"{SPATIAL_K} non-local neighbours")
    out = []
    for target in ("rotamer", "chi1"):
        s = _sample(d, target, n_rows)
        folds = _folds(s)
        for name, cols in blocks.items():
            X = s[cols].to_numpy(float)
            r = dict(target=target, features=name, n_dims=X.shape[1], n_rows=len(s))
            if target == "rotamer":
                r["accuracy"] = _acc(X, s[target].to_numpy(), folds, False)
            else:
                r["mae_deg"] = _mae(X, s[target].to_numpy(float), folds)
            out.append(r)
    return pd.DataFrame(out)


def chemistry(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cen = df.groupby("aa3")[LATENT_COLS].mean()
    types = [a for a in AA3 if a in cen.index]
    M = cen.loc[types].to_numpy()
    D = np.linalg.norm(M[:, None, :] - M[None, :, :], axis=-1)
    iu = np.triu_indices(len(types), 1)
    rows = []
    for label, table in (("volume", VOLUME), ("hydropathy", HYDROPATHY)):
        v = np.array([table[t] for t in types])
        rho, p = spearmanr(D[iu], np.abs(v[:, None] - v[None, :])[iu])
        rows.append(dict(property=label, n_pairs=len(iu[0]), spearman=rho, p_value=p))
    Dm = D.copy()
    np.fill_diagonal(Dm, np.inf)
    nb = pd.DataFrame([dict(aa3=t, nearest=types[int(Dm[i].argmin())],
                            distance=float(Dm[i].min())) for i, t in enumerate(types)])
    return pd.DataFrame(rows), nb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--residues", type=Path, default=Path("data/residues.parquet"))
    ap.add_argument("--structures", type=Path, default=Path("data/structures"))
    ap.add_argument("--basis", type=Path, default=Path("results/pullback_eigenbasis.npy"))
    ap.add_argument("--spectrum", type=Path, default=Path("results/pullback_spectrum.csv"))
    ap.add_argument("--n-rows", type=int, default=40000)
    ap.add_argument("--n-proteins", type=int, default=700,
                    help="for the spatial-context arm, which has to read PDBs")
    ap.add_argument("--min-plddt", type=float, default=80.0)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.residues)
    df = df[df.plddt >= args.min_plddt]
    print(f"{df.pid.nunique()} proteins, {len(df):,} residues at pLDDT >= {args.min_plddt:g}")

    print("\n=== 1. rank of the code vs rank of the decoder's geometry ===")
    r = rank(df, args.basis, args.spectrum, args.n_rows)
    r.to_csv(args.out / "code_rank.csv", index=False)
    for target, blk in r.groupby("target", sort=False):
        print(f"  {target} (majority {blk.majority.iloc[0]:.4f})")
        for _, x in blk.iterrows():
            print(f"    {x.subspace:9s} {x.n_dims}d  {x.motion_share:6.1%} of motion  "
                  f"linear {x.accuracy_linear:.4f}  gbm {x.accuracy_gbm:.4f}")

    print("\n=== 2. is the accessibility gap really about context? ===")
    pids = list(dict.fromkeys(df.pid))[: args.n_proteins]
    c = context(df[df.pid.isin(pids)], args.structures, args.n_rows)
    c.to_csv(args.out / "context_control.csv", index=False)
    for target, blk in c.groupby("target", sort=False):
        print(f"  {target}")
        for _, x in blk.iterrows():
            v = (f"acc {x.accuracy:.4f}" if target == "rotamer"
                 else f"MAE {x.mae_deg:.2f} deg")
            print(f"    {x.features:36s} {x.n_dims:4d}d  {v}")

    print("\n=== 3. is the identity code chemically ordered? ===")
    chem, nb = chemistry(df)
    chem.to_csv(args.out / "identity_geometry.csv", index=False)
    nb.to_csv(args.out / "identity_neighbours.csv", index=False)
    for _, x in chem.iterrows():
        print(f"  latent distance vs |{x.property} difference|: "
              f"rho {x.spearman:+.3f}  p {x.p_value:.2g}")
    canon = {frozenset(p) for p in [("ILE", "LEU"), ("PHE", "TYR"), ("GLN", "GLU"),
                                    ("ASN", "ASP"), ("LYS", "ARG"), ("VAL", "ILE"),
                                    ("CYS", "SER"), ("ALA", "GLY"), ("SER", "THR"),
                                    ("SER", "ASN"), ("ASP", "GLU"), ("MET", "LEU")]}
    hit = sum(frozenset((x.aa3, x.nearest)) in canon for _, x in nb.iterrows())
    print(f"  nearest latent neighbour is a canonical substitution partner for "
          f"{hit} of {len(nb)} types")


if __name__ == "__main__":
    main()
