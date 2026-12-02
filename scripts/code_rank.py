#!/usr/bin/env python
"""Three questions the rest of the report leaves open about the code itself.

1. RANK. Section 4 finds the decoder's pullback metric has a participation
   ratio of ~3 of 8: three directions do 93% of the geometric work. It is
   tempting to read that as "three useful dimensions". That conflates the rank
   of the decoder's GEOMETRY with the rank of the CODE. Project `z` onto the
   decoder's own eigenbasis (which is canonical, unlike the raw axes) and ask
   what each subspace knows. If identity needs all eight, no dimension is
   spare, whatever the spectrum looks like.

   A subspace accuracy means nothing on its own, so two references are fitted
   alongside every eigen-subspace, both on the identical rows and folds:
     - RANDOM 3-d subspaces (Haar-distributed, three of them). This is the null
       for "a 3-d subspace reaches X" -- the honest question is whether the
       decoder's own basis beats an arbitrary one.
     - LDA fitted INSIDE each fold, which is the best k-d linear subspace of
       the full code that out-of-fold data can justify. This is the upper bound
       the eigen-subspaces should be read against, and it is what decides
       whether "no 3-d subspace carries identity" is a statement about the
       code or about the particular basis chosen.
   The scaler is also fitted inside each fold; fitting it on the whole sample
   leaks the test rows' means and variances.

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
from scipy.stats import spearmanr, special_ortho_group
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from laprot.circular import (angle_error, best_constant_mae, circ_mean,
                             from_sincos, to_sincos)
from laprot.constants import AA3, ROTAMER_RESIDUES
from laprot.labels import defined
from laprot.probes import (CA_COLS, LATENT_COLS, NEIGHBOUR_COLS,
                           add_neighbour_latents)

# WHOLE-RESIDUE volumes (A^3, Zamyatnin 1972) -- not side-chain volumes: GLY's
# 60.1 is its backbone. The two orderings are nearly identical (the backbone is
# a constant ~57 A^3), so the correlation below is unaffected, but the label
# was wrong. Hydropathy is Kyte-Doolittle.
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
N_RANDOM_SUBSPACES = 3
N_PERMUTATIONS = 10000

# Pairs that substitution matrices and the genetic code treat as interchangeable.
# Used both to score the nearest-neighbour structure and to build its null.
CANONICAL_PAIRS = {frozenset(p) for p in
                   [("ILE", "LEU"), ("PHE", "TYR"), ("GLN", "GLU"),
                    ("ASN", "ASP"), ("LYS", "ARG"), ("VAL", "ILE"),
                    ("CYS", "SER"), ("ALA", "GLY"), ("SER", "THR"),
                    ("SER", "ASN"), ("ASP", "GLU"), ("MET", "LEU")]}


def _folds(s: pd.DataFrame, n_splits: int = 5):
    return list(GroupKFold(n_splits=n_splits).split(s, np.zeros(len(s)),
                                                    s.pid.to_numpy()))


def _head(linear: bool):
    return (LogisticRegression(max_iter=2000) if linear else
            HistGradientBoostingClassifier(max_iter=200, random_state=0))


def _acc(X, y, folds, linear: bool) -> float:
    """Out-of-fold accuracy, with the scaler fitted inside each fold."""
    pred = np.empty(len(y), dtype=object)
    for tr, te in folds:
        sc = StandardScaler().fit(X[tr])
        pred[te] = _head(linear).fit(sc.transform(X[tr]), y[tr]).predict(
            sc.transform(X[te]))
    return float((pred == y).mean())


def _acc_lda(X, y, folds, k: int, linear: bool) -> tuple[float, int]:
    """Accuracy in the best k-d linear subspace, FITTED INSIDE EACH FOLD.

    LDA can return at most n_classes-1 components, so the realised width is
    returned alongside the accuracy rather than assumed to be k.
    """
    n_comp = min(k, len(np.unique(y)) - 1, X.shape[1])
    pred = np.empty(len(y), dtype=object)
    for tr, te in folds:
        sc = StandardScaler().fit(X[tr])
        A, B = sc.transform(X[tr]), sc.transform(X[te])
        lda = LinearDiscriminantAnalysis(n_components=n_comp).fit(A, y[tr])
        pred[te] = _head(linear).fit(lda.transform(A), y[tr]).predict(
            lda.transform(B))
    return float((pred == y).mean()), n_comp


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
    """What does each subspace of the decoder's eigenbasis know?

    Three kinds of row, all on the identical sample and folds:
      eigen   -- the decoder's own eigen-subspaces (the claim)
      random  -- Haar-random 3-d subspaces (the null for a 3-d claim)
      lda     -- the best k-d subspace, fitted per fold (the upper bound)
    """
    V = np.load(basis)
    share = pd.read_csv(spectrum).share.to_numpy()
    # jacobian.py reverses eigh's ascending order, so column k is direction k.
    subs = {"top-3": [0, 1, 2], "mid-2": [3, 4], "bottom-3": [5, 6, 7],
            "all 8": list(range(8))}
    rand = [special_ortho_group.rvs(8, random_state=1000 + r)[:, :3]
            for r in range(N_RANDOM_SUBSPACES)]
    out = []
    for target in ("aa3", "rotamer"):
        s = _sample(df, target, n_rows)
        Z = s[LATENT_COLS].to_numpy(float)
        y, folds = s[target].to_numpy(), _folds(s)
        maj = float(pd.Series(y).value_counts(normalize=True).iloc[0])
        base = dict(target=target, n_rows=len(s), majority=maj)

        for name, idx in subs.items():
            X = Z @ V[:, idx]
            out.append(dict(**base, kind="eigen", subspace=name, n_dims=len(idx),
                            motion_share=float(share[idx].sum()),
                            accuracy_linear=_acc(X, y, folds, True),
                            accuracy_gbm=_acc(X, y, folds, False)))

        for r, B in enumerate(rand):
            X = Z @ B
            out.append(dict(**base, kind="random", subspace=f"random-3 #{r}",
                            n_dims=3, motion_share=float("nan"),
                            accuracy_linear=_acc(X, y, folds, True),
                            accuracy_gbm=_acc(X, y, folds, False)))

        lin, k_lin = _acc_lda(Z, y, folds, 3, True)
        gbm, k_gbm = _acc_lda(Z, y, folds, 3, False)
        assert k_lin == k_gbm
        out.append(dict(**base, kind="lda", subspace=f"best {k_lin}-d (in-fold LDA)",
                        n_dims=k_lin, motion_share=float("nan"),
                        accuracy_linear=lin, accuracy_gbm=gbm))
    return pd.DataFrame(out)


def identity_subspace(df: pd.DataFrame) -> pd.DataFrame:
    """How many dimensions does residue identity actually need? Basis-free.

    Section 4a's subspace table answers "what does THIS subspace know", which
    depends on the basis. The basis-free version of the question is the rank of
    the between-type structure itself:

      Sb share -- eigenvalue shares of the between-type centroid scatter, i.e.
                  how the 20 centroids are spread, in no chosen basis.
      Sw^-1 Sb -- the LDA eigenvalues, which weight each direction by its
                  separability rather than by its spread. These are the
                  quantities a "k dimensions carry identity" claim is about.
    """
    g = df.groupby("aa3")[LATENT_COLS]
    cen, n = g.mean().to_numpy(), g.size().to_numpy()
    mu = np.average(cen, axis=0, weights=n)
    C = cen - mu
    Sb = (C * n[:, None]).T @ C / n.sum()
    Z = df[LATENT_COLS].to_numpy(float)
    W = Z - df.groupby("aa3")[LATENT_COLS].transform("mean").to_numpy()
    Sw = W.T @ W / len(W)
    wb = np.sort(np.linalg.eigvalsh(Sb))[::-1]
    wl = np.sort(np.real(np.linalg.eigvals(np.linalg.solve(Sw, Sb))))[::-1]
    return pd.DataFrame(dict(
        k=np.arange(1, 9), n_types=len(cen), n_rows=len(df),
        sb_eigenvalue=wb, sb_share=wb / wb.sum(),
        sb_cumulative=np.cumsum(wb) / wb.sum(),
        lda_eigenvalue=wl, lda_share=wl / wl.sum(),
        lda_cumulative=np.cumsum(wl) / wl.sum()))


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

    One limitation to keep in view: `df` arrives already filtered to
    pLDDT >= --min-plddt, so a residue's spatial neighbours are its nearest
    CONFIDENT neighbours, not its nearest neighbours. Low-confidence residues
    are invisible to the neighbour search rather than present-but-noisy. That
    makes this arm a slight best case for the context hypothesis, which is the
    safe direction for a result that finds context adds nothing.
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
        # The trivial baselines, computed on THIS subsample. Quoting a baseline
        # from a different row set (section 3c's 375-protein subset, say) is a
        # mismatched comparison, and for MAE the circular mean is not even the
        # right trivial predictor -- see laprot.circular.best_constant_mae.
        if target == "rotamer":
            out.append(dict(target=target, features="majority class", n_dims=0,
                            n_rows=len(s),
                            accuracy=float(s[target].value_counts(
                                normalize=True).iloc[0])))
        else:
            ang = s[target].to_numpy(float)
            cm = float(circ_mean(ang))
            best, best_mae = best_constant_mae(ang)
            out.append(dict(target=target, features="global circular mean",
                            n_dims=0, n_rows=len(s),
                            mae_deg=float(np.abs(angle_error(cm, ang)).mean()),
                            constant_deg=cm))
            out.append(dict(target=target, features="BEST constant (MAE-optimal)",
                            n_dims=0, n_rows=len(s), mae_deg=best_mae,
                            constant_deg=best))
    return pd.DataFrame(out)


def _nn_hits(D: np.ndarray, types: list[str]) -> int:
    """How many types have a canonical substitution partner as nearest neighbour."""
    Dm = D.copy()
    np.fill_diagonal(Dm, np.inf)
    return sum(frozenset((t, types[int(Dm[i].argmin())])) in CANONICAL_PAIRS
               for i, t in enumerate(types))


def chemistry(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Is the identity codebook chemically ordered, and by more than chance?

    The 190 inter-type distances are NOT independent -- they are 190 numbers
    built from 20 points, so a parametric Spearman p-value is anticonservative
    by a lot. Both tests below therefore permute the type LABELS and rebuild
    the statistic, which is the Mantel construction: it respects the fact that
    one point moves 19 distances at once.
    """
    cen = df.groupby("aa3")[LATENT_COLS].mean()
    types = [a for a in AA3 if a in cen.index]
    M = cen.loc[types].to_numpy()
    D = np.linalg.norm(M[:, None, :] - M[None, :, :], axis=-1)
    iu = np.triu_indices(len(types), 1)
    rng = np.random.default_rng(0)
    perms = [rng.permutation(len(types)) for _ in range(N_PERMUTATIONS)]

    rows = []
    for label, table in (("volume", VOLUME), ("hydropathy", HYDROPATHY)):
        v = np.array([table[t] for t in types])
        A = np.abs(v[:, None] - v[None, :])
        rho = spearmanr(D[iu], A[iu]).statistic
        naive = spearmanr(D[iu], A[iu]).pvalue
        null = np.array([spearmanr(D[iu], A[np.ix_(q, q)][iu]).statistic
                         for q in perms])
        rows.append(dict(property=label, n_pairs=len(iu[0]), spearman=rho,
                         p_naive=naive,
                         p_mantel=float((np.abs(null) >= abs(rho)).mean()),
                         n_permutations=N_PERMUTATIONS,
                         null_abs_mean=float(np.abs(null).mean()),
                         null_abs_p95=float(np.quantile(np.abs(null), 0.95))))

    hits = _nn_hits(D, types)
    null_hits = np.array([_nn_hits(D[np.ix_(q, q)], types) for q in perms])
    nn_null = pd.DataFrame([dict(
        n_types=len(types), canonical_pairs=len(CANONICAL_PAIRS), hits=hits,
        null_mean=float(null_hits.mean()), null_sd=float(null_hits.std()),
        null_max=int(null_hits.max()), n_permutations=N_PERMUTATIONS,
        p_mantel=float((null_hits >= hits).mean()))])

    Dm = D.copy()
    np.fill_diagonal(Dm, np.inf)
    nb = pd.DataFrame([dict(aa3=t, nearest=types[int(Dm[i].argmin())],
                            distance=float(Dm[i].min()),
                            canonical=frozenset((t, types[int(Dm[i].argmin())]))
                            in CANONICAL_PAIRS)
                       for i, t in enumerate(types)])
    return pd.DataFrame(rows), nb, nn_null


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
            share = ("     --" if np.isnan(x.motion_share)
                     else f"{x.motion_share:6.1%}")
            print(f"    [{x.kind:6s}] {x.subspace:26s} {x.n_dims}d  {share} of motion"
                  f"  linear {x.accuracy_linear:.4f}  gbm {x.accuracy_gbm:.4f}")

    print("\n=== 1b. how many dimensions does identity need? (basis-free) ===")
    isp = identity_subspace(df)
    isp.to_csv(args.out / "identity_subspace.csv", index=False)
    print("  between-type centroid scatter, eigenvalue shares:")
    print("    " + "  ".join(f"{v:.4f}" for v in isp.sb_share))
    print("  Sw^-1 Sb (LDA) eigenvalues:")
    print("    " + "  ".join(f"{v:.3f}" for v in isp.lda_eigenvalue))
    for k in (3, 5):
        row = isp[isp.k == k].iloc[0]
        print(f"    first {k}: {row.sb_cumulative:.1%} of centroid spread, "
              f"{row.lda_cumulative:.1%} of separability")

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
    chem, nb, nn = chemistry(df)
    chem.to_csv(args.out / "identity_geometry.csv", index=False)
    nb.to_csv(args.out / "identity_neighbours.csv", index=False)
    nn.to_csv(args.out / "identity_neighbour_null.csv", index=False)
    for _, x in chem.iterrows():
        print(f"  latent distance vs |{x.property} difference|: "
              f"rho {x.spearman:+.3f}  p {x.p_mantel:.4f} (Mantel, "
              f"{int(x.n_permutations):,} perms; naive p {x.p_naive:.2g}, "
              f"which is anticonservative)")
    x = nn.iloc[0]
    print(f"  nearest latent neighbour is a canonical substitution partner for "
          f"{int(x.hits)} of {int(x.n_types)} types")
    print(f"    null (type labels permuted): {x.null_mean:.2f} +- {x.null_sd:.2f}, "
          f"max {int(x.null_max)},  p = {x.p_mantel:.4f}")


if __name__ == "__main__":
    main()
