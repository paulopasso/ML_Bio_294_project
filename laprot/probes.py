"""Linear probes on the latent space, with honest baselines.

Protocol follows the convention established for probing protein models
(grouped-by-protein CV so residues from one chain never straddle the split,
class-balanced linear models, out-of-fold scoring, permutation nulls).

Two rules make the numbers mean something:
  * every feature set for a given target is scored on the SAME rows, so a
    difference is never an artefact of different missing-value patterns;
  * angles are regressed as sin/cos pairs and scored with wrapped error, so
    the circle is respected.

Note that `aa` one-hot with a linear model *is* the trivial baseline: for
classification it reduces to the per-residue-type propensity, and for angle
regression ridge on one-hot recovers the per-residue-type circular mean.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from .circular import angle_error, from_sincos, to_sincos
from .constants import AA3
from .labels import defined

LATENT_COLS = [f"z{k}" for k in range(8)]
CA_COLS = ["ca_d-4", "ca_d-3", "ca_d-2", "ca_d+2", "ca_d+3", "ca_d+4",
           "ca_angle", "ca_tau_a", "ca_tau_b", "ca_nbr8", "ca_nbr10", "ca_nbr12"]
NEIGHBOUR_OFFSETS = (-2, -1, 1, 2)
NEIGHBOUR_COLS = [f"z{k}_n{o:+d}" for o in NEIGHBOUR_OFFSETS for k in range(8)]


def add_neighbour_latents(df: pd.DataFrame) -> pd.DataFrame:
    """Attach sequence-neighbour latents, masked across chain breaks.

    The decoder reads every residue's latent at once, so a single-residue probe
    is a harder task than decoding. Adding neighbours separates "the code is
    nonlinear" from "the code is contextual".
    """
    df = df.copy()
    # shift() walks the frame's row order, so that order has to BE the chain
    # order; otherwise "the latent two residues back" is some other residue.
    # resseq is checked rather than assumed, since a silent mismatch here would
    # look like a weak result rather than a bug.
    for pid, g_ in df.groupby("pid", sort=False):
        if not (np.diff(g_.resseq.to_numpy()) > 0).all():
            raise ValueError(f"{pid}: rows are not in increasing resseq order")
    g = df.groupby("pid", sort=False)
    for off in NEIGHBOUR_OFFSETS:
        shifted = g[LATENT_COLS].shift(-off)
        adjacent = (g.resseq.shift(-off) - df.resseq) == off
        for k, c in enumerate(LATENT_COLS):
            df[f"z{k}_n{off:+d}"] = shifted[c].where(adjacent)
    return df


def _block(df: pd.DataFrame, name: str) -> tuple[np.ndarray, list[str]]:
    if name == "z":
        return df[LATENT_COLS].to_numpy(float), list(LATENT_COLS)
    if name == "ca":
        return df[CA_COLS].to_numpy(float), list(CA_COLS)
    if name == "aa":
        oh = np.zeros((len(df), len(AA3)))
        oh[np.arange(len(df)), df.aa3.map({a: i for i, a in enumerate(AA3)}).to_numpy()] = 1
        return oh, [f"aa_{a}" for a in AA3]
    if name == "zz":
        # z plus all pairwise products. Because the latent is frame-entangled
        # (it holds geometry in the global frame), invariant targets are not
        # linear in z but ARE partly reachable from its quadratic invariants --
        # dot products of frame-dependent components. This set tests that.
        # Note this argument needs only frame-DEPENDENCE, not equivariance,
        # which scripts/irreps.py rules out.
        z, _ = _block(df, "z")
        iu = np.triu_indices(z.shape[1])
        prod = (z[:, :, None] * z[:, None, :])[:, iu[0], iu[1]]
        return np.concatenate([z, prod], axis=1), (
            [f"z{k}" for k in range(z.shape[1])] +
            [f"z{i}*z{j}" for i, j in zip(*iu)])
    if name == "znb":
        return df[NEIGHBOUR_COLS].to_numpy(float), list(NEIGHBOUR_COLS)
    if name == "aaXz":
        # interaction: a separate copy of z per residue type. A linear model on
        # this is exactly "linear inside each residue-type island", which is the
        # conditional-code hypothesis written as a feature set.
        oh, _ = _block(df, "aa")
        z, _ = _block(df, "z")
        inter = (oh[:, :, None] * z[:, None, :]).reshape(len(df), -1)
        return np.concatenate([oh, inter], axis=1), (
            [f"aa_{a}" for a in AA3] + [f"{a}:z{k}" for a in AA3 for k in range(8)])
    if name == "angles":  # backbone torsions as sin/cos, an upper-bound reference
        cols = ["phi", "psi"]
        sc = np.concatenate([to_sincos(df[c].to_numpy(float)) for c in cols], axis=-1)
        return sc, [f"{c}_{t}" for c in cols for t in ("sin", "cos")]
    raise KeyError(name)


def design_matrix(df: pd.DataFrame, spec: str) -> tuple[np.ndarray, list[str]]:
    """spec is '+'-joined block names, e.g. 'aa+z' or 'ca'."""
    blocks = [_block(df, n) for n in spec.split("+")]
    return (np.concatenate([b[0] for b in blocks], axis=1),
            [n for b in blocks for n in b[1]])


def _common_rows(df, specs, target) -> np.ndarray:
    """Rows usable by EVERY spec in `specs`, and with a defined label.

    Pass all the specs being compared, not one at a time: the Ca-trace block is
    NaN near chain ends and numbering gaps (4.5% of our rows) while `z` is
    always finite, so scoring each feature set on its own usable rows compares
    them on different data as well as different features.
    """
    keep = defined(df[target])
    for spec in specs:
        X, _ = design_matrix(df, spec)
        keep &= np.isfinite(X).all(1)
    return keep


def _make_clf(model: str):
    if model == "linear":
        return LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
    if model == "gbm":
        return HistGradientBoostingClassifier(max_iter=200, random_state=0)
    raise KeyError(model)


def probe_classify(df, target, specs, n_splits=5, seed=0, permute=True,
                   model: str = "linear") -> pd.DataFrame:
    """Out-of-fold accuracy and macro-F1 for each feature set on shared rows.

    `model="gbm"` swaps the linear readout for gradient boosting, which turns
    the probe into a test of whether information is present at all rather than
    whether it is linearly arranged.
    """
    keep = _common_rows(df, specs, target)
    d = df.loc[keep]
    y = d[target].to_numpy()
    groups = d.pid.to_numpy()
    folds = list(GroupKFold(n_splits=min(n_splits, d.pid.nunique())).split(d, y, groups))

    maj = pd.Series(y).value_counts(normalize=True).iloc[0]
    out = [dict(spec="majority-class", n_features=0, accuracy=maj,
                macro_f1=f1_score(y, np.full_like(y, pd.Series(y).mode()[0]),
                                  average="macro", zero_division=0), null_accuracy=np.nan)]

    rng = np.random.default_rng(seed)
    for spec in specs:
        X, names = design_matrix(d, spec)
        pred = np.empty_like(y)
        pred_null = np.empty_like(y)
        for tr, te in folds:
            sc = StandardScaler().fit(X[tr])
            clf = _make_clf(model)
            clf.fit(sc.transform(X[tr]), y[tr])
            pred[te] = clf.predict(sc.transform(X[te]))
            if permute:
                clf_n = _make_clf(model)
                clf_n.fit(sc.transform(X[tr]), rng.permutation(y[tr]))
                pred_null[te] = clf_n.predict(sc.transform(X[te]))
        out.append(dict(
            spec=spec, n_features=len(names),
            accuracy=float((pred == y).mean()),
            macro_f1=float(f1_score(y, pred, average="macro", zero_division=0)),
            null_accuracy=float((pred_null == y).mean()) if permute else np.nan))
    res = pd.DataFrame(out)
    res.attrs["n_rows"] = int(keep.sum())
    res.attrs["n_proteins"] = int(d.pid.nunique())
    return res


def probe_angle(df, target, specs, n_splits=5, seed=0, period=360.0,
                model: str = "linear") -> pd.DataFrame:
    """Ridge on sin/cos targets; scored with wrapped circular MAE in degrees."""
    keep = _common_rows(df, specs, target)
    d = df.loc[keep]
    ang = d[target].to_numpy(float)
    Y = to_sincos(ang)
    groups = d.pid.to_numpy()
    folds = list(GroupKFold(n_splits=min(n_splits, d.pid.nunique())).split(d, ang, groups))

    # trivial baseline: single global circular mean
    from .circular import circ_mean
    out = [dict(spec="global-circular-mean", n_features=0,
                mae=float(np.mean(np.abs(angle_error(circ_mean(ang), ang, period)))),
                within_30=float(np.mean(np.abs(angle_error(circ_mean(ang), ang, period)) < 30)))]

    for spec in specs:
        X, names = design_matrix(d, spec)
        pred = np.zeros_like(Y)
        for tr, te in folds:
            sc = StandardScaler().fit(X[tr])
            if model == "linear":
                r = Ridge(alpha=1.0).fit(sc.transform(X[tr]), Y[tr])
                pred[te] = r.predict(sc.transform(X[te]))
            else:  # fit sin and cos with separate boosted trees
                for j in range(Y.shape[1]):
                    g = HistGradientBoostingRegressor(max_iter=200,
                                                      random_state=seed)
                    pred[te, j] = g.fit(X[tr], Y[tr, j]).predict(X[te])
        err = np.abs(angle_error(from_sincos(pred), ang, period))
        out.append(dict(spec=spec, n_features=len(names),
                        mae=float(err.mean()), within_30=float((err < 30).mean())))
    res = pd.DataFrame(out)
    res.attrs["n_rows"] = int(keep.sum())
    return res


def probe_per_residue_type(df, target, specs, min_count=150, n_splits=5) -> pd.DataFrame:
    """Same classification probe run separately inside each residue type.

    This is the disentanglement test. If the code were axis-aligned, a probe
    pooled over all residue types would do as well as these; if identity and
    conformation share dimensions, the per-type probes win.
    """
    rows = []
    for aa in sorted(df.aa3.unique()):
        sub = df[df.aa3 == aa]
        keep = _common_rows(sub, specs, target)
        if keep.sum() < min_count or sub.loc[keep, target].nunique() < 2:
            continue
        r = probe_classify(sub.loc[keep], target, specs, n_splits=n_splits, permute=False)
        for _, row in r.iterrows():
            rows.append(dict(aa3=aa, n=int(keep.sum()), **row.to_dict()))
    return pd.DataFrame(rows)
