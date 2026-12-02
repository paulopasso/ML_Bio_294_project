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


def _shuffle(y: np.ndarray, rng, strata: np.ndarray | None) -> np.ndarray:
    """Label shuffle for the probe's null; within strata when given.

    The GLOBAL shuffle (strata=None) is the usual permutation null, and for a
    probe whose features encode residue identity it is too easy to beat: it
    destroys the residue-type propensity that a trivial lookup table already
    exploits, so even an uninformative latent clears it.

    The stratified shuffle keeps each residue type's label distribution intact
    and only scrambles WHICH residue of that type gets which label, so a probe
    that scores above it is using something beyond residue-type propensity.
    It is NOT interchangeable with the global shuffle, and it has a floor that
    has to be reported with it -- see `permutation_floor`.
    """
    if strata is None:
        return rng.permutation(y)
    out = y.copy()
    for v in np.unique(strata):
        m = strata == v
        out[m] = rng.permutation(y[m])
    return out


def permutation_floor(y, strata=None) -> float:
    """Fraction of labels a permutation leaves CORRECT by construction.

    THIS IS WHY A STRATIFIED NULL CANNOT BE READ AS SELECTIVITY ON ITS OWN. A
    permutation that preserves a stratum's label marginal also leaves
    sum_k p_k^2 of that stratum's labels sitting on the same rows. For a
    binary label that is strongly skewed inside the stratum -- ILE is ~90%
    buried -- that is most of them: the within-residue-type floor for `buried`
    is 0.59 against a global floor of 0.50. A null model fitted on those
    labels can then score far above majority class on the TRUE labels without
    any residue-level signal at all, purely through the type-propensity
    channel the shuffle deliberately preserved.

    So a stratified null is a PROPENSITY BASELINE (what does the probe add
    over knowing each type's label distribution?), not a control task, and
    `accuracy - null` against it is not a selectivity. Both nulls are reported
    for every rung, each with its floor.
    """
    ser = pd.Series(y)
    if strata is None:
        p = ser.value_counts(normalize=True).to_numpy()
        return float((p ** 2).sum())
    tot, n = 0.0, 0
    for _, g in ser.groupby(np.asarray(strata), sort=False):
        p = g.value_counts(normalize=True).to_numpy()
        tot += float((p ** 2).sum()) * len(g)
        n += len(g)
    return float(tot / max(n, 1))


def probe_classify(df, target, specs, n_splits=5, seed=0, permute=True,
                   model: str = "linear",
                   permute_within: str | None = None) -> pd.DataFrame:
    """Out-of-fold accuracy and macro-F1 for each feature set on shared rows.

    `model="gbm"` swaps the linear readout for gradient boosting, which turns
    the probe into a test of whether information is present at all rather than
    whether it is linearly arranged.

    `permute=True` fits shuffled-label models per fold and reports their
    out-of-fold accuracy. Boosted probes need this -- Hewitt & Liang's MLP
    scores 97.3 on POS against 92.8 on random labels, so an unselective probe
    looks strong. Two nulls come back, because they answer different questions
    and conflating them is a trap (see `permutation_floor`):

      null_accuracy         global shuffle. Selectivity in the usual sense is
                            `accuracy - null_accuracy`.
      null_accuracy_within  shuffle stratified by `permute_within` (`"aa3"`).
                            A propensity baseline, not a selectivity: it keeps
                            each residue type's label distribution, so part of
                            it is guaranteed by construction.

    Each is reported with its floor (`null_floor`, `null_within_floor`), the
    fraction of labels the corresponding permutation leaves in place.
    """
    keep = _common_rows(df, specs, target)
    d = df.loc[keep]
    y = d[target].to_numpy()
    groups = d.pid.to_numpy()
    folds = list(GroupKFold(n_splits=min(n_splits, d.pid.nunique())).split(d, y, groups))

    if permute_within is not None and permute_within == target:
        raise ValueError("stratifying the null by the target is degenerate")
    strata = d[permute_within].to_numpy() if permute_within else None

    maj = pd.Series(y).value_counts(normalize=True).iloc[0]
    floor = permutation_floor(y) if permute else np.nan
    floor_w = (permutation_floor(y, strata) if permute and strata is not None
               else np.nan)
    base = dict(null_within_col=permute_within or "",
                null_floor=floor, null_within_floor=floor_w)
    out = [dict(spec="majority-class", n_features=0, accuracy=maj,
                macro_f1=f1_score(y, np.full_like(y, pd.Series(y).mode()[0]),
                                  average="macro", zero_division=0),
                null_accuracy=np.nan, null_accuracy_within=np.nan, **base)]

    rng = np.random.default_rng(seed)
    for spec in specs:
        X, names = design_matrix(d, spec)
        pred = np.empty_like(y)
        pred_null = np.empty_like(y)
        pred_null_w = np.empty_like(y)
        for tr, te in folds:
            sc = StandardScaler().fit(X[tr])
            A, B = sc.transform(X[tr]), sc.transform(X[te])
            clf = _make_clf(model)
            clf.fit(A, y[tr])
            pred[te] = clf.predict(B)
            if permute:
                pred_null[te] = _make_clf(model).fit(
                    A, _shuffle(y[tr], rng, None)).predict(B)
                if strata is not None:
                    pred_null_w[te] = _make_clf(model).fit(
                        A, _shuffle(y[tr], rng, strata[tr])).predict(B)
        out.append(dict(
            spec=spec, n_features=len(names),
            accuracy=float((pred == y).mean()),
            macro_f1=float(f1_score(y, pred, average="macro", zero_division=0)),
            null_accuracy=float((pred_null == y).mean()) if permute else np.nan,
            null_accuracy_within=(float((pred_null_w == y).mean())
                                  if permute and strata is not None else np.nan),
            **base))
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
