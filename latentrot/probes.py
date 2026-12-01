"""T2: linear probes on per-residue latents, and the edit directions built from them.

The plan's decisive question lives here. With `z` in R^8 and an identity probe
`W_id` of rank up to 8, the null space of the identity row space may be
0- or 1-dimensional --- in which case identity and conformation are *not*
separable by a linear projection in this latent, and that is itself the
finding. `null_space_report` answers it numerically before any direction is
built, and `soft_direction` provides the fallback the plan asks for.

Four direction families are produced, each as its own `direction_id` so T3
never averages them together:

  d_raw_mean   difference of class-conditional latent means
  d_raw_logit  difference of multinomial-logistic weight rows
  d_orth       d_raw_mean projected onto the identity null space
  d_soft_<w>   maximises rotamer-logit gain under an L2 penalty w on the
               predicted identity-logit change

Everything is fitted twice --- once on globally-framed latents, once on
latents read in each residue's own backbone frame --- because Part A measured
that this latent is frame-entangled, so a direction fitted in one global
orientation does not transfer to another. The two fits are kept as separate
`frame` values and T3 runs both.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------------------------------
# probes
# --------------------------------------------------------------------------
def grouped_fit_predict(X, y, groups, model_fn, n_splits: int = 5, seed: int = 0):
    """Out-of-fold predictions with a chain-level split.

    Residues in one chain are not independent: they share an orientation, a
    fold, and a crystallisation condition. Splitting by residue would leak all
    three, so `GroupKFold` on the chain is the only honest option.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    groups = np.asarray(groups)
    n_splits = int(min(n_splits, len(np.unique(groups))))
    pred = np.empty(len(y), dtype=y.dtype)
    proba = None
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        sc = StandardScaler().fit(X[tr])
        m = model_fn()
        m.fit(sc.transform(X[tr]), y[tr])
        pred[te] = m.predict(sc.transform(X[te]))
        if hasattr(m, "predict_proba"):
            p = m.predict_proba(sc.transform(X[te]))
            if proba is None:
                proba = np.zeros((len(y), p.shape[1]))
                classes = m.classes_
            if list(m.classes_) == list(classes):
                proba[te] = p
    return pred, proba


def linear_probe(seed: int = 0, C: float = 1.0):
    # scikit-learn >= 1.7 removed the `multi_class` argument; multinomial is
    # now what a multiclass LogisticRegression does by default, which is the
    # behaviour this project wants and what the lockfile's 1.9.1 provides.
    return lambda: LogisticRegression(max_iter=5000, C=C, random_state=seed)


def mlp_probe(seed: int = 0, hidden: int = 64):
    return lambda: MLPClassifier(hidden_layer_sizes=(hidden,), max_iter=3000,
                                 random_state=seed, early_stopping=False)


def probe_report(y_true, y_pred, labels=None) -> dict:
    """Balanced accuracy, plain accuracy, per-class recall, confusion matrix."""
    labels = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.diag(cm) / cm.sum(1)
    return dict(
        n=int(len(y_true)),
        accuracy=float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
        labels=labels,
        support=cm.sum(1).tolist(),
        per_class_recall={l: (float(r) if np.isfinite(r) else None)
                          for l, r in zip(labels, recall)},
        confusion=cm.tolist(),
    )


def majority_baseline(y_true) -> dict:
    """Always predict the most frequent class."""
    vals, cnt = np.unique(y_true, return_counts=True)
    maj = vals[np.argmax(cnt)]
    return probe_report(y_true, np.full(len(y_true), maj), labels=vals)


def shuffled_baseline(X, y, groups, seed: int = 0, n_perm: int = 10,
                      n_splits: int = 5) -> dict:
    """Refit the probe on labels permuted WITHIN the training procedure.

    Permuting globally and then group-splitting would still let the probe
    exploit per-chain class frequencies, so the permutation is done once over
    all rows and the whole grouped-CV fit is repeated --- which is what T5's
    shuffled-label control also does, with the same helper.
    """
    rng = np.random.default_rng(seed)
    accs, bals = [], []
    for _ in range(n_perm):
        yp = y[rng.permutation(len(y))]
        pred, _ = grouped_fit_predict(X, yp, groups, linear_probe(seed), n_splits)
        accs.append(float(np.mean(pred == yp)))
        bals.append(float(balanced_accuracy_score(yp, pred)))
    return dict(n_perm=n_perm, accuracy_mean=float(np.mean(accs)),
                accuracy_sd=float(np.std(accs)),
                balanced_accuracy_mean=float(np.mean(bals)),
                balanced_accuracy_sd=float(np.std(bals)))


def fit_identity_probe(X, y_aa, groups, seed: int = 0, n_splits: int = 5):
    """20-way identity probe. Returns (report, W, b, scaler) fitted on all rows.

    The out-of-fold report measures generalisation; the full-data weights are
    what the orthogonalisation needs, since a direction must be a single fixed
    vector rather than one per fold.
    """
    pred, _ = grouped_fit_predict(X, y_aa, groups, linear_probe(seed), n_splits)
    rep = probe_report(y_aa, pred)
    sc = StandardScaler().fit(X)
    m = LogisticRegression(max_iter=5000,
                           random_state=seed).fit(sc.transform(X), y_aa)
    return rep, m.coef_, m.intercept_, sc, list(m.classes_)


# --------------------------------------------------------------------------
# the null-space question
# --------------------------------------------------------------------------
def null_space_report(W_id, classes, aa: str, rtol: float = 1e-10) -> dict:
    """Dimension of the null space of the identity logit contrasts involving `aa`.

    The rows that matter are the contrasts `w_aa - w_other`, not `W_id`
    itself: a direction is identity-preserving for `aa` exactly when it does
    not change the margin between `aa` and any competitor. There are 19 such
    contrasts in R^8, so the null space is generically empty --- and saying so
    with a measured rank is the point of this function.
    """
    W_id = np.asarray(W_id, dtype=float)
    k = classes.index(aa)
    contrasts = np.delete(W_id - W_id[k], k, axis=0)       # (19, 8)
    u, s, vt = np.linalg.svd(contrasts, full_matrices=True)
    tol = max(contrasts.shape) * np.finfo(float).eps * (s[0] if len(s) else 0)
    rank = int((s > max(tol, rtol * (s[0] if len(s) else 1))).sum())
    d = W_id.shape[1]
    null = vt[rank:].T if rank < d else np.zeros((d, 0))
    return dict(
        aa=aa, latent_dim=d, n_contrasts=int(contrasts.shape[0]),
        rank=rank, null_dim=int(d - rank),
        singular_values=s.tolist(),
        null_basis=null.tolist(),
        # effective rank at a practical tolerance: how many contrast
        # directions carry real signal rather than numerical dust
        rank_1pct=int((s > 0.01 * s[0]).sum()) if len(s) else 0,
        rank_10pct=int((s > 0.10 * s[0]).sum()) if len(s) else 0,
    )


# --------------------------------------------------------------------------
# directions
# --------------------------------------------------------------------------
def unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return (v / n, float(n)) if n > 0 else (None, 0.0)


def mean_diff_direction(Z, labels, src: str, dst: str):
    """Difference of class-conditional means, src -> dst."""
    a, b = Z[labels == src], Z[labels == dst]
    if len(a) < 2 or len(b) < 2:
        return None, {}
    d, n = unit(b.mean(0) - a.mean(0))
    if d is None:
        return None, {}
    return d, dict(n_src=int(len(a)), n_dst=int(len(b)), raw_norm=n,
                   src_std_along=float(np.std(a @ d)),
                   dst_std_along=float(np.std(b @ d)),
                   gap_in_src_std=float((b.mean(0) - a.mean(0)) @ d
                                        / max(np.std(a @ d), 1e-12)))


def logit_diff_direction(Z, labels, src: str, dst: str, seed: int = 0):
    """Difference of multinomial-logistic weight rows, src -> dst.

    A decision-boundary normal rather than a displacement between clouds.
    Kept as a separate direction_id because the two answer different
    questions and can disagree.
    """
    sc = StandardScaler().fit(Z)
    m = LogisticRegression(max_iter=5000,
                           random_state=seed).fit(sc.transform(Z), labels)
    cls = list(m.classes_)
    if src not in cls or dst not in cls:
        return None, {}
    # undo the scaling so the direction lives in raw latent space
    w = (m.coef_[cls.index(dst)] - m.coef_[cls.index(src)]) / sc.scale_
    d, n = unit(w)
    return d, dict(raw_norm=n, classes=cls)


def orth_direction(d_raw, null_basis):
    """Project a direction onto the identity null space.

    Returns None when the null space is empty, which is the expected outcome
    at d = 8 with 19 identity contrasts; T3 then uses `soft_direction`.
    """
    B = np.asarray(null_basis, dtype=float)
    if B.size == 0 or B.shape[1] == 0:
        return None, dict(reason="identity null space is empty")
    proj = B @ (B.T @ np.asarray(d_raw, dtype=float))
    d, n = unit(proj)
    if d is None:
        return None, dict(reason="raw direction lies entirely in the identity row space")
    return d, dict(retained_fraction=float(n), null_dim=int(B.shape[1]))


def soft_direction(Z, labels, src: str, dst: str, W_id, classes, aa: str,
                   penalty: float, seed: int = 0):
    """Maximise rotamer-logit gain under an L2 penalty on identity-logit change.

    Closed form. Let `g` be the rotamer direction's gain vector (the
    src->dst logistic contrast) and `A` the matrix of identity contrasts
    `w_aa - w_other`. The objective

        max_d  g.d  -  (w/2) ||A d||^2     s.t. ||d|| = 1

    has solution proportional to `(w A^T A + I)^-1 g` --- ridge-regularised
    towards directions that leave every identity margin unchanged. `w -> 0`
    recovers the raw logit direction and `w -> inf` recovers the null-space
    projection, so sweeping `w` interpolates exactly between the two
    alternatives the plan names, and the whole sweep is kept.
    """
    g, _ = logit_diff_direction(Z, labels, src, dst, seed)
    if g is None:
        return None, {}
    W_id = np.asarray(W_id, dtype=float)
    k = classes.index(aa)
    A = np.delete(W_id - W_id[k], k, axis=0)
    d_dim = W_id.shape[1]
    Mx = penalty * (A.T @ A) + np.eye(d_dim)
    d, n = unit(np.linalg.solve(Mx, g))
    if d is None:
        return None, {}
    return d, dict(penalty=penalty,
                   identity_logit_norm=float(np.linalg.norm(A @ d)),
                   identity_logit_norm_raw=float(np.linalg.norm(A @ g)),
                   cos_with_raw=float(d @ g))


def dose_scale(Z) -> float:
    """The Angstrom-free unit the alpha grid is expressed in.

    One scalar per fitting cloud: the mean per-dimension standard deviation of
    the latents the direction was fitted on. An edit is then
    `z + alpha * dose_scale * d` with `d` a unit vector, so

      * alpha is comparable across directions, residue types and frames;
      * every direction takes the SAME Euclidean step at the same alpha,
        which is what makes T5's random control norm-matched by construction
        rather than by a separate rescaling step.

    Using the per-direction projected spread `std(Z @ d)` instead would be
    more natural per direction and is reported alongside as `std_along`, but
    it would make the random control's step length differ from the fitted
    one, which is the single comparison the whole result rests on.
    """
    return float(np.std(np.asarray(Z, dtype=float), axis=0).mean())


def direction_norm_in_std(d, Z) -> float:
    """Length of a unit direction measured in per-dimension latent std units."""
    sd = np.std(np.asarray(Z, dtype=float), axis=0)
    return float(np.linalg.norm(np.asarray(d) * sd))


# --------------------------------------------------------------------------
# locality / stability of directions
# --------------------------------------------------------------------------
def stratum_directions(Z, labels, strata, src: str, dst: str, min_n: int = 25):
    """Refit the mean-difference direction inside each stratum.

    Because beta = 1e-4 leaves the latent near-unregularised, a direction is
    only expected to be locally linear. Low cosine similarity between
    stratum-specific directions and the global one means T3 must use
    stratum-local directions and report both.
    """
    out = {}
    glob, _ = mean_diff_direction(Z, labels, src, dst)
    for s in np.unique(strata):
        m = strata == s
        if (labels[m] == src).sum() < min_n or (labels[m] == dst).sum() < min_n:
            continue
        d, meta = mean_diff_direction(Z[m], labels[m], src, dst)
        if d is None:
            continue
        out[str(s)] = dict(direction=d.tolist(), n=int(m.sum()),
                           cos_with_global=float(d @ glob) if glob is not None else None,
                           **{k: v for k, v in meta.items() if k != "classes"})
    names = list(out)
    pair = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = np.array(out[names[i]]["direction"])
            b = np.array(out[names[j]]["direction"])
            pair[f"{names[i]}|{names[j]}"] = float(a @ b)
    return dict(strata=out, pairwise_cosine=pair,
                global_direction=glob.tolist() if glob is not None else None)
