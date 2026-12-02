"""T9: how the eight dimensions are divided.

Part A left a contradiction to resolve. Identity is linearly inseparable from
conformation in this latent --- the nineteen identity logit contrasts span all
of R^8, so the null space is empty and no identity-orthogonal direction exists
--- and yet one fitted direction flips leucine rotamers at 0.983 while identity
survives at 1.000. Both cannot be true of a latent that is partitioned into an
identity subspace plus a conformation subspace. They are both true of a
*fibered* one: identity selects a region of R^8, and variation within that
region encodes the degrees of freedom that type actually has.

This module measures that. The central number is `fiber_dim`: the effective
dimensionality of the within-type latent cloud, which the fibered hypothesis
predicts should track how many chi angles the type possesses --- near zero for
GLY and ALA, largest for LYS and ARG.

Three statements about what is and is not being claimed:

* **The budget is a heuristic, not a decomposition.** `8 - rank(S_b)` is
  reported as a nominal remainder, and the between- and within-class subspaces
  are not orthogonal, so the shares do not add to eight and must not be
  presented as a partition. Every function here returns the overlap alongside
  the shares so the caveat can be quantified rather than asserted.

* **Effective rank needs two measures or none.** A participation ratio and a
  95%-of-variance count answer slightly different questions and can disagree;
  reporting one alone invites reading it as exact. Both are always returned.

* **Eight dimensions and a few hundred samples for the rarer types is thin.**
  `fiber_dimension` returns `n` so an underpowered type is visible, and the
  regression in `chi_count_regression` is accompanied by a permutation test
  rather than an asymptotic p-value.
"""
from __future__ import annotations

import numpy as np

from .constants import (CHI_REGRESSION_EXCLUDE, HYDROPATHY, N_CHI_TOTAL,
                        RESIDUE_VOLUME)


# --------------------------------------------------------------------------
# 1. effective rank
# --------------------------------------------------------------------------
def participation_ratio(eigvals) -> float:
    """(sum lambda)^2 / sum lambda^2 --- effective number of active dimensions.

    Equals d for an isotropic spectrum and 1 for a rank-one one, and unlike a
    threshold count it is continuous, so it can be regressed on. Negative
    eigenvalues from round-off are clipped to zero.
    """
    lam = np.clip(np.asarray(eigvals, dtype=float), 0.0, None)
    s = lam.sum()
    return float(s * s / np.sum(lam ** 2)) if s > 0 else 0.0


def variance_count(eigvals, frac: float = 0.95) -> int:
    """How many components are needed to reach `frac` of the total variance."""
    lam = np.sort(np.clip(np.asarray(eigvals, dtype=float), 0.0, None))[::-1]
    if lam.sum() <= 0:
        return 0
    return int(np.searchsorted(np.cumsum(lam) / lam.sum(), frac) + 1)


def spectrum(cov) -> dict:
    """Eigenspectrum of a symmetric matrix plus both effective-rank measures."""
    lam = np.linalg.eigvalsh(np.asarray(cov, dtype=float))[::-1]
    lam = np.clip(lam, 0.0, None)
    return dict(
        eigenvalues=lam.tolist(),
        total_variance=float(lam.sum()),
        participation_ratio=participation_ratio(lam),
        n_components_95=variance_count(lam, 0.95),
        n_components_99=variance_count(lam, 0.99),
        condition_number=(float(lam[0] / lam[-1]) if lam[-1] > 0 else np.inf),
    )


# --------------------------------------------------------------------------
# 2. scatter decomposition
# --------------------------------------------------------------------------
def scatter(Z, labels) -> dict:
    """Between- and within-class scatter, as covariance-normalised matrices.

    `S_b` is the covariance of the class means weighted by class frequency and
    `S_w` the frequency-weighted mean of the within-class covariances, so the
    two sum to the total covariance exactly (the usual decomposition) and their
    traces are directly comparable as fractions of it.

    Also returns the principal angles between the two leading subspaces. This
    is the number that licenses or forbids reading the traces as a budget: if
    the subspaces were orthogonal the shares would partition the variance, and
    they are not, so the overlap has to be stated.
    """
    Z = np.asarray(Z, dtype=float)
    labels = np.asarray(labels)
    d = Z.shape[1]

    # Classes with a single member have no within-class covariance and are
    # dropped. The grand mean and the total covariance must then be taken over
    # the SAME rows that survive, or the identity S_b + S_w = total quietly
    # stops holding by however much the dropped rows shift the mean --- and
    # `frac_between + frac_within` would no longer sum to one, which is the
    # only thing signalling that anything went wrong.
    keep = np.zeros(len(Z), dtype=bool)
    counts = {}
    for c in np.unique(labels):
        m = labels == c
        n = int(m.sum())
        if n < 2:
            continue
        counts[str(c)] = n
        keep |= m
    Zk, lk = Z[keep], labels[keep]
    mu = Zk.mean(0)
    Sb = np.zeros((d, d))
    Sw = np.zeros((d, d))
    for c, n in counts.items():
        m = lk == c
        mc = Zk[m].mean(0)
        dv = (mc - mu)[:, None]
        Sb += n * (dv @ dv.T)
        Sw += n * np.cov(Zk[m], rowvar=False, bias=True)
    N = sum(counts.values())
    Sb, Sw = Sb / N, Sw / N
    total = np.cov(Zk, rowvar=False, bias=True)

    sb, sw = spectrum(Sb), spectrum(Sw)
    rank_b = sb["n_components_95"]
    k = max(1, min(rank_b, d - 1))
    Ub = np.linalg.eigh(Sb)[1][:, ::-1][:, :k]
    Uw = np.linalg.eigh(Sw)[1][:, ::-1][:, :k]
    sv = np.linalg.svd(Ub.T @ Uw, compute_uv=False)
    angles = np.degrees(np.arccos(np.clip(sv, -1, 1)))

    return dict(
        n=int(N), n_classes=len(counts), class_counts=counts,
        S_b=Sb.tolist(), S_w=Sw.tolist(),
        spectrum_between=sb, spectrum_within=sw,
        trace_total=float(np.trace(total)),
        frac_between=float(np.trace(Sb) / np.trace(total)),
        frac_within=float(np.trace(Sw) / np.trace(total)),
        # the budget heuristic the plan asks for, labelled as one
        nominal_remainder=int(Z.shape[1] - rank_b),
        principal_angles_deg=angles.tolist(),
        subspace_overlap_note=(
            "S_b and S_w are not orthogonal; the smallest principal angle "
            "between their leading subspaces is "
            f"{angles.min():.1f} deg, so trace shares are a budget heuristic "
            "and not a decomposition of the eight dimensions."),
    )


# --------------------------------------------------------------------------
# 3. fiber dimension and the central regression
# --------------------------------------------------------------------------
def fiber_dimension(Z, types, min_n: int = 30) -> dict:
    """Within-type effective dimensionality, per residue type.

    The fibered hypothesis's prediction is about this quantity and nothing
    else: if identity selects a region and within-region variation carries the
    type's own degrees of freedom, then a type with no chi angles has a small
    fiber and a type with four has a large one.

    Scale is deliberately not removed. A type's fiber could be large in
    participation ratio while carrying very little variance, which would be a
    fiber that is round but tiny, so `total_variance` is returned beside the
    ratio and the regression below is run against both.
    """
    Z = np.asarray(Z, dtype=float)
    types = np.asarray(types)
    out = {}
    for aa in np.unique(types):
        m = types == aa
        n = int(m.sum())
        if n < min_n:
            out[str(aa)] = dict(n=n, underpowered=True)
            continue
        cov = np.cov(Z[m], rowvar=False, bias=True)
        sp = spectrum(cov)
        out[str(aa)] = dict(
            n=n, underpowered=bool(n < 10 * Z.shape[1]),
            fiber_dim=sp["participation_ratio"],
            fiber_dim_95=sp["n_components_95"],
            total_variance=sp["total_variance"],
            eigenvalues=sp["eigenvalues"],
            n_chi=N_CHI_TOTAL.get(str(aa)),
        )
    return out


def chi_count_regression(fiber: dict, key: str = "fiber_dim",
                         exclude=CHI_REGRESSION_EXCLUDE,
                         n_perm: int = 10000, seed: int = 0) -> dict:
    """Regress fiber dimension on chi count. THE test of the fibered hypothesis.

    One point per residue type, so n <= 20 and an asymptotic p-value would be
    optimistic. The permutation test shuffles the chi-count labels across types
    and recomputes the slope, which is the honest null for "fiber dimension has
    nothing to do with how many chi angles a type has".

    PRO is excluded and reported separately: its ring closure couples chi1 and
    chi2, so it does not have the two independent degrees of freedom its count
    implies, and leaving it in would test a different hypothesis from the one
    stated.
    """
    exclude = set(exclude)
    pts = [(aa, v) for aa, v in fiber.items()
           if not v.get("underpowered", False) and key in v
           and v.get("n_chi") is not None]
    used = [(aa, v) for aa, v in pts if aa not in exclude]
    if len(used) < 4:
        return dict(n=len(used), error="too few types")
    names = [aa for aa, _ in used]
    x = np.array([float(v["n_chi"]) for _, v in used])
    y = np.array([float(v[key]) for _, v in used])

    def fit(xx, yy):
        A = np.stack([xx, np.ones_like(xx)], axis=1)
        coef, *_ = np.linalg.lstsq(A, yy, rcond=None)
        pred = A @ coef
        ss_res = float(((yy - pred) ** 2).sum())
        ss_tot = float(((yy - yy.mean()) ** 2).sum())
        return coef, (1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan)

    coef, r2 = fit(x, y)
    # n_perm = 0 skips the permutation test. The bootstrap calls this function
    # 2,000 times and does not need a permutation null inside each replicate;
    # running one would multiply the cost by n_perm for no information.
    rng = np.random.default_rng(seed)
    null = np.array([fit(x, y[rng.permutation(len(y))])[0][0]
                     for _ in range(max(int(n_perm), 0))])
    p = float((np.abs(null) >= abs(coef[0])).mean()) if len(null) else None

    # rank correlation too: the prediction is monotone, not necessarily linear
    def spearman(a, b):
        ra = np.argsort(np.argsort(a)).astype(float)
        rb = np.argsort(np.argsort(b)).astype(float)
        return float(np.corrcoef(ra, rb)[0, 1])

    floor = [aa for aa in names if N_CHI_TOTAL[aa] == 0]
    ceil = [aa for aa in names if N_CHI_TOTAL[aa] == 4]
    return dict(
        key=key, n=len(used), types=names, excluded=sorted(exclude & set(dict(pts))),
        slope=float(coef[0]), intercept=float(coef[1]), r2=float(r2),
        spearman=spearman(x, y),
        perm_p=p, n_perm=int(n_perm),
        perm_slope_sd=(float(null.std()) if len(null) else None),
        by_chi_count={int(k): float(np.mean(y[x == k])) for k in np.unique(x)},
        floor_types={aa: float(dict(used)[aa][key]) for aa in floor},
        ceiling_types={aa: float(dict(used)[aa][key]) for aa in ceil},
        floor_below_ceiling=(bool(np.mean([dict(used)[aa][key] for aa in floor])
                                  < np.mean([dict(used)[aa][key] for aa in ceil]))
                             if floor and ceil else None),
        pro={aa: float(v[key]) for aa, v in pts if aa in exclude},
        # A verdict needs both a positive slope and a permutation test to
        # back it; with n_perm = 0 (bootstrap replicates) there is no test, so
        # the verdict is withheld rather than defaulted either way.
        verdict=("not assessed (no permutation test)" if p is None else
                 "consistent with fibering" if coef[0] > 0 and p < 0.05
                 else "not consistent with fibering"),
    )


# --------------------------------------------------------------------------
# 4. payload accounting
# --------------------------------------------------------------------------
def _grouped_multioutput_r2(X, Y, groups, n_splits: int = 5):
    """Out-of-fold fraction of Y's total variance explained by linear X.

    Y is the 8-dimensional latent, so this is multivariate: the number reported
    is 1 - tr(residual cov) / tr(total cov), which weights the dimensions by
    their variance and is the natural scalar for "how much of the latent does
    this set of properties account for".

    Chain-grouped folds, because residues in one chain share an orientation, a
    fold and a crystallisation condition, and a residue-level split would leak
    all three and inflate every number here.
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import GroupKFold
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    groups = np.asarray(groups)
    ok = np.isfinite(X).all(1) & np.isfinite(Y).all(1)
    X, Y, groups = X[ok], Y[ok], groups[ok]
    if len(Y) < 20 or X.shape[1] == 0:
        return np.nan, int(len(Y))
    k = int(min(n_splits, len(np.unique(groups))))
    if k < 2:
        return np.nan, int(len(Y))
    pred = np.zeros_like(Y)
    for tr, te in GroupKFold(n_splits=k).split(X, Y, groups):
        pred[te] = LinearRegression().fit(X[tr], Y[tr]).predict(X[te])
    ss_res = float(((Y - pred) ** 2).sum())
    ss_tot = float(((Y - Y.mean(0)) ** 2).sum())
    return (1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan), int(len(Y))


def payload_accounting(Z, groups, blocks: dict, order=None,
                       n_splits: int = 5) -> dict:
    """Cumulative variance of the latent explained by nested property blocks.

    `blocks` maps a name to an (n, k) design matrix. They are added in `order`
    and the fraction explained is reported after each addition, so the marginal
    contribution of each block is the difference between consecutive rows. The
    residual after the last block is latent variation attributable to none of
    the properties measured --- which the plan asks to quantify before
    speculating about, so that is all this returns.
    """
    order = list(order) if order is not None else list(blocks)
    rows, design = [], []
    for name in order:
        B = np.asarray(blocks[name], dtype=float)
        design.append(B.reshape(len(B), -1))
        X = np.concatenate(design, axis=1)
        r2, n = _grouped_multioutput_r2(X, Z, groups, n_splits)
        rows.append(dict(block=name, n_features=int(X.shape[1]), n=n,
                         payload_r2=float(r2) if np.isfinite(r2) else None,
                         residual=float(1 - r2) if np.isfinite(r2) else None))
    for i in range(1, len(rows)):
        a, b = rows[i - 1]["payload_r2"], rows[i]["payload_r2"]
        rows[i]["marginal"] = (float(b - a) if a is not None and b is not None
                               else None)
    if rows:
        rows[0]["marginal"] = rows[0]["payload_r2"]
    return dict(order=order, cumulative=rows,
                unexplained=rows[-1]["residual"] if rows else None)


def onehot(values) -> np.ndarray:
    """Dense one-hot of a categorical array, dropping no level.

    Not dropping a level leaves the design collinear with the intercept, which
    `LinearRegression` absorbs; dropping one would make the coefficients
    interpretable but the variance explained is unchanged either way, and only
    the variance explained is used here.
    """
    v = np.asarray(values)
    cats = sorted(set(v.tolist()))
    idx = {c: i for i, c in enumerate(cats)}
    M = np.zeros((len(v), len(cats)))
    M[np.arange(len(v)), [idx[x] for x in v]] = 1.0
    return M


# --------------------------------------------------------------------------
# 5. confusion geometry
# --------------------------------------------------------------------------
def centroid_distances(Z, types, min_n: int = 30, shrink: float = 1e-6) -> dict:
    """Mahalanobis distances between class centroids under pooled within-covariance.

    Pooled `S_w` rather than per-class covariance because the question is how
    far apart the types sit in the geometry the decoder's own readout has to
    work in, and a per-class metric would make the distance asymmetric and
    harder to compare to a confusion matrix, which is also asymmetric but for
    unrelated reasons.
    """
    Z = np.asarray(Z, dtype=float)
    types = np.asarray(types)
    names, mus, Sw, N = [], [], np.zeros((Z.shape[1],) * 2), 0
    for aa in np.unique(types):
        m = types == aa
        if m.sum() < min_n:
            continue
        names.append(str(aa))
        mus.append(Z[m].mean(0))
        Sw += m.sum() * np.cov(Z[m], rowvar=False, bias=True)
        N += int(m.sum())
    Sw = Sw / max(N, 1) + shrink * np.eye(Z.shape[1])
    P = np.linalg.inv(Sw)
    mus = np.array(mus)
    diff = mus[:, None, :] - mus[None, :, :]
    D = np.sqrt(np.maximum(np.einsum("ijk,kl,ijl->ij", diff, P, diff), 0.0))
    return dict(types=names, distance=D.tolist(),
                euclidean=np.linalg.norm(diff, axis=-1).tolist(),
                n=N, pooled_within=Sw.tolist())


def nearest_neighbour_agreement(dist: dict, confusion: dict,
                                top_k: int = 3) -> dict:
    """Does latent geometry predict which type a broken edit decodes as?

    `confusion[src]` maps a decoded type to a count, taken from T5's identity
    failures under random perturbation and T3/T6's failures under steering.
    For each source type the nearest centroids are compared against the most
    frequent decay products, and top-1 and top-k agreement are reported.

    The comparison is only as good as the confusion data: Part A measured decay
    products for three residue types, so three is the n here. That is stated in
    the return value rather than left for the reader to infer from a suspiciously
    round agreement rate.
    """
    names = dist["types"]
    D = np.array(dist["distance"], dtype=float)
    rows = []
    for src, counts in confusion.items():
        if src not in names:
            continue
        i = names.index(src)
        order = [names[j] for j in np.argsort(D[i]) if names[j] != src]
        obs = [a for a, _ in sorted(counts.items(), key=lambda kv: -kv[1])
               if a != src and a in names]
        if not obs:
            continue
        rows.append(dict(
            source=src, nearest=order[:top_k], observed=obs[:top_k],
            top1=bool(order[0] == obs[0]),
            topk=bool(obs[0] in order[:top_k]),
            rank_of_observed_top1=int(order.index(obs[0]) + 1),
            n_candidates=len(order),
        ))
    return dict(
        n_types_with_confusion_data=len(rows), rows=rows,
        top1_agreement=float(np.mean([r["top1"] for r in rows])) if rows else np.nan,
        topk_agreement=float(np.mean([r["topk"] for r in rows])) if rows else np.nan,
        chance_top1=float(np.mean([1.0 / r["n_candidates"] for r in rows])) if rows else np.nan,
        chance_topk=float(np.mean([top_k / r["n_candidates"] for r in rows])) if rows else np.nan,
        top_k=top_k,
    )


def correlate_with_scales(dist: dict) -> dict:
    """Spearman correlation of the centroid-distance matrix with three scales.

    Volume difference, hydropathy difference and BLOSUM62 similarity, over the
    upper triangle. Spearman rather than Pearson because none of the three is
    expected to be linear in a Mahalanobis distance; the claim being tested is
    monotone ordering, not a functional form.
    """
    from Bio.Align import substitution_matrices
    from laprot.constants import THREE_TO_ONE
    names = dist["types"]
    D = np.array(dist["distance"], dtype=float)
    iu = np.triu_indices(len(names), 1)
    d = D[iu]
    bl = substitution_matrices.load("BLOSUM62")

    def pair(fn):
        return np.array([fn(names[i], names[j]) for i, j in zip(*iu)], dtype=float)

    scales = {
        "volume_difference": pair(lambda a, b: abs(RESIDUE_VOLUME[a] - RESIDUE_VOLUME[b])),
        "hydropathy_difference": pair(lambda a, b: abs(HYDROPATHY[a] - HYDROPATHY[b])),
        "blosum62": pair(lambda a, b: float(bl[THREE_TO_ONE[a], THREE_TO_ONE[b]])),
        "chi_count_difference": pair(lambda a, b: abs(N_CHI_TOTAL[a] - N_CHI_TOTAL[b])),
    }

    def spearman(a, b):
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 4:
            return np.nan
        ra = np.argsort(np.argsort(a[ok])).astype(float)
        rb = np.argsort(np.argsort(b[ok])).astype(float)
        return float(np.corrcoef(ra, rb)[0, 1])

    return dict(n_pairs=int(len(d)),
                spearman={k: spearman(d, v) for k, v in scales.items()})


# --------------------------------------------------------------------------
# 6. dimension-wise mutual information
# --------------------------------------------------------------------------
def mutual_information(x_disc, y, n_bins: int = 12) -> dict:
    """MI in bits between a discretised latent dimension and a categorical label.

    Miller-Madow bias correction. Plug-in MI on a finite sample is biased
    upward by roughly (B_x-1)(B_y-1)/(2N ln2) bits, which at 20 identity
    classes and 12 bins is about 0.1 bits at N = 30,000 --- small, but of the
    same order as the differences between dimensions that this measurement is
    supposed to resolve, so correcting it is not optional. Both the raw and the
    corrected value are returned so the size of the correction is visible.
    """
    x = np.asarray(x_disc)
    y = np.asarray(y)
    ok = np.isfinite(x.astype(float)) if x.dtype.kind == "f" else np.ones(len(x), bool)
    x, y = x[ok], y[ok]
    xs, yv = np.unique(x, return_inverse=False), np.unique(y)
    xi = np.searchsorted(xs, x)
    yi = np.searchsorted(yv, y)
    J = np.zeros((len(xs), len(yv)))
    np.add.at(J, (xi, yi), 1.0)
    N = J.sum()
    if N == 0:
        return dict(mi_bits=np.nan)
    P = J / N
    px, py = P.sum(1, keepdims=True), P.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = P * np.log2(P / (px * py))
    mi = float(np.nansum(term))
    k_xy = int((J > 0).sum())
    bias = (k_xy - len(xs) - len(yv) + 1) / (2.0 * N * np.log(2))
    hy = float(-np.nansum(py * np.log2(py)))
    return dict(mi_bits=max(mi - bias, 0.0), mi_bits_raw=mi,
                bias_correction=float(bias), n=int(N),
                label_entropy_bits=hy,
                normalised=(max(mi - bias, 0.0) / hy if hy > 0 else np.nan))


def quantile_bins(x, n_bins: int = 12) -> np.ndarray:
    """Equal-occupancy bins. Avoids empty bins, which inflate the MI bias term."""
    x = np.asarray(x, dtype=float)
    q = np.nanquantile(x, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.searchsorted(np.unique(q), x)


def dimension_attribution(Z, identity, rotamer=None, n_bins: int = 12) -> dict:
    """Per-dimension MI with identity and with rotamer class.

    The expectation is no clean split --- Part A proved identity fills all eight
    dimensions --- and the point of the measurement is to show whether *any*
    dimension comes close to being dedicated, which is a claim about the ratio
    between the two columns rather than about either one alone.
    """
    Z = np.asarray(Z, dtype=float)
    rows = []
    for k in range(Z.shape[1]):
        b = quantile_bins(Z[:, k], n_bins)
        r = dict(dim=k, identity=mutual_information(b, identity, n_bins))
        if rotamer is not None:
            rot = np.asarray(rotamer)
            m = np.array([str(x) not in ("", "nan", "None") for x in rot])
            r["rotamer"] = mutual_information(b[m], rot[m], n_bins)
            a = r["identity"]["normalised"]
            c = r["rotamer"]["normalised"]
            r["rotamer_over_identity"] = (float(c / a) if a and np.isfinite(a)
                                          and a > 0 else None)
        rows.append(r)
    return dict(n_bins=n_bins, rows=rows)


__all__ = ["participation_ratio", "variance_count", "spectrum", "scatter",
           "fiber_dimension", "chi_count_regression", "payload_accounting",
           "onehot", "centroid_distances", "nearest_neighbour_agreement",
           "correlate_with_scales", "mutual_information", "quantile_bins",
           "dimension_attribution"]
