"""T11: the non-conformational payload, and how much of it is backbone.

GLY and ALA have no chi angles. Any structure in their latent clouds beyond
identity is therefore, by construction, not side-chain conformation --- which
makes them the one clean null probe in the whole project: a positive result on
GLY/ALA cannot be explained away as rotamer information leaking through.

Separately, the decoder receives only Calpha and has to place N, C, O and
Cbeta. Some of that must come from the latent, or else the transformer is
inferring it from the neighbouring Calpha trace. Those two sources are
confounded in any single reconstruction number, and this module separates them
by ablation:

    z -> class-conditional mean   keeps identity, destroys all residue-specific
                                  detail. The gap to the full reconstruction is
                                  the backbone information carried by the latent.
    z -> zero / prior sample      destroys identity too. What survives is what
                                  the Calpha trace alone determines.

The two numbers are reported as explicit fractions of total N/C/O accuracy
rather than as RMSDs alone, because an RMSD in Angstrom cannot be read as a
share of anything.

One warning about the per-dimension ablation. Zeroing a latent dimension moves
the latent off the data manifold, so the damage it causes is an upper bound on
that dimension's contribution and not an unbiased estimate; resampling from the
dimension's own marginal keeps the latent marginally in distribution and is
reported beside it. Where the two disagree, the resample is the more
trustworthy and the gap is itself informative, so both go in the table.
"""
from __future__ import annotations

import numpy as np

from laprot.circular import angle_error, to_sincos
from laprot.constants import ATOM37_INDEX

iN, iCA, iC, iO, iCB = (ATOM37_INDEX[a] for a in ("N", "CA", "C", "O", "CB"))
NCO = [iN, iC, iO]


# --------------------------------------------------------------------------
# 1. probes on the null types
# --------------------------------------------------------------------------
def circular_probe(Z, deg, groups, n_splits: int = 5):
    """Predict an angle from the latent by regressing its sin/cos pair.

    Reported as a circular mean absolute error in degrees, which is the only
    honest error for an angle: an R^2 on raw degrees would treat the step from
    +179 to -179 as an error of 358 degrees instead of 2.

    `baseline_mae` is the error of always predicting the training set's
    circular mean. That is the comparison the number has to beat --- phi is
    sharply peaked for every residue type, so a probe that learned nothing
    still scores a deceptively small MAE.
    """
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from laprot.circular import circ_mean, from_sincos
    Z = np.asarray(Z, dtype=float)
    deg = np.asarray(deg, dtype=float)
    groups = np.asarray(groups)
    ok = np.isfinite(Z).all(1) & np.isfinite(deg)
    Z, deg, groups = Z[ok], deg[ok], groups[ok]
    if len(deg) < 40 or len(np.unique(groups)) < 2:
        return dict(n=int(len(deg)), error="too few")
    Y = to_sincos(deg)
    k = int(min(n_splits, len(np.unique(groups))))
    pred = np.zeros_like(Y)
    base = np.zeros(len(deg))
    for tr, te in GroupKFold(n_splits=k).split(Z, Y, groups):
        pred[te] = Ridge(alpha=1.0).fit(Z[tr], Y[tr]).predict(Z[te])
        base[te] = circ_mean(deg[tr])
    mae = float(np.mean(np.abs(angle_error(from_sincos(pred), deg))))
    bmae = float(np.mean(np.abs(angle_error(base, deg))))
    return dict(n=int(len(deg)), mae_deg=mae, baseline_mae_deg=bmae,
                skill=float(1.0 - mae / bmae) if bmae > 0 else np.nan)


def categorical_probe(Z, y, groups, n_splits: int = 5, seed: int = 0):
    """Balanced accuracy of a linear probe, with the majority baseline beside it."""
    from sklearn.metrics import balanced_accuracy_score
    from .probes import grouped_fit_predict, linear_probe
    Z = np.asarray(Z, dtype=float)
    y = np.asarray(y)
    groups = np.asarray(groups)
    ok = np.isfinite(Z).all(1) & np.array([str(v) not in ("", "nan") for v in y])
    Z, y, groups = Z[ok], y[ok], groups[ok]
    if len(y) < 40 or len(set(y)) < 2 or len(np.unique(groups)) < 2:
        return dict(n=int(len(y)), error="too few")
    pred, _ = grouped_fit_predict(Z, y, groups, linear_probe(seed), n_splits)
    vals, cnt = np.unique(y, return_counts=True)
    maj = np.full(len(y), vals[np.argmax(cnt)])
    return dict(n=int(len(y)),
                balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                accuracy=float(np.mean(pred == y)),
                majority_balanced_accuracy=float(balanced_accuracy_score(y, maj)),
                majority_accuracy=float(np.mean(maj == y)),
                n_classes=int(len(vals)))


def continuous_probe(Z, y, groups, n_splits: int = 5):
    """Out-of-fold R^2 of a ridge probe, with the predict-the-mean baseline."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    Z = np.asarray(Z, dtype=float)
    y = np.asarray(y, dtype=float)
    groups = np.asarray(groups)
    ok = np.isfinite(Z).all(1) & np.isfinite(y)
    Z, y, groups = Z[ok], y[ok], groups[ok]
    if len(y) < 40 or len(np.unique(groups)) < 2:
        return dict(n=int(len(y)), error="too few")
    k = int(min(n_splits, len(np.unique(groups))))
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=k).split(Z, y, groups):
        pred[te] = Ridge(alpha=1.0).fit(Z[tr], y[tr]).predict(Z[te])
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return dict(n=int(len(y)), r2=float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
                rmse=float(np.sqrt(ss_res / len(y))))


def shuffled_control(fn, Z, y, groups, n_perm: int = 10, seed: int = 0,
                     metric: str = None):
    """Rerun any probe above on permuted labels, `n_perm` times.

    The permutation is applied to the labels and the ENTIRE grouped-CV fit is
    repeated, not just the scoring. Permuting once and reusing a fitted model
    would leave the chain-level class frequencies intact and the control would
    come out optimistically high.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    outs = []
    for _ in range(n_perm):
        outs.append(fn(Z, y[rng.permutation(len(y))], groups))
    keys = [k for k in outs[0] if isinstance(outs[0].get(k), float)]
    if metric:
        keys = [metric] if metric in keys else keys
    return {f"{k}_mean": float(np.nanmean([o.get(k, np.nan) for o in outs]))
            for k in keys} | {
        f"{k}_sd": float(np.nanstd([o.get(k, np.nan) for o in outs])) for k in keys
    } | dict(n_perm=n_perm)


# --------------------------------------------------------------------------
# 2. ablation scoring
# --------------------------------------------------------------------------
def backbone_accuracy(dec_coords, nat_coords, mask, i: int) -> dict:
    """N/C/O RMSD and Cbeta deviation at one residue, under an ablated latent.

    Deliberately NOT routed through `metrics.backbone_displacement`: that one
    asserts Calpha is unmoved, which is right for a steering edit but wrong
    here, because a zeroed or resampled latent is not an edit and the
    assertion would fire on a legitimate ablation. Calpha is still copied by
    the decoder, so the quantity measured is the same; only the tripwire is
    absent, and `ca_shift` is returned so it can be checked by the caller.
    """
    present = mask[i, NCO]
    sel = [k for k, p in zip(NCO, present) if p]
    nco = (float(np.sqrt(((dec_coords[i, sel] - nat_coords[i, sel]) ** 2)
                         .sum(-1).mean()))) if sel else np.nan
    cb = (float(np.linalg.norm(dec_coords[i, iCB] - nat_coords[i, iCB]))
          if mask[i, iCB] else np.nan)
    per = {}
    for name, k in zip(("N", "C", "O"), NCO):
        per[f"dev_{name}"] = (float(np.linalg.norm(dec_coords[i, k] - nat_coords[i, k]))
                              if mask[i, k] else np.nan)
    return dict(bb_rmsd_NCO=nco, cb_dev=cb,
                ca_shift=float(np.linalg.norm(dec_coords[i, iCA] - nat_coords[i, iCA])),
                **per)


def share(full: float, ablated: float, floor: float) -> float:
    """Fraction of an accuracy attributable to the latent rather than the Calpha trace.

    `full` is the error with the real latent, `ablated` with the latent
    replaced, and `floor` with the latent destroyed entirely. The share is

        (ablated - full) / (floor - full)

    so 1.0 means the ablation cost everything the latent was contributing and
    0.0 means it cost nothing. Returns NaN where the denominator is not
    positive, which happens when destroying the latent does not hurt at all ---
    that is a real finding about the residue and must not be papered over with
    a zero.
    """
    den = floor - full
    if not np.isfinite(den) or den <= 1e-9:
        return np.nan
    return float((ablated - full) / den)


def class_conditional_means(Z, types) -> dict:
    """Per-residue-type mean latent. Ablation (a): keeps identity, drops detail."""
    Z = np.asarray(Z, dtype=float)
    types = np.asarray(types)
    out = {}
    for aa in np.unique(types):
        m = (types == aa) & np.isfinite(Z).all(1)
        if m.sum() >= 2:
            out[str(aa)] = Z[m].mean(0)
    return out


def marginal_resampler(Z, seed: int = 0):
    """Draw a dimension's value from its own empirical marginal.

    Used for the in-distribution variant of the per-dimension ablation.
    Resampling the marginal keeps each dimension's one-dimensional
    distribution exactly right while destroying its correlation with the other
    seven, which is the quantity the ablation is supposed to remove; zeroing
    instead moves the latent to a point the encoder may never produce.
    """
    Z = np.asarray(Z, dtype=float)
    cols = [Z[np.isfinite(Z[:, k]), k] for k in range(Z.shape[1])]
    rng = np.random.default_rng(seed)

    def draw(k: int, n: int = 1):
        c = cols[k]
        return rng.choice(c, size=n) if len(c) else np.zeros(n)
    return draw


__all__ = ["circular_probe", "categorical_probe", "continuous_probe",
           "shuffled_control", "backbone_accuracy", "share",
           "class_conditional_means", "marginal_resampler"]
