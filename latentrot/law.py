"""T10: the steerability law.

Part A left three observations that look unrelated. Steering into a dominant
rotamer is easy and out of one is hard. VAL loses its identity under steering
(joint success 0.515) while MET keeps it (0.948), although VAL has fewer chi
angles and ought to be the easier case. And identity survives leucine edits on
a margin of about 16.5 logits.

The claim here is that all three are one quantity seen from different sides. An
edit must travel far enough along the direction to cross from one rotamer well
to the next --- call that dose `alpha_reach` --- and it breaks identity once it
has eroded the decoder's own identity margin to zero, at

    alpha_break = margin_native / |d(margin)/d(alpha)|

A transition is steerable exactly when `alpha_reach < alpha_break`. Nothing in
that depends on chi count, which is why it can explain a case that chi count
gets backwards.

Two measurement choices decide whether the law means anything:

* **The margin is the decoder's own, not a probe's.** Atom selection is gated
  by `argmax(logit_linear(trunk))` inside the decoder
  (`decoder.py:164,186-190`). A probe fitted on latents measures how separable
  identity is; the decoder's head measures what actually chooses the atom set.
  Only the second can predict an identity break, so `margin` reads the head.

* **The gradient is not assumed constant in alpha.** The trunk is a
  transformer, so the margin is not linear in alpha and a derivative taken at
  the origin can understate how fast identity collapses further out.
  `margin_profile` reports it at alpha = 0 and at the operating dose and the
  law uses the larger magnitude, which makes `alpha_break_pred` a lower bound
  rather than an optimistic estimate --- the direction of error that cannot
  manufacture a false success.

`margin_gradient` differentiates through the trunk by autograd with the
parameters frozen; `margin_gradient_fd` recomputes it by central differences
with a step-size convergence check. The two agreeing is what establishes that
the autograd path is differentiating the quantity intended, which matters
because the margin is a max over nineteen competitors and is therefore only
piecewise smooth.
"""
from __future__ import annotations

import numpy as np
import torch

from laprot.constants import AA3, AA_INDEX


# --------------------------------------------------------------------------
# 1. the decoder's own identity margin
# --------------------------------------------------------------------------
def _decoder_logits(model, zt, ca):
    """seq_logits for a (B, L, 8) torch latent. Grad flows if `zt` requires it."""
    B, L = zt.shape[0], zt.shape[1]
    mask = torch.ones(B, L, dtype=torch.bool, device=zt.device)
    cat = ca.expand(B, L, 3).contiguous()
    return model.model.decoder({"z_latent": zt, "ca_coors_nm": cat,
                                "residue_mask": mask, "mask": mask})["seq_logits"]


def margin(model, z, ca_nm, i: int, native_aa: str) -> dict:
    """Native-type logit minus best competitor at residue i, from the decoder.

    Positive means the decoder emits the native type, so the atom mask is the
    native one. The size is how much logit budget an edit can consume before
    the atom set changes under it.
    """
    with torch.no_grad():
        zt = torch.as_tensor(np.asarray(z)[None], dtype=torch.float32,
                             device=model.device)
        ca = torch.as_tensor(np.asarray(ca_nm), dtype=torch.float32,
                             device=model.device)
        lg = _decoder_logits(model, zt, ca)[0, i].cpu().numpy()
    k = AA_INDEX[native_aa]
    other = lg.copy()
    other[k] = -np.inf
    j = int(np.argmax(other))
    return dict(margin_native=float(lg[k] - other[j]),
                native_logit=float(lg[k]),
                best_competitor=AA3[j],
                best_competitor_logit=float(other[j]))


def margin_gradient(model, z, ca_nm, i: int, native_aa: str,
                    direction, scale: float, alpha: float = 0.0) -> dict:
    """d(margin)/d(alpha) by autograd, at `alpha` along `direction`.

    The competitor is chosen at the evaluation point and held fixed for the
    derivative. That is what makes the quantity well defined: the margin is a
    max over nineteen competitors, so differentiating "the margin" without
    pinning the branch would differentiate across a kink wherever the best
    competitor changes with alpha.
    """
    d = np.asarray(direction, dtype=float) * float(scale)
    z0 = np.asarray(z, dtype=float).copy()
    z0[i] = z0[i] + float(alpha) * d

    base = torch.as_tensor(z0[None], dtype=torch.float32, device=model.device)
    step = torch.as_tensor(d, dtype=torch.float32, device=model.device)
    al = torch.zeros((), dtype=torch.float32, device=model.device,
                     requires_grad=True)
    bump = torch.zeros_like(base)
    onehot = torch.zeros(base.shape[1], dtype=torch.float32, device=model.device)
    onehot[i] = 1.0
    zt = base + al * onehot[None, :, None] * step[None, None, :]
    ca = torch.as_tensor(np.asarray(ca_nm), dtype=torch.float32,
                         device=model.device)

    with torch.enable_grad():
        lg = _decoder_logits(model, zt, ca)[0, i]
        k = AA_INDEX[native_aa]
        o = lg.detach().clone()
        o[k] = -float("inf")
        j = int(torch.argmax(o))
        m = lg[k] - lg[j]
        g, = torch.autograd.grad(m, al)
    return dict(alpha=float(alpha), margin=float(m.detach()),
                margin_gradient=float(g.detach()),
                competitor=AA3[j], method="autograd")


def margin_gradient_fd(model, z, ca_nm, i: int, native_aa: str,
                       direction, scale: float, alpha: float = 0.0,
                       steps=(0.2, 0.1, 0.05, 0.025)) -> dict:
    """Central differences with a step-size convergence check.

    Returns the estimate at the smallest step whose value has stopped moving by
    more than 1%, plus the whole ladder, so a non-converging case is visible
    rather than averaged away. The competitor branch is pinned at the
    evaluation point for the same reason as in the autograd path.
    """
    d = np.asarray(direction, dtype=float) * float(scale)
    z0 = np.asarray(z, dtype=float).copy()
    z0[i] = z0[i] + float(alpha) * d
    base = margin(model, z0, ca_nm, i, native_aa)
    k = AA_INDEX[base["best_competitor"]]
    kn = AA_INDEX[native_aa]

    def m_at(h):
        zz = np.repeat(z0[None], 2, axis=0)
        zz[0, i] = z0[i] + h * d
        zz[1, i] = z0[i] - h * d
        with torch.no_grad():
            zt = torch.as_tensor(zz, dtype=torch.float32, device=model.device)
            ca = torch.as_tensor(np.asarray(ca_nm), dtype=torch.float32,
                                 device=model.device)
            lg = _decoder_logits(model, zt, ca)[:, i].cpu().numpy()
        return lg[:, kn] - lg[:, k]

    ladder = []
    for h in steps:
        p, mm = m_at(h)
        ladder.append(dict(h=float(h), estimate=float((p - mm) / (2 * h))))
    est = ladder[-1]["estimate"]
    for a, b in zip(ladder, ladder[1:]):
        if abs(b["estimate"] - a["estimate"]) <= 0.01 * max(abs(b["estimate"]), 1e-9):
            est = b["estimate"]
            break
    return dict(alpha=float(alpha), margin=base["margin_native"],
                margin_gradient=float(est), competitor=base["best_competitor"],
                ladder=ladder, method="central-difference",
                converged=bool(len(ladder) > 1 and
                               abs(ladder[-1]["estimate"] - ladder[-2]["estimate"])
                               <= 0.05 * max(abs(ladder[-1]["estimate"]), 1e-9)))


def margin_secant(model, z, ca_nm, i: int, native_aa: str, direction,
                  scale: float, ref_alpha: float) -> dict:
    """Average slope of the margin over [0, ref_alpha]: the secant, not a tangent.

    This exists because the tangent at the origin is the wrong thing to
    extrapolate with, and by a large factor rather than a subtle one. Measured
    on leucine along the fitted mt->tp direction, |d(margin)/d(alpha)| at
    alpha = 0 is 0.08-0.65 logits per unit dose while at the operating dose it
    is 1.7-6.1 --- an order of magnitude and sometimes two. The margin is
    nearly flat near the native latent and then collapses, which is what a
    transformer trunk with a saturating readout would do, and it means a linear
    extrapolation from the origin overestimates the break dose roughly
    thirtyfold.

    The secant is the slope a straight-line extrapolation should actually use,
    and it needs only two forward passes rather than a gradient, so it is also
    cheaper than the tangent it replaces. The competitor at `ref_alpha` is
    reported because it is frequently not the competitor at the origin: the
    type that eventually captures the residue is usually not the runner-up
    while the edit is still small.
    """
    d = np.asarray(direction, dtype=float) * float(scale)
    z1 = np.asarray(z, dtype=float).copy()
    m0 = margin(model, z, ca_nm, i, native_aa)
    z1[i] = z1[i] + float(ref_alpha) * d
    m1 = margin(model, z1, ca_nm, i, native_aa)
    slope = (m1["margin_native"] - m0["margin_native"]) / float(ref_alpha)
    return dict(ref_alpha=float(ref_alpha),
                margin_at_zero=m0["margin_native"],
                margin_at_ref=m1["margin_native"],
                margin_gradient=float(slope),
                competitor_at_zero=m0["best_competitor"],
                competitor_at_ref=m1["best_competitor"],
                competitor_changed=bool(m0["best_competitor"]
                                        != m1["best_competitor"]),
                method="secant")


def margin_profile(model, z, ca_nm, i: int, native_aa: str, direction,
                   scale: float, operating_alpha: float,
                   ref_alpha: float | None = None) -> dict:
    """Three slope estimates of the same margin, and the conservative choice.

    `at_zero`       tangent at the native latent. Reported because the plan
                    asks for it and because its failure is the finding: it is
                    the estimate a reader would assume was used.
    `at_operating`  tangent at the dose the edit actually lands on.
    `secant`        average slope over [0, ref_alpha]. This is the estimator
                    the law uses, for the reason given in `margin_secant`.

    `ref_alpha` defaults to `operating_alpha`, but the out-of-sample test
    passes a dose FIXED on the calibration type instead, so that a prediction
    for a new residue type never reads anything off that type's own sweep.
    Without that the "prediction" would be partly a measurement.

    `margin_gradient_conservative` is the largest magnitude of the three, which
    makes the predicted break dose a lower bound --- the direction of error
    that cannot manufacture a false success.
    """
    ref = float(operating_alpha if ref_alpha is None else ref_alpha)
    g0 = margin_gradient(model, z, ca_nm, i, native_aa, direction, scale, 0.0)
    g1 = margin_gradient(model, z, ca_nm, i, native_aa, direction, scale,
                         operating_alpha)
    sec = margin_secant(model, z, ca_nm, i, native_aa, direction, scale, ref)
    mags = [abs(g0["margin_gradient"]), abs(g1["margin_gradient"]),
            abs(sec["margin_gradient"])]
    return dict(at_zero=g0, at_operating=g1, secant=sec,
                margin_gradient_conservative=float(max(mags)),
                nonlinearity_ratio=(abs(g1["margin_gradient"])
                                    / abs(g0["margin_gradient"])
                                    if abs(g0["margin_gradient"]) > 1e-12 else np.nan),
                secant_over_tangent=(abs(sec["margin_gradient"])
                                     / abs(g0["margin_gradient"])
                                     if abs(g0["margin_gradient"]) > 1e-12 else np.nan),
                competitor_changed=bool(g0["competitor"] != g1["competitor"]))


# --------------------------------------------------------------------------
# 2. the two doses
# --------------------------------------------------------------------------
def alpha_break(margin_native: float, grad: float) -> float:
    """Dose at which the identity margin reaches zero, by linear extrapolation.

    Returns +inf where the gradient has the sign that *increases* the margin:
    such an edit never breaks identity by this mechanism, which is a real
    outcome and not a missing value.
    """
    if not np.isfinite(grad) or abs(grad) < 1e-12:
        return np.inf
    if grad >= 0:
        return np.inf
    return float(margin_native / abs(grad))


def alpha_reach(Z, labels, src: str, dst: str, direction, scale: float) -> dict:
    """Dose needed to travel from the source well's mean to the target well's.

    Projected onto the direction and divided by the step scale, so it is in the
    same alpha units as `alpha_break` and the two can be compared as numbers on
    one axis.

    `alpha_reach_half` reaches the midpoint between the class means, which is
    where a nearest-well assignment flips; it is reported alongside because a
    class label changes at the boundary, not at the far mean.
    """
    Z = np.asarray(Z, dtype=float)
    labels = np.asarray(labels)
    d = np.asarray(direction, dtype=float)
    a, b = Z[labels == src], Z[labels == dst]
    if len(a) < 2 or len(b) < 2:
        return dict(error="too few", n_src=int(len(a)), n_dst=int(len(b)),
                    alpha_reach=np.nan, alpha_reach_half=np.nan)
    pa, pb = a @ d, b @ d
    gap = float(pb.mean() - pa.mean())
    return dict(
        n_src=int(len(a)), n_dst=int(len(b)), gap_raw=gap,
        alpha_reach=float(abs(gap) / scale),
        alpha_reach_half=float(abs(gap) / (2 * scale)),
        src_std_along=float(pa.std()), dst_std_along=float(pb.std()),
        separation_in_sd=float(abs(gap) / max(pa.std(), 1e-12)),
    )


def law(reach: float, brk: float) -> dict:
    """The law itself: steerable iff alpha_reach < alpha_break."""
    ok = bool(np.isfinite(reach) and reach < brk)
    return dict(alpha_reach=float(reach), alpha_break_pred=float(brk),
                headroom=(float(brk - reach) if np.isfinite(brk) else np.inf),
                ratio=(float(reach / brk) if np.isfinite(brk) and brk > 0 else 0.0),
                predicted_steerable=ok)


# --------------------------------------------------------------------------
# 3. calibration and out-of-sample scoring
# --------------------------------------------------------------------------
def _spearman(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return np.nan
    ra = np.argsort(np.argsort(a[ok])).astype(float)
    rb = np.argsort(np.argsort(b[ok])).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def calibrate(rows, x_key: str = "alpha_break_pred",
              y_key: str = "alpha_break_obs") -> dict:
    """Fit observed break dose on predicted, on the calibration subset only.

    Deliberately a two-parameter fit and nothing richer: the deliverable is an
    out-of-sample prediction, and a flexible calibration would make "calibrated
    on LEU alone" a weaker statement than it sounds.
    """
    pts = [(r[x_key], r[y_key]) for r in rows
           if np.isfinite(r.get(x_key, np.nan)) and np.isfinite(r.get(y_key, np.nan))]
    if len(pts) < 3:
        return dict(n=len(pts), error="too few finite points")
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    A = np.stack([x, np.ones_like(x)], 1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return dict(n=len(pts), slope=float(coef[0]), intercept=float(coef[1]),
                r2=float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
                spearman=_spearman(x, y),
                rmse=float(np.sqrt(ss_res / len(pts))))


def apply_calibration(cal: dict, x) -> np.ndarray:
    return cal["slope"] * np.asarray(x, dtype=float) + cal["intercept"]


def score(rows, x_key: str = "alpha_break_pred",
          y_key: str = "alpha_break_obs", cal: dict | None = None) -> dict:
    """Predicted against observed, out of sample.

    `r2_about_identity` is the number that matters for an out-of-sample claim:
    it scores the prediction against the 1:1 line after the calibration fitted
    *elsewhere*, not against a line refitted here, so it cannot be rescued by
    refitting on the test set. A plain within-set R^2 is reported beside it only
    so the gap between the two is visible.
    """
    pts = [(r[x_key], r[y_key]) for r in rows
           if np.isfinite(r.get(x_key, np.nan)) and np.isfinite(r.get(y_key, np.nan))]
    if len(pts) < 2:
        return dict(n=len(pts), error="too few finite points")
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    xp = apply_calibration(cal, x) if cal and "slope" in cal else x
    ss_res = float(((y - xp) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return dict(n=len(pts),
                r2_about_identity=float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
                rmse=float(np.sqrt(ss_res / len(pts))),
                spearman=_spearman(x, y),
                calibrated=bool(cal and "slope" in cal))


def observed_break(df, alpha_col: str = "alpha", kept_col: str = "identity_kept",
                   frac: float = 0.5) -> float:
    """Smallest positive dose at which identity retention falls below `frac`.

    Interpolated between the bracketing doses rather than snapped to a grid
    point. The alpha grid is geometric, so snapping would quantise the observed
    break dose much more coarsely than the predicted one and the resulting
    staircase would show up as scatter the law gets blamed for.

    Returns +inf when retention never falls below `frac` on the grid --- which
    is the finding for a type whose identity holds throughout, not a failure.
    """
    d = df[df[alpha_col] > 0]
    if not len(d):
        return np.nan
    g = d.groupby(alpha_col)[kept_col].mean().sort_index()
    if g.empty:
        return np.nan
    if g.iloc[0] < frac:
        return float(g.index[0])
    below = g[g < frac]
    if below.empty:
        return np.inf
    a1 = float(below.index[0])
    prev = g[g.index < a1]
    if prev.empty:
        return a1
    a0, y0, y1 = float(prev.index[-1]), float(prev.iloc[-1]), float(below.iloc[0])
    if y0 == y1:
        return a1
    return float(a0 + (y0 - frac) * (a1 - a0) / (y0 - y1))


def observed_reach(df, alpha_col: str = "alpha",
                   reached_col: str = "reached_target", frac: float = 0.5) -> float:
    """Smallest positive dose at which the target class is reached `frac` of the time.

    The mirror of `observed_break`, and interpolated the same way, so that the
    law's two predicted doses each have an observed counterpart measured on the
    same footing.
    """
    d = df[df[alpha_col] > 0]
    if not len(d):
        return np.nan
    g = d.groupby(alpha_col)[reached_col].mean().sort_index()
    if g.empty:
        return np.nan
    above = g[g >= frac]
    if above.empty:
        return np.inf
    a1 = float(above.index[0])
    prev = g[g.index < a1]
    if prev.empty:
        return a1
    a0, y0, y1 = float(prev.index[-1]), float(prev.iloc[-1]), float(above.iloc[0])
    if y1 == y0:
        return a1
    return float(a0 + (frac - y0) * (a1 - a0) / (y1 - y0))


__all__ = ["margin", "margin_gradient", "margin_gradient_fd", "margin_secant",
           "margin_profile",
           "alpha_break", "alpha_reach", "law", "calibrate",
           "apply_calibration", "score", "observed_break", "observed_reach"]
