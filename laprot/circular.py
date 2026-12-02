"""Circular statistics for angular features.

Torsion angles live on a circle, so the arithmetic mean of omega values near
+/-180 is meaningless. Anything that averages, regresses or scores an angle
must go through these.
"""
from __future__ import annotations

import numpy as np


def to_sincos(deg: np.ndarray) -> np.ndarray:
    """Angles in degrees -> (..., 2) unit vectors. The right regression target."""
    r = np.radians(np.asarray(deg, dtype=float))
    return np.stack([np.sin(r), np.cos(r)], axis=-1)


def from_sincos(sc: np.ndarray) -> np.ndarray:
    """(..., 2) vectors -> angle in degrees in (-180, 180]. Need not be normalised."""
    sc = np.asarray(sc, dtype=float)
    return np.degrees(np.arctan2(sc[..., 0], sc[..., 1]))


def circ_mean(deg, axis=None) -> np.ndarray:
    """Circular mean in degrees, ignoring NaN."""
    r = np.radians(np.asarray(deg, dtype=float))
    s, c = np.nansum(np.sin(r), axis=axis), np.nansum(np.cos(r), axis=axis)
    return np.degrees(np.arctan2(s, c))


def circ_std(deg, axis=None) -> np.ndarray:
    """Circular standard deviation in degrees (sqrt(-2 ln R)), ignoring NaN."""
    r = np.radians(np.asarray(deg, dtype=float))
    n = np.sum(~np.isnan(r), axis=axis)
    s, c = np.nansum(np.sin(r), axis=axis), np.nansum(np.cos(r), axis=axis)
    R = np.sqrt(s ** 2 + c ** 2) / np.maximum(n, 1)
    return np.degrees(np.sqrt(-2.0 * np.log(np.clip(R, 1e-12, 1.0))))


def angle_error(pred_deg, true_deg, period: float = 360.0) -> np.ndarray:
    """Signed wrapped difference in degrees, in (-period/2, period/2].

    Use period=180 for pi-periodic chi angles (ASP chi2, GLU chi3, PHE/TYR chi2).
    """
    d = np.asarray(pred_deg, dtype=float) - np.asarray(true_deg, dtype=float)
    return (d + period / 2) % period - period / 2


def mae(pred_deg, true_deg, period: float = 360.0) -> float:
    """Mean absolute angular error in degrees, ignoring NaN."""
    return float(np.nanmean(np.abs(angle_error(pred_deg, true_deg, period))))


def best_constant_mae(deg, period: float = 360.0,
                      step: float = 0.5) -> tuple[float, float]:
    """The best constant predictor under MAE, by grid search. Returns (angle, MAE).

    THE CIRCULAR MEAN IS THE WRONG BASELINE FOR MAE. It minimises squared
    chordal error (the sin/cos least-squares target the probes are fitted on),
    not mean absolute wrapped error -- the circular analogue of the fact that
    the arithmetic mean minimises MSE while the median minimises MAE. On a
    skewed, multimodal distribution like chi1 the two differ by several
    degrees, and the circular mean is always the LOOSER bar.

    Any probe scored in MAE has to be compared against this, otherwise the
    "trivial baseline" it beats is not the trivial baseline.
    """
    a = np.asarray(deg, dtype=float)
    a = a[~np.isnan(a)]
    grid = np.arange(-period / 2, period / 2, step)
    err = np.array([np.abs(angle_error(g, a, period)).mean() for g in grid])
    k = int(err.argmin())
    return float(grid[k]), float(err[k])
