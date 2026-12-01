"""Uniformly random rotations.

Four scripts rotate structures to "random orientations" and then average over
them: equivariance.py measures the drift that gives section 1 its 87%, irreps.py
appeals to Schur's lemma, which holds for the average over the GROUP, and
pose_cost.py and redundancy.py build the pose covariance from the spread across
orientations. All of it assumes the orientations are uniform.

The obvious implementation is not. Taking QR of a Gaussian matrix and fixing
the determinant with a global sign flip,

    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))                  # WRONG

produces proper rotations, but not uniform ones: LAPACK leaves the signs of R's
diagonal arbitrary, so Q is a Haar sample post-multiplied by a sample-dependent
sign pattern. The result is biased toward large rotation angles -- mean angle
2.518 rad against Haar's pi/2 + 2/pi = 2.207, which a KS test against the Haar
angle density (1 - cos t)/pi rejects outright (D = 0.22). Fixing the sign
convention first, and then correcting the determinant by flipping ONE column,
gives Haar on SO(3) (D = 0.002, p = 0.98); see scripts/selftest.py, which
checks this rather than trusting the derivation.
"""
from __future__ import annotations

import numpy as np


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """A single uniformly distributed rotation matrix (Haar on SO(3))."""
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))          # -> Haar on O(3)
    if np.linalg.det(q) < 0:
        q = q.copy()
        q[:, 0] = -q[:, 0]               # -> Haar on SO(3)
    return q


def rodrigues(u: np.ndarray, theta: float) -> np.ndarray:
    """Rotation by `theta` radians about the axis `u` (need not be normalised)."""
    u = np.asarray(u, dtype=float)
    u = u / np.linalg.norm(u)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)
