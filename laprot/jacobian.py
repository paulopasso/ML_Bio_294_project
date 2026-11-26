"""What does each latent direction physically DO?

At d=8 the decoder Jacobian J = d(coords)/d(z_i) is small enough to compute
exactly, and it answers the mechanistic question directly: moving along a
latent direction displaces these atoms by this much. Two things fall out:

  * a **non-arbitrary basis**. The latent is unidentified up to rotation under
    an isotropic prior (see scripts/audit.py), so per-dimension claims in the
    raw basis are not well posed. The eigenbasis of the pullback metric
    M = J^T J is defined by the decoder instead of the prior, so it is a basis
    the model actually distinguishes.
  * the decoder's **receptive field**: how far along the chain one residue's
    latent reaches.

Computed by central differences through the batched decoder, which is exact
enough here and avoids autograd plumbing through the vendored model.
"""
from __future__ import annotations

import numpy as np

from .constants import ATOM37_INDEX

BACKBONE = [ATOM37_INDEX[a] for a in ("N", "CA", "C", "O")]
SIDECHAIN = [k for k in range(37) if k not in BACKBONE]


def latent_jacobian(ae, z, ca_nm, i, eps: float = 1e-2) -> np.ndarray:
    """d(all coords)/d(z_i), shape (L, 37, 3, 8), in Angstrom per latent unit."""
    L = z.shape[0]
    batch = np.repeat(z[None], 16, axis=0)
    for k in range(8):
        batch[2 * k, i, k] += eps
        batch[2 * k + 1, i, k] -= eps
    out = ae.decode(batch, ca_nm)["coords_ang"]
    return np.stack([(out[2 * k] - out[2 * k + 1]) / (2 * eps) for k in range(8)], axis=-1)


def pullback_metric(J, i, atom_mask) -> np.ndarray:
    """M = J^T J restricted to residue i's own real atoms (8x8)."""
    A = J[i][atom_mask[i]]                      # (n_atoms, 3, 8)
    A = A.reshape(-1, 8)
    return A.T @ A


def backbone_fraction(J, i, atom_mask, v) -> float:
    """Of the displacement caused by direction v at residue i, how much is backbone?"""
    d = J[i] @ v                                # (37, 3)
    bb = [k for k in BACKBONE if atom_mask[i, k]]
    sc = [k for k in SIDECHAIN if atom_mask[i, k]]
    nb = float((d[bb] ** 2).sum()) if bb else 0.0
    ns = float((d[sc] ** 2).sum()) if sc else 0.0
    return nb / (nb + ns) if (nb + ns) > 0 else np.nan


def reach(J, i, atom_mask) -> np.ndarray:
    """Displacement magnitude at each residue per unit latent change at residue i."""
    w = np.linalg.norm(J, axis=(2, 3))          # (L, 37) Frobenius over (3,8)
    w = np.where(atom_mask, w, 0.0)
    return np.sqrt((w ** 2).sum(1))


def encoder_reach(ae, coords, mask, aatype, resseq, j, eps: float = 0.5,
                  seed: int = 0) -> np.ndarray:
    """How much does perturbing residue j's side chain change every z?

    The decoder's receptive field says how far a latent WRITES. This says how
    far the encoder READS: displace residue j's side-chain atoms by `eps`
    Angstrom and measure |dz| at every residue. Returns (L,).
    """
    rng = np.random.default_rng(seed)
    base = ae.encode(coords, mask, aatype, resseq)["mean"]
    moved = coords.copy()
    sc = [k for k in SIDECHAIN if mask[j, k]]
    if not sc:
        return np.full(len(coords), np.nan)
    d = rng.normal(size=3)
    moved[j, sc] += eps * d / np.linalg.norm(d)
    return np.linalg.norm(ae.encode(moved, mask, aatype, resseq)["mean"] - base, axis=1)
