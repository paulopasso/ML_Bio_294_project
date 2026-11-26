"""Local-frame canonicalisation of the latent.

`z` is an approximately equivariant code: it stores geometry in whatever global
frame the structure happens to be in (rotating a protein moves z by ~87% of its
norm, and no linear subspace of z is rotation-invariant). A rotation-invariant
target such as chi1 therefore cannot be a linear function of raw z.

The fix is to remove the arbitrary frame before reading: re-encode the protein
rotated so that the residue of interest has the identity backbone frame, and
take that residue's latent. This costs one forward pass per residue, and it
turns the code linear -- a plain logistic regression on canonicalised z beats
gradient boosting on raw z.
"""
from __future__ import annotations

import numpy as np

from .constants import ATOM37_INDEX


def backbone_frame(N: np.ndarray, CA: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Right-handed orthonormal frame from one residue's N, CA, C (rows = axes)."""
    e1 = C - CA
    e1 = e1 / np.linalg.norm(e1)
    v = N - CA
    v = v - v.dot(e1) * e1
    e2 = v / np.linalg.norm(v)
    return np.stack([e1, e2, np.cross(e1, e2)])


def canonical_latents(ae, coords, mask, aatype, resseq, residues) -> np.ndarray:
    """Latents of `residues`, each read in its own backbone frame.

    Returns (len(residues), 8). One encoder pass per residue, so pass only the
    residues you need.
    """
    iN, iCA, iC = (ATOM37_INDEX[a] for a in ("N", "CA", "C"))
    out = np.full((len(residues), 8), np.nan)
    for j, i in enumerate(residues):
        if not (mask[i, iN] and mask[i, iCA] and mask[i, iC]):
            continue
        R = backbone_frame(coords[i, iN], coords[i, iCA], coords[i, iC])
        rotated = (coords - coords[i, iCA]) @ R.T
        out[j] = ae.encode(rotated, mask, aatype, resseq)["mean"][i]
    return out
