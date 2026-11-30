"""Part B: move a residue's chi1 rotamer by editing its latent.

The edit is done in the residue's own backbone frame, because the code is
frame-entangled (see laprot.canonical): a direction fitted in one global
orientation does not mean the same thing in another.

What makes this clean is the decoder's contract -- it consumes (z, Ca) and
nothing else, and passes Ca through exactly (verified to 1.2e-6 A). So holding
the backbone fixed while editing the latent is exact by construction, and any
change in the decoded structure is attributable to the edit.
"""
from __future__ import annotations

import numpy as np

from .constants import ATOM37_INDEX

BACKBONE = [ATOM37_INDEX[a] for a in ("N", "CA", "C", "O")]
CLASH_CUTOFF = 2.5   # heavy-atom contact distance counted as a serious clash


def state_direction(Z: np.ndarray, states: np.ndarray, src: str, dst: str):
    """Unit direction from the source rotamer cloud to the target one.

    Difference of class means: robust at the sample sizes available per
    residue type, and it is the edit we actually want (move toward where the
    target state lives) rather than a decision boundary normal.
    """
    a, b = Z[states == src], Z[states == dst]
    d = b.mean(0) - a.mean(0)
    n = np.linalg.norm(d)
    if n == 0:
        return None, 0.0
    d = d / n
    # dose unit: spread of the source cloud along the direction
    return d, float(np.std(a @ d))


def clash_count(coords, atom_mask, i, cutoff: float = CLASH_CUTOFF) -> int:
    """Heavy-atom contacts between residue i's side chain and non-adjacent residues."""
    side = [k for k in range(37) if k not in BACKBONE and atom_mask[i, k]]
    if not side:
        return 0
    others = np.ones(len(coords), dtype=bool)
    others[max(0, i - 1): i + 2] = False
    om = atom_mask & others[:, None]
    if not om.any():
        return 0
    d = np.linalg.norm(coords[i, side][:, None, :] - coords[om][None, :, :], axis=-1)
    return int((d < cutoff).sum())


def backbone_shift(coords_a, coords_b, i) -> float:
    """How far residue i's N/C/O moved. Should stay ~0: we want side-chain-only edits."""
    return float(np.linalg.norm(coords_a[i, BACKBONE] - coords_b[i, BACKBONE], axis=-1).mean())
