"""Which atom37 slots each residue type actually has.

Pinned from the vendored `openfold.np.residue_constants.RESTYPE_ATOM37_MASK`,
which is the same table La-Proteina's decoder uses to build its output atom
mask -- so this is the set of atoms the decoder's parameterisation can even
represent. `scripts/ae2_selftest.py` checks the copy still equals the vendored
original.

It matters because atom37 slot 36 is OXT, the C-terminal oxygen. A real
structure has one; no residue TYPE has one, so the decoder never predicts it.
Scoring it put ~99% of the pooled squared deviation into one residue per
protein (AE1 measured 0.81 A pooled against a 0.060 A median), and training
on it asks the model to place an atom it has no parameter for.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

RESTYPE_ATOM37_MASK = np.load(Path(__file__).with_name("restype_atom37_mask.npy"))
assert RESTYPE_ATOM37_MASK.shape == (21, 37) and RESTYPE_ATOM37_MASK.dtype == bool
assert not RESTYPE_ATOM37_MASK[:, 36].any(), "slot 36 is OXT and belongs to no type"
