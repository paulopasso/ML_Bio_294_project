"""Row selection for categorical targets.

One line of this used to be a silent bug, and it is worth a module of its own.
Several of our label columns use the empty string for "undefined" -- ALA and
GLY have no chi1, so `features.rotamer_state` gives them `""` rather than a
rotamer. Every probe therefore has to drop those rows, or `""` becomes a
fourth, trivially predictable class.

The original guard was `if df[target].dtype == object`, which was true under
pandas 2 and is FALSE under pandas 3, where string columns carry the dedicated
`str` dtype. The guard silently stopped firing, and the rotamer probes in
`scripts/burial_control.py` were quietly scored as a 4-class problem with 15%
of the rows labelled `""`. Both the baseline and `z` were inflated by it,
because residue identity predicts that class perfectly.

So the test is written once, here, in terms of what the column *is* rather than
which dtype object pandas happens to use this release.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def is_categorical(s: pd.Series) -> bool:
    """Does this column hold string/categorical labels (as opposed to numbers)?"""
    return bool(pd.api.types.is_string_dtype(s)
                or isinstance(s.dtype, pd.CategoricalDtype)
                or s.dtype == object)


def defined(s: pd.Series) -> np.ndarray:
    """Boolean mask of rows whose label is usable: not NaN and not `""`."""
    keep = s.notna().to_numpy().copy()
    if is_categorical(s):
        keep &= (s.astype(str) != "").to_numpy()
    return keep
