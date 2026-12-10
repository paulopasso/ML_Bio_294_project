"""Loader for the local-frame offset prior (scripts/ae2_offset_stats.py)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

PATH = Path(__file__).with_name("offset_stats.npz")


def load_offset_stats() -> tuple[np.ndarray, np.ndarray]:
    """-> (mean (21, 37, 3) nm, std (21, 37) nm), both in the Ca-trace frame."""
    if not PATH.exists():
        raise FileNotFoundError(
            f"{PATH} missing; run `python scripts/ae2_offset_stats.py` first")
    z = np.load(PATH)
    return z["mean"], z["std"]
