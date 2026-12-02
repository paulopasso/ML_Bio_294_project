"""Render the two Part B figures from the tables knob_tables.py wrote."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from laprot import figures  # noqa: E402

RES, FIG = Path("results"), Path("figures")

arms = pd.read_csv(RES / "knob_frame_arms.csv")
multi = pd.read_csv(RES / "knob_frame_multi.csv")
print(figures.frame_steering(arms, FIG / "frame_steering.png"))
print(figures.multi_edit(multi, FIG / "multi_edit.png"))
