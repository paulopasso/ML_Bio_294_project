"""Attach DSSP secondary structure and relative SASA to the paired table.

Needed for the one alternative explanation that shuffling the frame cannot
rule out: that R helps the raw target because it acts as a PROXY for
secondary structure or burial, rather than because it is the frame. Shuffling
R destroys a proxy just as thoroughly as it destroys a frame, so that control
is blind to this. Conditioning on ss3/RSA directly, and then asking whether R
still adds anything on top, is not.

    .venv/bin/python scripts/annotate_ss.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from laprot.constants import MAX_ASA  # noqa: E402
from laprot.features import DSSP8_TO_3, dssp_and_sasa, load_atom37  # noqa: E402

src = Path("results/canon_frames.parquet")
out = Path("results/canon_frames_ss.parquet")
df = pd.read_parquet(src)
print(f"{len(df)} residues, {df.pid.nunique()} proteins")

ss3, rsa, bad = {}, {}, 0
for n, pid in enumerate(df.pid.unique(), 1):
    p = Path("data/structures") / f"{pid}.pdb"
    if not p.exists():
        bad += 1
        continue
    try:
        st = load_atom37(p)
        geo = dssp_and_sasa(p, len(st["resname"]))
    except Exception:
        bad += 1
        continue
    s3 = np.array([DSSP8_TO_3.get(c, "C") for c in geo["ss8"]])
    mx = np.array([MAX_ASA.get(r, np.nan) for r in st["resname"]])
    ss3[pid] = s3
    rsa[pid] = geo["sasa"] / mx
    if n % 100 == 0:
        print(f"  {n}/{df.pid.nunique()}", flush=True)

df["ss3"] = [ss3.get(p, np.array([]))[i] if p in ss3 and i < len(ss3[p]) else None
             for p, i in zip(df.pid, df.resi)]
df["rsa"] = [rsa.get(p, np.array([]))[i] if p in rsa and i < len(rsa[p]) else np.nan
             for p, i in zip(df.pid, df.resi)]
df = df.dropna(subset=["ss3", "rsa"])
df.to_parquet(out, index=False)
print(f"\nwrote {out}: {len(df)} residues, {df.pid.nunique()} proteins, "
      f"{bad} structures unusable")
print(df.ss3.value_counts().to_dict())
