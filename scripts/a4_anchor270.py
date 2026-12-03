"""Expand the natural anchor to all 270 crystals; length-match it to L<=140."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
import a5_sap as SAP
from a4_sulfur import MASKS
from laprot.constants import THREE_TO_ONE, AA_INDEX
from laprot.features import load_atom37

OUT = Path("results/a4_anchor270.parquet")
rows, skipped = [], []
for p in sorted(Path("data/crystal").glob("*.pdb")):
    try:
        st = load_atom37(p)
        seq = "".join(THREE_TO_ONE.get(r, "X") for r in st["resname"])
        if len(seq) < 50:
            skipped.append((p.stem, "short")); continue
        if "X" in seq:
            skipped.append((p.stem, "noncanonical")); continue
        X = np.nan_to_num(st["coords"]); am = st["mask"].astype(bool)
        aa = np.array([AA_INDEX.get(r, 20) for r in st["resname"]])
        s, ri, sl = SAP.atom_sasa(X, am, aa, f"a4a270_{p.stem}")
        r = {"pdb": p.stem, "L": len(seq)}
        for k, m in MASKS.items():
            keep = m[sl]
            r[f"area_{k}"] = float(s[keep].sum())
            r[f"per_res_{k}"] = float(s[keep].sum()) / len(seq)
        rows.append(r)
    except Exception as e:
        skipped.append((p.stem, f"error:{type(e).__name__}"))

d = pd.DataFrame(rows)
d.to_parquet(OUT, index=False)
print(f"parsed {len(d)} of 270; skipped {len(skipped)}")
import collections
print("  skip reasons:", dict(collections.Counter(r for _, r in skipped)))
print(f"  L: mean {d.L.mean():.1f} median {d.L.median():.0f} min {d.L.min()} max {d.L.max()}")
