#!/usr/bin/env python
"""AGENT 4: what IS the natural HYD6 patch?  The missing reference.

The revived selective-repair arm rests on LD1 holding more HYD6 patch than
MPNN's replacement on high-noise parents (4.967 vs 3.833, Agent 6's -1.1
interaction, which I reproduced at -1.133). But nobody has established whether
4.967 is GOOD. If crystals sit below it, preserving LD1's HYD6 moves AWAY from
nature and the revived premise protects an excess rather than an asset.

Every published reference so far is for HYD9 (crystal 11.100), which the
alanine padding makes uninformative about HYD6.

Own implementation throughout (from a4_strictset). Length is reported because
the burial cut of 17 neighbours was calibrated at L=128 and crystals vary, so
a length-matched subset is reported alongside the full set.

    .venv/bin/python scripts/a4_hyd6ref.py --n 60
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from a4_strictset import (SETS, KD, NBR_CUT, my_burial, my_single_linkage,
                          my_virtual_cb)
from laprot.constants import THREE_TO_ONE                      # noqa: E402
from laprot.features import load_atom37                        # noqa: E402

RES = HERE.parent / "results"


def one(X, seq):
    cb = my_virtual_cb(X)
    nb = my_burial(cb)
    exposed = nb <= NBR_CUT
    row = dict(L=len(seq), exposed_frac=float(exposed.mean()),
               nbr_mean=float(nb.mean()),
               ala_frac=float(np.mean([c == "A" for c in seq])))
    for name in ("S9_project", "S6_VLIMFW", "S8_noALA"):
        hyd = np.array([c in SETS[name] for c in seq])
        sz = my_single_linkage(cb, hyd & exposed)
        row[f"lp_{name}"] = sz[0] if sz else 0
        row[f"n_{name}"] = int((hyd & exposed).sum())
        row[f"frac_{name}"] = float(hyd.mean())
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    files = sorted(Path("data/crystal").glob("*.pdb"))
    rows, bad = [], 0
    for p in files:
        if len(rows) >= a.n:
            break
        try:
            st = load_atom37(p)
            seq = "".join(THREE_TO_ONE.get(r, "X") for r in st["resname"])
            X = np.nan_to_num(st["coords"])
            if len(seq) < 50 or "X" in seq:
                continue
            rows.append(dict(pdb=p.stem, **one(X, seq)))
        except Exception:
            bad += 1
    df = pd.DataFrame(rows)
    df.to_parquet(RES / "a4_hyd6ref.parquet", index=False)
    print(f"{len(df)} crystals ({bad} unreadable)\n")

    print("=" * 92)
    print("THE MISSING REFERENCE: natural HYD6 vs HYD9 patch")
    print("=" * 92)
    for lab, g in (("ALL crystals", df),
                   ("L in [100,160] (near our L=128)",
                    df[(df.L >= 100) & (df.L <= 160)])):
        if not len(g):
            continue
        print(f"\n  {lab}  n={len(g)}  mean L {g.L.mean():.0f}  "
              f"exposed_frac {g.exposed_frac.mean():.3f}  "
              f"%ALA {100 * g.ala_frac.mean():.1f}")
        for name in ("S9_project", "S6_VLIMFW", "S8_noALA"):
            v = g[f"lp_{name}"]
            lo, hi = np.percentile(v, [25, 75])
            print(f"    {name:12s} largest patch {v.mean():6.3f}  "
                  f"median {v.median():5.1f}  IQR [{lo:.1f}, {hi:.1f}]  "
                  f"n_selected {g[f'n_{name}'].mean():5.2f}  "
                  f"set_frac {g[f'frac_{name}'].mean():.3f}")

    g = df[(df.L >= 100) & (df.L <= 160)]
    ref = g if len(g) >= 10 else df
    h6 = ref.lp_S6_VLIMFW.mean()
    print("\n" + "=" * 92)
    print("DOES THE REVIVED PREMISE HAVE A TARGET WORTH HITTING?")
    print("=" * 92)
    print(f"  natural HYD6 patch (length-matched crystals) : {h6:.3f}")
    print(f"  LD1 on high-noise parents                    : 4.967")
    print(f"  MPNN on high-noise parents (full redesign)   : 3.833")
    print(f"  MPNN on default parents (B4)                 : 4.200")
    print(f"  LD1 on default parents                       : 3.333")
    if h6 > 4.967:
        print(f"\n  => nature is ABOVE LD1 by {h6 - 4.967:+.3f}. Preserving "
              f"LD1's HYD6 moves TOWARD\n     nature, and the revived premise "
              f"has a real target. Ceiling on the\n     achievable gain from "
              f"protection alone: {h6 - 3.833:+.3f} patch units.")
    else:
        print(f"\n  => nature is BELOW LD1 by {h6 - 4.967:+.3f}. LD1's HYD6 at "
              f"high noise is an\n     EXCESS, not an asset: MPNN's 3.833 is "
              f"{abs(3.833 - h6):.3f} from natural while LD1's\n     4.967 is "
              f"{abs(4.967 - h6):.3f} from it. Preserving it would move AWAY "
              f"from nature,\n     and |deviation from natural| would RANK FULL "
              f"REDESIGN FIRST.")
    print("\n  (deviation-from-natural ranking, the summary control 1 argued "
          "for:)")
    for lab, v in (("LD1/high", 4.967), ("MPNN/high", 3.833),
                   ("MPNN/B0 (B4)", 4.200), ("LD1/B0", 3.333)):
        print(f"    {lab:14s} HYD6 {v:5.3f}   |dev from natural| "
              f"{abs(v - h6):6.3f}")


if __name__ == "__main__":
    main()
