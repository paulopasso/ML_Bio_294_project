#!/usr/bin/env python
"""AGENT 4: re-evaluate my arms under the CURRENT protocol gates.

The gate set changed after my arms were run (amendments 5a, 14a-c):

  V1'  CA-CA consecutive, CHAIN BREAKS EXCLUDED (drop steps > 4.5 A):
       mean in [3.74, 3.86], sd <= 0.14
  V2'  clashes <= 0.10 per residue EXCLUDING SG-SG pairs, with clash30
       (3.0 A near-contacts per residue) reported beside it
  V3   Rg/L^0.38 in [1.90, 3.00]        (WIDENED from [1.95, 2.45])
  V4   DROPPED (circular: it moves when residues are relabelled)
  V5   n >= 24
  V6   C(i)-N(i+1) mean in [1.30, 1.36] over bonds below a 2.0 A break cut,
       and >= 95% of bonds within 0.1 A of 1.329

This matters for my own conclusions and not in a comfortable direction. Under
the OLD gates my two decompaction artifacts were caught: `proj_at` failed V3
(Rg 2.90 > 2.45) and V4 (RSA 0.617 > 0.45). Under the CURRENT gates V3 admits
Rg up to 3.00 and V4 does not exist, so the widening and the drop between them
removed the only gates that flagged either arm. Re-running the evaluation
rather than quoting my stale verdicts.

    .venv/bin/python scripts/a4_gates.py
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from laprot.constants import ATOM37_INDEX  # noqa: E402
from laprot.encoder import _add_paths  # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc  # noqa: E402

RES = Path("results")
BANK = RES / "a4_samples.npz"
iN, iCA, iC, iSG = (ATOM37_INDEX[a] for a in ("N", "CA", "C", "SG"))
BREAK_CA, BREAK_CN, SG_D = 4.5, 2.0, None


def gates_of(X, aa):
    """Every current gate quantity for one protein."""
    aa = np.clip(np.asarray(aa), 0, 19)
    am = rc.restype_atom37_mask[aa].astype(bool)
    L = len(aa)
    ca = X[:, iCA]

    # --- V1': drop chain breaks before taking mean and sd
    d = np.linalg.norm(np.diff(ca, axis=0), axis=-1)
    dk = d[d <= BREAK_CA]
    dk = dk if len(dk) else d

    # --- V2': exclude SG-SG pairs; also report clash30
    P = X[am]
    ri = np.repeat(np.arange(L), am.sum(1))
    ai = np.concatenate([np.flatnonzero(am[i]) for i in range(L)])
    D = np.linalg.norm(P[:, None] - P[None], axis=-1)
    np.fill_diagonal(D, 9e9)
    adj = np.abs(ri[:, None] - ri[None]) <= 1
    sgsg = (ai[:, None] == iSG) & (ai[None] == iSG)
    bad = ~adj & ~sgsg
    clash = ((D < 2.2) & bad).sum() / 2 / L
    clash30 = ((D < 3.0) & bad).sum() / 2 / L

    # --- V3
    rg = np.sqrt(((ca - ca.mean(0)) ** 2).sum(1).mean()) / L ** 0.38

    # --- V6: break cut at 2.0 A
    cn = np.linalg.norm(X[1:, iN] - X[:-1, iC], axis=-1)
    ok = am[:-1, iC] & am[1:, iN]
    cn = cn[ok]
    cnk = cn[cn < BREAK_CN]
    cnk = cnk if len(cnk) else cn
    return dict(ca_mean=float(dk.mean()), ca_sd=float(dk.std()),
                n_break_ca=int((d > BREAK_CA).sum()),
                clash=float(clash), clash30=float(clash30), rg=float(rg),
                cn_mean=float(cnk.mean()), cn_sd=float(cnk.std()),
                cn_ok=float((np.abs(cnk - 1.329) <= 0.1).mean()))


def main():
    bank = dict(np.load(BANK, allow_pickle=True))
    arms = sorted({k[:-2].rsplit("_s", 1)[0] for k in bank if k.endswith("_X")})
    rows = []
    for arm in arms:
        for seed in (0, 1, 2):
            k = f"{arm}_s{seed}"
            if f"{k}_aa" not in bank:
                continue
            X, AA = bank[f"{k}_X"], bank[f"{k}_aa"]
            for b in range(len(AA)):
                rows.append(dict(arm=arm, seed=seed, sample=b,
                                 **gates_of(X[b], AA[b])))
    df = pd.DataFrame(rows)
    df.to_parquet(RES / "a4_gates.parquet", index=False)
    print(f"wrote results/a4_gates.parquet, n={len(df)}\n")
    print(f"{'arm':>22s} {'n':>3s} {'CA-CA (V1prime)':>17s} {'brk':>4s} "
          f"{'clash':>7s} {'clash30':>8s} {'Rg (V3)':>8s} "
          f"{'C-N (V6)':>16s} {'%ok':>6s}  verdict")
    for arm in arms:
        g = df[df.arm == arm]
        v1 = (3.74 <= g.ca_mean.mean() <= 3.86) and g.ca_sd.mean() <= 0.14
        v2 = g.clash.mean() <= 0.10
        v3 = 1.90 <= g.rg.mean() <= 3.00
        v5 = len(g) >= 24
        v6 = (1.30 <= g.cn_mean.mean() <= 1.36) and g.cn_ok.mean() >= 0.95
        bad = [n for n, c in (("V1'", v1), ("V2'", v2), ("V3", v3),
                              ("V5", v5), ("V6", v6)) if not c]
        print(f"{arm:>22s} {len(g):3d} "
              f"{g.ca_mean.mean():7.3f}+-{g.ca_sd.mean():<8.3f} "
              f"{g.n_break_ca.mean():4.1f} "
              f"{g.clash.mean():7.4f} {g.clash30.mean():8.3f} "
              f"{g.rg.mean():8.3f} "
              f"{g.cn_mean.mean():7.3f}+-{g.cn_sd.mean():<7.3f} "
              f"{g.cn_ok.mean() * 100:5.1f}%  "
              f"{'PASS' if not bad else 'FAIL ' + ','.join(bad)}")
    print("\nV5 (n >= 24) fails by design for the seed-0-only prediction-test "
          "arms; that is not a quality statement about them.")


if __name__ == "__main__":
    main()
