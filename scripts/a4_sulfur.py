#!/usr/bin/env python
"""AGENT 4: the last atom-level degree of freedom -- sulfur.

Agent 7's area family is alphabet-free, so the alphabet instability that
flipped the residue-count sign (+3.533 HYD9 -> -0.367 HYD6) cannot arise there.
But "alphabet-free" is not "choice-free": classifying atoms as apolar still
involves decisions. The remaining ones are

  1. SULFUR -- is CYS SG / MET SD apolar? (conventions differ)
  2. BACKBONE -- do backbone C and CA count as hydrophobic surface?

This script measures exposed apolar area under four conventions and asks
whether the SIGN of the key contrasts is stable. If it is, atom-level
invariance can be stated as robust rather than merely observed.

It also independently checks Agent 5's correction that area weighting does NOT
discount alanine: per-residue exposed apolar area for ALA relative to PHE,
and for LYS relative to LEU.

    .venv/bin/python scripts/a4_sulfur.py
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

import a5_sap as SAP                                           # noqa: E402
from laprot.constants import AA3, ATOM37, ATOM37_INDEX, THREE_TO_ONE  # noqa: E402,E501

RES = HERE.parent / "results"
BB_SET = {"N", "CA", "C", "O", "OXT"}
BB = [ATOM37_INDEX[a] for a in ("N", "CA", "C", "O")]

# the four apolar conventions, as predicates on an atom37 slot index
def _elem(j):
    nm = ATOM37[j]
    if nm in ("SD", "SG"):
        return "S"
    return nm[0]


CONV = {
    "C":        lambda j: _elem(j) == "C",
    "C+S":      lambda j: _elem(j) in ("C", "S"),
    "C_sc":     lambda j: _elem(j) == "C" and ATOM37[j] not in BB_SET,
    "C+S_sc":   lambda j: _elem(j) in ("C", "S") and ATOM37[j] not in BB_SET,
}
MASKS = {k: np.array([f(j) for j in range(37)]) for k, f in CONV.items()}

BANKS = {"high": {0: "noise_global_1.0", 1: "noise_global_1.0_s1",
                  2: "noise_global_1.0_s2"},
         "b0": {0: "baseline", 1: "baseline_s1", 2: "baseline_s2"}}


def seq_to_aa(seq):
    from laprot.encoder import _add_paths
    _add_paths()
    from openfold.np import residue_constants as rc
    return np.array([rc.restype_order.get(c, 20) for c in seq])


def apolar_areas(X, am, aa, tag):
    """Exposed apolar area per convention, plus per-residue area by identity."""
    s, ri, sl = SAP.atom_sasa(X, am, aa, tag)
    out, per_res = {}, {}
    for name, m in MASKS.items():
        keep = m[sl]
        out[f"area_{name}"] = float(s[keep].sum())
        pr = np.zeros(len(aa))
        np.add.at(pr, ri[keep], s[keep])
        per_res[name] = pr
    return out, per_res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    z = np.load(RES / "correction_samples.npz")
    mp = pd.read_parquet(RES / "a2_mpnn_seqs.parquet")
    rep = (pd.read_parquet(RES / "a4_repair.parquet")
           if (RES / "a4_repair.parquet").exists() else None)
    from laprot.encoder import _add_paths
    _add_paths()
    from openfold.np import residue_constants as rc

    rows, res_rows = [], []
    jobs = []
    for parent, marm, mtag in (("high", "mpnn_highnoise", "mpnn_highnoise"),
                               ("b0", "B4_mpnn", "b4")):
        for seed in (0, 1, 2):
            for i in range(a.n):
                r = mp[(mp.arm == marm) & (mp.tag == f"{mtag}_s{seed}_{i:02d}")
                       & (mp.mpnn_i == 0)]
                if not len(r):
                    continue
                jobs.append((f"mpnn_{parent}", parent, seed, i, r.iloc[0].seq))
                jobs.append((f"ld1_{parent}", parent, seed, i,
                             r.iloc[0].native_seq))
    if rep is not None:
        for arm in ("rep_hyd6", "rep_full"):
            for _, r in rep[(rep.arm == arm) & (rep.rep == 0)].iterrows():
                jobs.append((arm, "high", int(r.seed), int(r["index"]), r.seq))

    for arm, parent, seed, i, seq in jobs:
        X = np.asarray(z[f"{BANKS[parent][seed]}_X"][i], dtype=np.float64)
        aa0 = np.asarray(z[f"{BANKS[parent][seed]}_aa"][i]).astype(int)
        am0 = np.zeros((X.shape[0], 37), dtype=bool)
        am0[:, BB] = True
        Y, My, aay = SAP.faspr_with_seq(X, am0, aa0, seq, f"a4sulf_{arm}_{seed}_{i}")
        if Y is None:
            continue
        got = "".join(THREE_TO_ONE[AA3[int(x)]] for x in aay)
        assert got == seq, f"{arm}/{seed}/{i}: packed sequence mismatch"
        ar, per_res = apolar_areas(Y, My, aay, f"a4sulf_{arm}_{seed}_{i}")
        rows.append(dict(arm=arm, parent=parent, seed=seed, index=i, **ar))
        for k in range(len(aay)):
            res_rows.append(dict(arm=arm, aa=rc.restypes[int(aay[k])]
                                 if aay[k] < 20 else "X",
                                 **{f"a_{n}": float(per_res[n][k])
                                    for n in MASKS}))
        if len(rows) % 20 == 0:
            print(f"  {len(rows)} structures", flush=True)

    df = pd.DataFrame(rows)
    dr = pd.DataFrame(res_rows)
    df.to_parquet(RES / "a4_sulfur.parquet", index=False)
    dr.to_parquet(RES / "a4_sulfur_res.parquet", index=False)
    print(f"\nwrote a4_sulfur.parquet ({len(df)}) and "
          f"a4_sulfur_res.parquet ({len(dr)})\n")
    report(df, dr)


def bootdiff(c, b, B=6000, seed=1):
    rng = np.random.default_rng(seed)
    bs = (rng.choice(c, (B, len(c))).mean(1) - rng.choice(b, (B, len(b))).mean(1))
    return tuple(np.percentile(bs, [2.5, 97.5]))


def report(df, dr):
    acols = [f"area_{k}" for k in MASKS]
    print("=" * 100)
    print("EXPOSED APOLAR AREA (A^2) under four atom-level conventions")
    print("=" * 100)
    print(df.groupby("arm", sort=False)[acols].mean().round(1).to_string())

    print("\n" + "=" * 100)
    print("SIGN STABILITY of the key contrasts across conventions")
    print("=" * 100)
    pairs = [("mpnn_high", "mpnn_b0", "combination vs B4"),
             ("rep_hyd6", "rep_full", "selective repair vs full redesign"),
             ("ld1_high", "mpnn_high", "parent vs combination"),
             ("ld1_high", "ld1_b0", "high-noise vs default parent")]
    for a_, b_, lab in pairs:
        ga, gb = df[df.arm == a_], df[df.arm == b_]
        if not len(ga) or not len(gb):
            continue
        print(f"\n  {lab}  ({a_} - {b_})")
        signs = []
        for k in MASKS:
            c, b = ga[f"area_{k}"].values, gb[f"area_{k}"].values
            d = c.mean() - b.mean()
            lo, hi = bootdiff(c, b)
            signs.append(np.sign(d))
            print(f"    {k:8s} {d:+9.1f} [{lo:+8.1f},{hi:+8.1f}] "
                  f"{'EXCL 0' if (lo > 0 or hi < 0) else 'incl 0':>7s}")
        print(f"    => signs {[int(s) for s in signs]}: "
              f"{'STABLE' if len(set(signs)) == 1 else 'UNSTABLE'}")

    print("\n" + "=" * 100)
    print("AGENT 5's CORRECTION, checked independently: does area weighting "
          "discount ALANINE?")
    print("=" * 100)
    g = dr.groupby("aa")[[f"a_{k}" for k in MASKS]].mean()
    print(f"  {'residue':8s} " + " ".join(f"{k:>9s}" for k in MASKS))
    for r_ in ["A", "G", "V", "L", "I", "M", "F", "W", "Y", "P", "C", "K",
               "R", "E", "D", "S", "T", "N", "Q", "H"]:
        if r_ in g.index:
            print(f"  {r_:8s} " + " ".join(
                f"{g.loc[r_, f'a_{k}']:9.2f}" for k in MASKS))
    for num, den in (("A", "F"), ("K", "L"), ("A", "L"), ("G", "F")):
        if num in g.index and den in g.index:
            for k in ("C+S", "C+S_sc"):
                v = g.loc[num, f"a_{k}"] / g.loc[den, f"a_{k}"] \
                    if g.loc[den, f"a_{k}"] else np.nan
                print(f"  {num}/{den} ratio under {k:7s}: {v:.3f}")
    print("\n  Agent 5 reports ALA/PHE exposed nonpolar area = 0.80 on "
          "crystals\n  (vs 0.232 under Black & Mould), and LYS 51.60 > "
          "LEU 39.56.")


if __name__ == "__main__":
    main()
