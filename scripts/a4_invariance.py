#!/usr/bin/env python
"""AGENT 4: is there ANY alphabet-invariant formulation of exposed-hydrophobic
diversity, or is the quantity irreducibly scale-dependent?

Agent 7's open problem. The answer argued here is NEGATIVE, with a usable
criterion attached, and it is both deductive and measured.

THE DEDUCTIVE PART. Any formulation needs three ingredients:
  (a) a hydrophobicity map from residue identity to a value,
  (b) a notion of exposure,
  (c) an aggregation over exposed-hydrophobic residues.
(b) is already invariant here -- virtual-CB burial reads only the backbone.
(c) is a choice but not an alphabet choice. So ALL alphabet dependence enters
through (a) alone, and the question reduces to: is there a canonical (a)?

There is not, and the reason is physical rather than statistical.
Hydrophobicity is a TRANSFER FREE ENERGY: a residue's value is defined only
relative to a pair of reference phases. Different published scales measure
genuinely different processes (octanol/water, vapour/water, buried/exposed
statistics), so their disagreement is not measurement error to be averaged
away -- it is a real difference in what is being measured. The scales agree on
V, L, I, M, F and disagree on A, C, P, W, Y, G.

THE MEASURED PART, and the useful half. A formulation can still be invariant
IN PRACTICE if the RANKING of the arms being compared is stable across the
admissible maps. Whether it is depends on the arms. The prediction tested here:

    sign instability between two arms tracks their composition difference at
    the CONTESTED residues, and NOT at the residues every scale agrees on.

If that holds, the criterion is: an alphabet-based comparison is trustworthy
only between arms matched in contested-residue composition -- and our headline
comparison violated it maximally, because MPNN's signature is over-use of
alanine, the single most contested residue.

    .venv/bin/python scripts/a4_invariance.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from a4_strictset import (EIS, FP, KD, NBR_CUT, SETS, my_burial,
                          my_single_linkage, my_virtual_cb)

RES = HERE.parent / "results"

# residues every standard hydrophobic set contains, vs those that differ
CORE = set("VLIMF")
CONTESTED = set("ACPWYG")

# two further published scales, to widen the admissible set
HOPP = dict(A=-0.5, R=3.0, N=0.2, D=3.0, C=-1.0, Q=0.2, E=3.0, G=0.0,
            H=-0.5, I=-1.8, L=-1.8, K=3.0, M=-1.3, F=-2.5, P=0.0, S=0.3,
            T=-0.4, W=-3.4, Y=-2.3, V=-1.5)
HOPP = {k: -v for k, v in HOPP.items()}          # hydrophilicity -> hydrophobic
JANIN = dict(A=0.3, R=-1.4, N=-0.5, D=-0.6, C=0.9, Q=-0.7, E=-0.7, G=0.3,
             H=-0.1, I=0.7, L=0.5, K=-1.8, M=0.4, F=0.5, P=-0.3, S=-0.1,
             T=-0.2, W=0.3, Y=-0.4, V=0.6)
SCALES = {"kyte_doolittle": KD, "eisenberg": EIS, "fauchere_pliska": FP,
          "hopp_woods": HOPP, "janin": JANIN}

BANKS = {"high": {0: "noise_global_1.0", 1: "noise_global_1.0_s1",
                  2: "noise_global_1.0_s2"},
         "b0": {0: "baseline", 1: "baseline_s1", 2: "baseline_s2"}}


def z_scale(d):
    v = np.array(list(d.values()), float)
    mu, sd = v.mean(), v.std()
    return {k: (x - mu) / sd for k, x in d.items()}


def collect():
    """Every arm whose sequences exist, with its parent backbone."""
    z = np.load(RES / "correction_samples.npz")
    recs = []

    mp = pd.read_parquet(RES / "a2_mpnn_seqs.parquet")
    for marm, parent in (("mpnn_highnoise", "high"), ("B4_mpnn", "b0")):
        g = mp[(mp.arm == marm) & (mp.mpnn_i == 0)]
        for _, r in g.iterrows():
            recs.append(dict(arm=f"mpnn_{parent}", parent=parent,
                             seed=int(r.seed), index=int(r["index"]),
                             seq=r.seq))
            recs.append(dict(arm=f"ld1_{parent}", parent=parent,
                             seed=int(r.seed), index=int(r["index"]),
                             seq=r.native_seq))

    for f, pcol in (("a4_biastemp_e1.parquet", None),
                    ("a4_biastemp_e2.parquet", None)):
        p = RES / f
        if not p.exists():
            continue
        d = pd.read_parquet(p)
        for _, r in d.iterrows():
            recs.append(dict(arm=r.arm, parent=r.parent, seed=int(r.seed),
                             index=int(r["index"]), seq=r.seq))

    p = RES / "a4_resequence.parquet"
    if p.exists():
        d = pd.read_parquet(p)
        for _, r in d[d.rep == 0].iterrows():
            if r.arm in ("rand_comp", "rand_class"):
                recs.append(dict(arm=f"shuf_{r.arm}", parent="high",
                                 seed=int(r.seed), index=int(r["index"]),
                                 seq=r.seq))

    p = RES / "a4_repair.parquet"
    if p.exists():
        d = pd.read_parquet(p)
        for _, r in d[d.rep == 0].iterrows():
            recs.append(dict(arm=r.arm, parent="high", seed=int(r.seed),
                             index=int(r["index"]), seq=r.seq))

    df = pd.DataFrame(recs).drop_duplicates(
        subset=["arm", "parent", "seed", "index"])
    # cache backbone geometry once per (parent, seed, index)
    geo = {}
    for parent in df.parent.unique():
        for seed in sorted(df[df.parent == parent].seed.unique()):
            X_all = z[f"{BANKS[parent][int(seed)]}_X"]
            for i in sorted(df[(df.parent == parent)
                               & (df.seed == seed)]["index"].unique()):
                X = np.asarray(X_all[int(i)], dtype=np.float64)
                cb = my_virtual_cb(X)
                nb = my_burial(cb)
                geo[(parent, int(seed), int(i))] = (cb, nb <= NBR_CUT)
    return df, geo


def score_all(df, geo):
    """Largest patch under every binary alphabet and every scale/threshold."""
    zs = {n: z_scale(s) for n, s in SCALES.items()}
    rows = []
    for _, r in df.iterrows():
        k = (r.parent, int(r.seed), int(r["index"]))
        if k not in geo:
            continue
        cb, exposed = geo[k]
        seq = r.seq
        out = dict(arm=r.arm, parent=r.parent, seed=r.seed, index=r["index"])
        for name, aset in SETS.items():
            hyd = np.array([c in aset for c in seq])
            sz = my_single_linkage(cb, hyd & exposed)
            out[f"B:{name}"] = sz[0] if sz else 0
        for sname, sc in zs.items():
            w = np.array([sc.get(c, -9) for c in seq])
            for th in (-0.5, 0.0, 0.5):
                hyd = w > th
                sz = my_single_linkage(cb, hyd & exposed)
                out[f"W:{sname}@{th}"] = sz[0] if sz else 0
        for grp, lab in ((CORE, "core"), (CONTESTED, "contested")):
            out[f"f_{lab}"] = float(np.mean([c in grp for c in seq]))
        out["f_A"] = float(np.mean([c == "A" for c in seq]))
        rows.append(out)
    return pd.DataFrame(rows)


def main():
    df, geo = collect()
    print(f"{len(df)} sequences, {df.arm.nunique()} arms, "
          f"{len(geo)} backbones", flush=True)
    sc = score_all(df, geo)
    sc.to_parquet(RES / "a4_invariance.parquet", index=False)
    mcols = [c for c in sc.columns if c.startswith(("B:", "W:"))]
    per = sc.groupby("arm")[mcols + ["f_core", "f_contested", "f_A"]].mean()
    n = sc.groupby("arm").size()
    arms = [a for a in per.index if n[a] >= 20]
    print(f"\narms with n>=20: {arms}\n")

    print("=" * 100)
    print("PAIRWISE SIGN STABILITY across 9 binary alphabets + 15 "
          "scale/threshold variants")
    print("=" * 100)
    print(f"  {'pair':34s} {'d_contested':>11s} {'d_core':>7s} {'d_ALA':>7s} "
          f"{'% same sign':>11s} {'unstable':>8s}")
    rows = []
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
            d = np.array([per.loc[a, c] - per.loc[b, c] for c in mcols])
            d = d[np.isfinite(d)]
            if not len(d):
                continue
            frac = max((d > 0).mean(), (d < 0).mean())
            dc = abs(per.loc[a, "f_contested"] - per.loc[b, "f_contested"])
            dk = abs(per.loc[a, "f_core"] - per.loc[b, "f_core"])
            da = abs(per.loc[a, "f_A"] - per.loc[b, "f_A"])
            rows.append(dict(a=a, b=b, d_contested=dc, d_core=dk, d_ala=da,
                             same_sign=frac, unstable=frac < 0.95))
    pr = pd.DataFrame(rows).sort_values("same_sign")
    for _, r in pr.iterrows():
        print(f"  {r.a[:16]:16s} vs {r.b[:15]:15s} {r.d_contested:11.4f} "
              f"{r.d_core:7.4f} {r.d_ala:7.4f} {100 * r.same_sign:10.1f}% "
              f"{'UNSTABLE' if r.unstable else '':>8s}")

    from scipy import stats
    print("\n" + "=" * 100)
    print("THE TEST: does instability track CONTESTED composition rather than "
          "CORE?")
    print("=" * 100)
    for col, lab in (("d_contested", "contested-residue composition diff"),
                     ("d_ala", "ALANINE fraction diff"),
                     ("d_core", "CORE-residue composition diff")):
        r = stats.spearmanr(pr[col], pr.same_sign)
        print(f"  {lab:38s} vs %same-sign: rho {r.statistic:+.3f} "
              f"p = {r.pvalue:.3g}")
    print("\n  Predicted: NEGATIVE rho for contested and ALA (bigger contested "
          "difference ->\n  less sign agreement), and NO relationship for "
          "core.")
    u, s = pr[pr.unstable], pr[~pr.unstable]
    if len(u) and len(s):
        print(f"\n  unstable pairs (n={len(u)}): d_contested "
              f"{u.d_contested.mean():.4f}, d_ALA {u.d_ala.mean():.4f}, "
              f"d_core {u.d_core.mean():.4f}")
        print(f"  stable   pairs (n={len(s)}): d_contested "
              f"{s.d_contested.mean():.4f}, d_ALA {s.d_ala.mean():.4f}, "
              f"d_core {s.d_core.mean():.4f}")
        t = stats.mannwhitneyu(u.d_contested, s.d_contested)
        t2 = stats.mannwhitneyu(u.d_core, s.d_core)
        print(f"  Mann-Whitney unstable vs stable: d_contested p = "
              f"{t.pvalue:.3g}, d_core p = {t2.pvalue:.3g}")


if __name__ == "__main__":
    main()
