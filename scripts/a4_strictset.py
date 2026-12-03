#!/usr/bin/env python
"""AGENT 4, task 1: independent replication of the strict-hydrophobic-set
reversal, written from the protocol definitions.

Imports NOTHING from a5_*/a6_* modules. Own virtual CB, own neighbour count,
own single-linkage clustering, own alphabets. See AGENT-4-redesign.md section 7
for the disclosure that controls 1-3 above were reproductions, not independent
implementations, and for what "independent" can and cannot mean here.

The metric, from PROTOCOL-benchmark.md / the overnight protocol:
  * virtual CB from N, CA, C (identity-free: backbone only)
  * burial = number of virtual CBs within 10.0 A; "exposed" iff count <= 17
  * selection = exposed AND hydrophobic -- and the hydrophobicity test READS
    THE SEQUENCE, which is where the alphabet dependence enters
  * patches = single-linkage clusters of selected residues, CB-CB <= 8.0 A
  * reported statistic = size of the largest cluster

    .venv/bin/python scripts/a4_strictset.py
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
RES = HERE.parent / "results"

NBR_RADIUS, NBR_CUT, LINK = 10.0, 17, 8.0

# ---- alphabets ----------------------------------------------------------
# The project's 9-residue set, and a family of stricter candidates. I do not
# know which six residues the strict set under test contains, so the whole
# family is reported and the 6-residue members are flagged.
SETS = {
    "S9_project":   set("AVLIMFWPC"),   # the project's standard set
    "S6_VLIMFW":    set("VLIMFW"),      # drop A, P, C -- the classic strict set
    "S6_AVLIMF":    set("AVLIMF"),      # keep A, drop W, P, C
    "S5_VLIMF":     set("VLIMF"),
    "S7_VLIMFWY":   set("VLIMFWY"),
    "S8_AVLIMFWY":  set("AVLIMFWY"),
    "S8_noALA":     set("VLIMFWPC"),    # the 9-set minus ALA ONLY
    "S8_noPRO":     set("AVLIMFWC"),    # the 9-set minus PRO only
    "S8_noCYS":     set("AVLIMFWP"),    # the 9-set minus CYS only
}

# Kyte-Doolittle and Eisenberg consensus hydrophobicity, for the weighted
# metric (task 1 follow-on). Published scales, quoted not derived.
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4,
          H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8,
          T=-0.7, W=-0.9, Y=-1.3, V=4.2)
EIS = dict(A=0.62, R=-2.53, N=-0.78, D=-0.90, C=0.29, Q=-0.85, E=-0.74,
           G=0.48, H=-0.40, I=1.38, L=1.06, K=-1.50, M=0.64, F=1.19,
           P=0.12, S=-0.18, T=-0.05, W=0.81, Y=0.26, V=1.08)
# Octanol-water (Fauchere-Pliska), a third scale with a different W ranking
FP = dict(A=0.31, R=-1.01, N=-0.60, D=-0.77, C=1.54, Q=-0.22, E=-0.64,
          G=0.00, H=0.13, I=1.80, L=1.70, K=-0.99, M=1.23, F=1.79,
          P=0.72, S=-0.04, T=0.26, W=2.25, Y=0.96, V=1.22)
SCALES = {"kyte_doolittle": KD, "eisenberg": EIS, "fauchere_pliska": FP}

ATOM_N, ATOM_CA, ATOM_C = 0, 1, 2       # atom37 ordering: N, CA, C, CB, O...


def my_virtual_cb(X):
    """Ideal CB from N, CA, C. Published trRosetta/AlphaFold construction."""
    n, ca, c = X[:, ATOM_N], X[:, ATOM_CA], X[:, ATOM_C]
    b = ca - n
    c2 = c - ca
    a = np.cross(b, c2)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * c2 + ca


def my_burial(cb, radius=NBR_RADIUS):
    """Neighbours within `radius`, self excluded."""
    n = len(cb)
    d = np.sqrt(((cb[:, None, :] - cb[None, :, :]) ** 2).sum(-1))
    out = np.empty(n, dtype=int)
    for i in range(n):
        out[i] = int((d[i] < radius).sum()) - 1
    return out


def my_single_linkage(cb, sel, link=LINK):
    """Connected components of selected residues under a CB-CB distance edge.

    Written as an explicit breadth-first search over an adjacency list so it
    shares no code with any other agent's clustering.
    """
    idx = np.flatnonzero(sel)
    if len(idx) == 0:
        return []
    pts = cb[idx]
    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    adj = [set(np.flatnonzero((d[i] <= link))) - {i} for i in range(len(idx))]
    unseen = set(range(len(idx)))
    sizes = []
    while unseen:
        root = unseen.pop()
        comp, queue = {root}, [root]
        while queue:
            u = queue.pop()
            for v in adj[u]:
                if v not in comp:
                    comp.add(v)
                    unseen.discard(v)
                    queue.append(v)
        sizes.append(len(comp))
    return sorted(sizes, reverse=True)


def weighted_patch(cb, w, thresh, link=LINK):
    """Hydrophobicity-WEIGHTED patch: select on a scale threshold, then score
    each cluster by the SUM of its members' weights rather than its count.

    No cliff at the ALA boundary: ALA contributes its (small) weight instead of
    being counted as a full member or dropped entirely.
    """
    sel = w > thresh
    idx = np.flatnonzero(sel)
    if len(idx) == 0:
        return 0.0, 0
    pts = cb[idx]
    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    adj = [set(np.flatnonzero(d[i] <= link)) - {i} for i in range(len(idx))]
    unseen = set(range(len(idx)))
    best_mass, best_n = 0.0, 0
    while unseen:
        root = unseen.pop()
        comp, queue = {root}, [root]
        while queue:
            u = queue.pop()
            for v in adj[u]:
                if v not in comp:
                    comp.add(v)
                    unseen.discard(v)
                    queue.append(v)
        mass = float(w[idx[list(comp)]].sum())
        if mass > best_mass:
            best_mass, best_n = mass, len(comp)
    return best_mass, best_n


BANK = {"high": {0: "noise_global_1.0", 1: "noise_global_1.0_s1",
                 2: "noise_global_1.0_s2"},
        "b0": {0: "baseline", 1: "baseline_s1", 2: "baseline_s2"}}
MSEQ = {"high": ("mpnn_highnoise", "mpnn_highnoise"), "b0": ("B4_mpnn", "b4")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--mpnn_i", type=int, default=0)
    a = ap.parse_args()

    z = np.load(RES / "correction_samples.npz")
    mp = pd.read_parquet(RES / "a2_mpnn_seqs.parquet")
    rows = []
    for parent in ("high", "b0"):
        marm, mtag = MSEQ[parent]
        for seed in (0, 1, 2):
            key = BANK[parent][seed]
            X_all = z[f"{key}_X"]
            for i in range(min(a.n, len(X_all))):
                X = np.asarray(X_all[i], dtype=np.float64)
                cb = my_virtual_cb(X)
                nb = my_burial(cb)
                exposed = nb <= NBR_CUT
                r = mp[(mp.arm == marm)
                       & (mp.tag == f"{mtag}_s{seed}_{i:02d}")
                       & (mp.mpnn_i == a.mpnn_i)]
                if not len(r):
                    continue
                for arm, seq in (("ld1", r.iloc[0].native_seq),
                                 ("mpnn", r.iloc[0].seq)):
                    row = dict(parent=parent, arm=arm, seed=seed, index=i,
                               L=len(seq),
                               exposed_frac=float(exposed.mean()),
                               nbr_mean=float(nb.mean()),
                               ala_frac=float(np.mean(
                                   [c == "A" for c in seq])),
                               pro_frac=float(np.mean(
                                   [c == "P" for c in seq])),
                               cys_frac=float(np.mean(
                                   [c == "C" for c in seq])))
                    for name, aset in SETS.items():
                        hyd = np.array([c in aset for c in seq])
                        sizes = my_single_linkage(cb, hyd & exposed)
                        row[f"lp_{name}"] = sizes[0] if sizes else 0
                        row[f"n_{name}"] = int((hyd & exposed).sum())
                    for sname, scale in SCALES.items():
                        w = np.array([scale.get(c, 0.0) for c in seq])
                        w = np.where(exposed, w, -9.9)   # exposed only
                        for th in (0.0, 0.5, 1.0):
                            m, k = weighted_patch(cb, w, th)
                            row[f"wmass_{sname}_{th}"] = m
                            row[f"wn_{sname}_{th}"] = k
                    rows.append(row)
            print(f"  {parent} seed {seed}: {len(rows)} rows", flush=True)

    df = pd.DataFrame(rows)
    df.to_parquet(RES / "a4_strictset.parquet", index=False)
    print(f"\nwrote results/a4_strictset.parquet ({len(df)})\n")
    report(df)


def boot(v, B=6000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return (np.nan, np.nan)
    m = rng.choice(v, (B, len(v)), replace=True).mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def report(df):
    print("=" * 104)
    print("SANITY: my from-scratch burial must match the frozen calibration "
          "(exposed_frac 0.5768)")
    print("=" * 104)
    for p, g in df.groupby("parent"):
        print(f"  {p:5s} exposed_frac {g.exposed_frac.mean():.4f}   "
              f"nbr_mean {g.nbr_mean.mean():.3f}")

    print("\n" + "=" * 104)
    print("COMPOSITION: the quantity the whole reversal turns on")
    print("=" * 104)
    print(f"  {'parent':6s} {'arm':5s} {'%ALA':>7s} {'%PRO':>7s} {'%CYS':>7s}")
    for (p, a_), g in df.groupby(["parent", "arm"], sort=False):
        print(f"  {p:6s} {a_:5s} {100 * g.ala_frac.mean():7.2f} "
              f"{100 * g.pro_frac.mean():7.2f} {100 * g.cys_frac.mean():7.2f}")
    print("  (claim under test: MPNN puts 14.3% ALA on high-noise vs 9.5% on "
          "default; crystals 7.8%)")

    print("\n" + "=" * 104)
    print("THE REPLICATION: combination (mpnn on high) MINUS B4 (mpnn on b0), "
          "per alphabet")
    print("=" * 104)
    hi = df[(df.parent == "high") & (df.arm == "mpnn")]
    b4 = df[(df.parent == "b0") & (df.arm == "mpnn")]
    print(f"  {'alphabet':14s} {'|set|':>5s} {'combo':>7s} {'B4':>7s} "
          f"{'difference':>11s} {'95% CI':>20s} {'sd':>6s} {'verdict':>10s}")
    for name in SETS:
        c, b = hi[f"lp_{name}"].values, b4[f"lp_{name}"].values
        d = c.mean() - b.mean()
        # unpaired: different backbones, so bootstrap the difference of means
        rng = np.random.default_rng(1)
        bs = (rng.choice(c, (6000, len(c))).mean(1)
              - rng.choice(b, (6000, len(b))).mean(1))
        lo, hi_ = np.percentile(bs, [2.5, 97.5])
        sd = np.sqrt((c.std() ** 2 + b.std() ** 2) / 2)
        v = "ZERO in CI" if lo <= 0 <= hi_ else ("combo WINS" if d > 0
                                                 else "combo LOSES")
        print(f"  {name:14s} {len(SETS[name]):5d} {c.mean():7.3f} "
              f"{b.mean():7.3f} {d:+11.3f} "
              f"[{lo:+7.3f},{hi_:+7.3f}] {sd:6.2f} {v:>10s}")
    print("\n  Claim under test: +3.100 under the 9-set, -0.167 under a strict "
          "6-set.")

    print("\n" + "=" * 104)
    print("S4: is a HYDROPHOBICITY-WEIGHTED patch better behaved?")
    print("=" * 104)
    print(f"  {'scale':18s} {'thresh':>7s} {'combo mass':>11s} {'B4 mass':>9s} "
          f"{'difference':>11s} {'95% CI':>20s} {'sign':>6s}")
    signs = []
    for sname in SCALES:
        for th in (0.0, 0.5, 1.0):
            k = f"wmass_{sname}_{th}"
            c, b = hi[k].values, b4[k].values
            d = c.mean() - b.mean()
            rng = np.random.default_rng(2)
            bs = (rng.choice(c, (6000, len(c))).mean(1)
                  - rng.choice(b, (6000, len(b))).mean(1))
            lo, hi_ = np.percentile(bs, [2.5, 97.5])
            signs.append(np.sign(d))
            print(f"  {sname:18s} {th:7.1f} {c.mean():11.3f} {b.mean():9.3f} "
                  f"{d:+11.3f} [{lo:+7.3f},{hi_:+7.3f}] "
                  f"{'+' if d > 0 else '-':>6s}")
    bin_signs = [np.sign(hi[f'lp_{n}'].mean() - b4[f'lp_{n}'].mean())
                 for n in SETS]
    print(f"\n  BINARY alphabets: signs {[int(s) for s in bin_signs]} -> "
          f"{'CONSISTENT' if len(set(bin_signs)) == 1 else 'INCONSISTENT'}")
    print(f"  WEIGHTED scales:  signs {[int(s) for s in signs]} -> "
          f"{'CONSISTENT' if len(set(signs)) == 1 else 'INCONSISTENT'}")
    print("  S4 predicted: weighted CONSISTENT, binary INCONSISTENT.")


if __name__ == "__main__":
    main()
