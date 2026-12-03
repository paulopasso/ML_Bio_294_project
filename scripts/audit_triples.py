#!/usr/bin/env python
"""Higher-order (3-body) side-chain coordination.

Same construction as the pair statistic in diag_coordination.py, lifted to
triples: 3 residues mutually within 8 A CB-CB with pairwise |i-j| >= 3,
**27** chi1 well combinations enumerated by rigid rotation with the backbone
and all three identities fixed, scored by TOTAL pairwise overlap below 3.2 A,
alternatives drawn from the arm's own marginals. Independence gives 0.5.

The comparison that matters is not C3 alone. Summed pairwise overlap is, by
construction, a pairwise quantity, so a model that coordinates pairs perfectly
would already score well on it. What is informative is C3 measured against C2
**on the same triples**: if generated proteins lose disproportionately more C3
than C2, higher-order structure is being lost beyond the pairwise part. If the
two deficits match, there is no evidence of a distinct 3-body failure.

Triples are capped per protein with a fixed seed, because their number grows
steeply with density and would otherwise weight large dense proteins heavily.

    .venv/bin/python scripts/audit_triples.py --max-triples 250
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from laprot import knob  # noqa: E402
from laprot.constants import AA3, AA_INDEX, ATOM37_INDEX  # noqa: E402
from laprot.encoder import Autoencoder, _add_paths  # noqa: E402
from laprot.features import chi_angles, load_atom37, rotamer_state  # noqa: E402

_add_paths()
from diag_coordination import (marginals, rotamer_capable,  # noqa: E402
                               states_table, well_coords)
from exp_coordination_fix import optimise  # noqa: E402
from openfold.np import residue_constants as rc  # noqa: E402

RES = Path("results")
iCA, iCB = ATOM37_INDEX["CA"], ATOM37_INDEX["CB"]
CLASH_CUT, CB_CUT, SEQ_SEP = 3.2, 8.0, 3
WI = {"m": 0, "t": 1, "p": 2}


def pen(A, B) -> float:
    d = np.linalg.norm(A[:, None] - B[None], axis=-1)
    v = CLASH_CUT - d
    return float(v[v > 0].sum())


def triple_stats(X, am, aa, marg, max_triples, rng) -> pd.DataFrame:
    names = np.array([AA3[int(a)] if int(a) < len(AA3) else "GLY" for a in aa],
                     dtype=object)
    L = len(aa)
    cap = rotamer_capable(names, am)
    state = rotamer_state(chi_angles(X, am, names)[:, 0])
    ok = np.array([cap[i] and state[i] in WI and names[i] in marg
                   for i in range(L)])
    cb = np.where(am[:, iCB][:, None], X[:, iCB], X[:, iCA])
    d_cb = np.linalg.norm(cb[:, None] - cb[None], axis=-1)

    idx = np.flatnonzero(ok)
    adj = {i: set(int(j) for j in idx
                  if j != i and d_cb[i, j] < CB_CUT and abs(int(j) - i) >= SEQ_SEP)
           for i in idx}
    tri = []
    for i in idx:
        nb = sorted(adj[int(i)])
        for a, b in itertools.combinations([j for j in nb if j > i], 2):
            if b in adj[a]:
                tri.append((int(i), int(a), int(b)))
    if not tri:
        return pd.DataFrame()
    if len(tri) > max_triples:
        tri = [tri[k] for k in rng.choice(len(tri), max_triples, replace=False)]

    cache = {}
    rows = []
    for t in tri:
        for k in t:
            if k not in cache:
                cache[k] = well_coords(X, am, names, k)
        if any(cache[k][0] is None for k in t):
            continue
        P = [cache[k][0] for k in t]
        # 27 combinations, scored by total pairwise overlap
        S = np.zeros((3, 3, 3))
        for a in range(3):
            for b in range(3):
                ab = pen(P[0][a], P[1][b])
                for c in range(3):
                    S[a, b, c] = ab + pen(P[0][a], P[2][c]) + pen(P[1][b], P[2][c])
        o = tuple(WI[state[k]] for k in t)
        obs = S[o]
        if S.max() <= 1e-9 or np.ptp(S) <= 1e-9:
            continue                      # choice carries no steric information
        W = np.einsum("i,j,k->ijk", *[marg[names[k]] for k in t])
        worse = (S > obs + 1e-9).astype(float) + 0.5 * (np.abs(S - obs) <= 1e-9)
        C3 = float((W * worse).sum() / W.sum())

        # the same quantity for each constituent PAIR, on this same triple
        c2 = []
        for (u, v) in ((0, 1), (0, 2), (1, 2)):
            Sp = np.array([[pen(P[u][a], P[v][b]) for b in range(3)]
                           for a in range(3)])
            if Sp.max() <= 1e-9 or np.ptp(Sp) <= 1e-9:
                continue
            op = Sp[o[u], o[v]]
            Wp = np.outer(marg[names[t[u]]], marg[names[t[v]]])
            wp = ((Sp > op + 1e-9).astype(float)
                  + 0.5 * (np.abs(Sp - op) <= 1e-9))
            c2.append(float((Wp * wp).sum() / Wp.sum()))
        rows.append(dict(C3=C3, C2=float(np.mean(c2)) if c2 else np.nan,
                         n_pairs_contended=len(c2)))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proteins", type=int, default=105)
    ap.add_argument("--max-triples", type=int, default=250)
    ap.add_argument("--crystal", type=Path, default=Path("data/crystal"))
    args = ap.parse_args()

    ae = Autoencoder("checkpoints/AE1_ucond_512.ckpt")
    rng = np.random.default_rng(0)
    arms: dict[str, list] = {k: [] for k in
                             ("experimental", "ae_recon", "generated",
                              "repacked", "exp_independent")}
    for n, p in enumerate(sorted(args.crystal.glob("*.pdb"))[:args.proteins], 1):
        try:
            st = load_atom37(p)
        except Exception:
            continue
        L = len(st["resname"])
        if not 40 <= L <= 320:
            continue
        aa = np.array([AA_INDEX.get(r, 20) for r in st["resname"]])
        if (aa >= 20).any():
            continue
        X, M = np.nan_to_num(st["coords"]), st["mask"]
        arms["experimental"].append((p.stem, X, M, aa))
        z = ae.encode(X, M, aa, st["resseq"])["mean"]
        d = ae.decode(z, (X[:, iCA] - X[:, iCA].mean(0)) / 10.0)
        arms["ae_recon"].append((p.stem, d["coords_ang"], d["atom_mask"],
                                 d["aatype"]))
        if n % 25 == 0:
            print(f"  crystals {n}", flush=True)

    for s in knob.load_bank(RES / "knob_samples.npz"):
        am = rc.restype_atom37_mask[np.clip(s["aa"], 0, 20)].astype(bool)
        arms["generated"].append((s["tag"], s["X"], am, s["aa"]))
        arms["repacked"].append(
            (s["tag"], optimise(s["X"], am, s["aa"], 3, 0.0, rng), am, s["aa"]))

    expm = marginals([states_table(X, M, aa)
                      for _, X, M, aa in arms["experimental"]])
    for pid, X, M, aa in arms["experimental"]:
        names = np.array([AA3[int(a)] for a in aa], dtype=object)
        Xi = X.copy()
        for i in np.flatnonzero(rotamer_capable(names, M)):
            pr = expm.get(names[i])
            if pr is None:
                continue
            P, mv = well_coords(X, M, names, int(i))
            if P is not None:
                Xi[i, mv] = P[rng.choice(3, p=pr)]
        arms["exp_independent"].append((pid, Xi, M, aa))

    margs = {a: marginals([states_table(X, M, aa) for _, X, M, aa in items])
             for a, items in arms.items()}
    out = []
    for arm, items in arms.items():
        r = np.random.default_rng(0)
        for pid, X, M, aa in items:
            d = triple_stats(X, M, aa, margs[arm], args.max_triples, r)
            if len(d):
                d["arm"], d["pid"] = arm, pid
                out.append(d)
        print(f"  {arm} done", flush=True)
    df = pd.concat(out, ignore_index=True)
    df.to_parquet(RES / "audit_triples.parquet", index=False)
    print(f"\nwrote results/audit_triples.parquet: {len(df):,} triples\n")

    rng2 = np.random.default_rng(1)
    print(f"{'arm':16s} {'C3':>18s} {'C2 (same triples)':>20s}  triples")
    est = {}
    for arm in arms:
        g = df[df.arm == arm]
        if not len(g):
            continue
        p3 = g.groupby("pid").C3.mean().to_numpy()
        p2 = g.groupby("pid").C2.mean().to_numpy()
        est[arm] = (p3, p2)
        def ci(v):
            b = np.array([np.mean(rng2.choice(v, len(v), replace=True))
                          for _ in range(4000)])
            return np.percentile(b, [2.5, 97.5])
        l3, h3 = ci(p3)
        l2, h2 = ci(p2[np.isfinite(p2)])
        print(f"{arm:16s} {p3.mean():.4f} [{l3:.4f},{h3:.4f}] "
              f"{np.nanmean(p2):.4f} [{l2:.4f},{h2:.4f}]  {len(g):,}")

    if "exp_independent" in est and "experimental" in est:
        n3 = est["exp_independent"][0].mean()
        n2 = np.nanmean(est["exp_independent"][1])
        e3 = est["experimental"][0].mean() - n3
        e2 = np.nanmean(est["experimental"][1]) - n2
        print(f"\nnull: C3 {n3:.4f}, C2 {n2:.4f}")
        print(f"{'arm':16s} {'% of natural C3':>16s} {'% of natural C2':>16s}")
        for arm in ("experimental", "ae_recon", "generated", "repacked"):
            if arm not in est:
                continue
            d3 = 100 * (est[arm][0].mean() - n3) / e3
            d2 = 100 * (np.nanmean(est[arm][1]) - n2) / e2
            print(f"{arm:16s} {d3:15.1f}% {d2:15.1f}%")
        print("\nIf %C3 ~ %C2 for `generated`, there is no evidence of a "
              "3-body\nfailure distinct from the pairwise one.")


if __name__ == "__main__":
    main()
