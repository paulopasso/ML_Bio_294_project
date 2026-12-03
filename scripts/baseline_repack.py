"""BASELINE: discrete chi1 rotamer repacking, the conventional alternative.

The brief requires knowing whether operating in LATENT space offers any
genuine advantage over conventional side-chain repacking. No repacker is
installed here (no PyRosetta, SCWRL or FASPR), so this is a minimal
reimplementation of the standard IDEA -- rigid chi1 rotation to discrete
rotamer wells, greedily chosen to minimise steric clashes -- and it must be
read as a FLOOR for that family of methods, not as SCWRL's performance.

It is deliberately favourable to the baseline in one way that matters: it
optimises the SAME near-clash quantity the evaluation reports. A method that
directly minimises the metric should beat a generic latent correction on that
metric, so if the latent correction wins anyway that is meaningful, and if it
loses, the honest conclusion is that latent space buys nothing here.

Second metric, to catch the obvious cheat: rotamer plausibility. Driving side
chains away from each other into strained, non-rotameric chi1 reduces clashes
while making the structure less protein-like, so mean distance to the nearest
rotamer well is reported alongside.

    .venv/bin/python scripts/baseline_repack.py --passes 3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from laprot import knob  # noqa: E402
from laprot.constants import AA3, ATOM37, ATOM37_INDEX, CHI_ATOMS  # noqa: E402
from laprot.features import chi_angles, dihedral  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diag_packing2 import pairs  # noqa: E402

RES = Path("results")
iN, iCA, iC, iCB, iO = (ATOM37_INDEX[a] for a in ("N", "CA", "C", "CB", "O"))
BACKBONE = {iN, iCA, iC, iO}
WELLS = np.array([-60.0, 180.0, 60.0])
# chi1 rotates everything DISTAL to CB; CB itself lies on the rotation axis
DISTAL = [k for k, a in enumerate(ATOM37)
          if k not in BACKBONE and k != iCB and a != "OXT"]


def rotate_about(axis, origin, pts, deg):
    """Rodrigues rotation of `pts` about the line (origin, axis)."""
    u = axis / (np.linalg.norm(axis) + 1e-12)
    th = np.radians(deg)
    p = pts - origin
    return (origin + p * np.cos(th) + np.cross(u, p) * np.sin(th)
            + u * (p @ u)[:, None] * (1 - np.cos(th)))


def clash_score(X, am, i, movable, cutoff: float = 3.0) -> float:
    """Sum of (cutoff - d) over contacts between residue i's side chain and
    every atom of every residue that is not i or a covalent neighbour."""
    if not len(movable):
        return 0.0
    L = len(am)
    others = np.ones(L, dtype=bool)
    others[max(0, i - 1):min(L, i + 2)] = False
    if not others.any():
        return 0.0
    P = X[i, movable]
    Q = X[others][am[others]]
    if not len(Q):
        return 0.0
    d = np.linalg.norm(P[:, None] - Q[None], axis=-1)
    v = cutoff - d
    return float(v[v > 0].sum())


def repack(X, am, aa, passes: int, rng) -> np.ndarray:
    X = X.copy()
    names = np.array([AA3[int(a)] if int(a) < len(AA3) else "GLY" for a in aa],
                     dtype=object)
    L = len(aa)
    # ALA and GLY are KEYS of CHI_ATOMS with an empty list, so membership
    # alone is not enough: they have no chi1 to rotate.
    cand = [i for i in range(L)
            if CHI_ATOMS.get(names[i]) and am[i, iCB]
            and am[i, [ATOM37_INDEX[n] for n in CHI_ATOMS[names[i]][0]]].all()]
    for _ in range(passes):
        for i in rng.permutation(cand):
            i = int(i)
            mv = [k for k in DISTAL if am[i, k]]
            if not mv:
                continue
            idx = [ATOM37_INDEX[n] for n in CHI_ATOMS[names[i]][0]]
            cur = float(dihedral(X[i, idx][None])[0])
            best, best_s = None, clash_score(X, am, i, mv)
            for w in WELLS:
                trial = X.copy()
                trial[i, mv] = rotate_about(X[i, iCB] - X[i, iCA], X[i, iCB],
                                            X[i, mv], w - cur)
                s = clash_score(trial, am, i, mv)
                if s < best_s - 1e-9:
                    best, best_s = trial[i, mv].copy(), s
            if best is not None:
                X[i, mv] = best
    return X


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--near", type=float, default=3.0)
    args = ap.parse_args()

    # openfold lives in vendor/, and only _add_paths() puts it on sys.path.
    # Every other script here instantiates the Autoencoder first, which does
    # that as a side effect; this one needs no model, so it must ask.
    from laprot.encoder import _add_paths
    _add_paths()
    from openfold.np import residue_constants as rc
    rng = np.random.default_rng(0)
    rows = []
    bank = knob.load_bank(RES / "knob_samples.npz")
    for n, s in enumerate(bank, 1):
        aa, X0 = s["aa"], s["X"]
        am = rc.restype_atom37_mask[np.clip(aa, 0, 20)].astype(bool)
        names = np.array([AA3[int(a)] for a in aa], dtype=object)
        X1 = repack(X0, am, aa, args.passes, rng)
        for tag, X in (("generated", X0), ("repacked", X1)):
            pr = pairs(X, am, aa)
            if pr.empty:
                continue
            pr["near"] = pr.dmin < args.near
            pr["cb_bin"] = pd.cut(pr.cb, [0, 5, 6, 7, 8],
                                  labels=["<5", "5-6", "6-7", "7-8"])
            chi1 = chi_angles(X, am, names)[:, 0]
            ok = np.isfinite(chi1)
            well = float(np.mean([knob.rotamer_well_distance(float(c))
                                  for c in chi1[ok]])) if ok.any() else np.nan
            for (cb, nb), g in pr.groupby(["cb_bin", "nbig"], observed=True):
                rows.append(dict(sample=s["tag"], arm=tag, cb_bin=str(cb),
                                 nbig=int(nb), near=float(g.near.mean()),
                                 n_pairs=len(g), well_dist=well))
        if n % 20 == 0:
            print(f"  {n}/{len(bank)} samples", flush=True)

    df = pd.DataFrame(rows)
    df.to_parquet(RES / "baseline_repack.parquet", index=False)
    print(f"\nwrote results/baseline_repack.parquet: {len(df)} rows\n")

    pk = pd.read_parquet(RES / "diag_packing_pairs.parquet")
    w = (pk[pk["pop"] == "experimental"]
         .groupby(["cb_bin", "nbig"], observed=True).size())
    w.index = pd.MultiIndex.from_tuples([(str(a), int(b)) for a, b in w.index])
    w = w / w.sum()

    def weighted(sub):
        r = sub.groupby(["cb_bin", "nbig"]).near.mean()
        c = r.index.intersection(w.index)
        return float((r[c] * w[c]).sum() / w[c].sum())

    print("=== stratum-weighted near-clash rate (crystal baseline 0.0225) ===")
    for arm in ("generated", "repacked"):
        sub = df[df.arm == arm]
        print(f"  {arm:10s} {weighted(sub):.4f}   "
              f"mean distance to nearest chi1 well "
              f"{sub.groupby('sample').well_dist.first().mean():.1f} deg")
    # paired over proteins
    a = np.array([weighted(df[(df.arm == "repacked") & (df["sample"] == t)])
                  for t in df["sample"].unique()])
    b = np.array([weighted(df[(df.arm == "generated") & (df["sample"] == t)])
                  for t in df["sample"].unique()])
    d = a - b
    bs = np.array([np.mean(rng.choice(d, len(d), replace=True))
                   for _ in range(4000)])
    print(f"\n  paired repacked - generated = {d.mean():+.4f}  "
          f"[{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]  "
          f"({len(d)} proteins)")


if __name__ == "__main__":
    main()
