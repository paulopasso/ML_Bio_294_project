#!/usr/bin/env python
"""Is the latent an SO(3) representation, and if so which irreps?

Two questions, in order, because the second only means something if the first
answers yes.

1. **Is z even a linear representation?** Rotating the structure by R should
   send z to rho(R) z for some 8x8 matrix rho(R). We fit the best such map and
   report how much of the variation it explains. If that is low, z is only
   approximately equivariant and no exact irrep decomposition exists.

2. **Which irreps?** The decoder pullback metric transforms by conjugation,
   M -> rho(R) M rho(R)^T, so its average over uniformly random orientations
   commutes with rho. By Schur's lemma the orientation-averaged metric is then
   scalar on each irrep block: an l=0 block contributes one eigenvalue, an l=1
   block contributes three EQUAL eigenvalues. Degeneracies in the averaged
   spectrum therefore read the decomposition off directly.

   With a + 3b = 8 the only options are 8 scalars, 5 scalars + 1 vector, or
   2 scalars + 2 vectors.

    python scripts/irreps.py --proteins 4 --per-protein 2 --rotations 48
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from laprot.constants import AA_INDEX
from laprot.encoder import Autoencoder
from laprot.features import load_atom37
from laprot.jacobian import latent_jacobian, pullback_metric


def random_rotation(rng) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures", type=Path, default=Path("data/structures"))
    ap.add_argument("--ckpt", type=Path, default=Path("checkpoints/AE1_ucond_512.ckpt"))
    ap.add_argument("--proteins", type=int, default=4)
    ap.add_argument("--per-protein", type=int, default=2)
    ap.add_argument("--rotations", type=int, default=48)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ae = Autoencoder(str(args.ckpt))
    rng = np.random.default_rng(0)
    rots = [random_rotation(rng) for _ in range(args.rotations)]

    r2s, Msym, Mraw = [], [], []
    for path in sorted(args.structures.glob("*.pdb"))[: args.proteins * 4]:
        st = load_atom37(path)
        L = len(st["resname"])
        if not 60 <= L <= 160:
            continue
        aa = np.array([AA_INDEX[r] for r in st["resname"]])
        X, M = np.nan_to_num(st["coords"]), st["mask"]
        z0 = ae.encode(X, M, aa, st["resseq"])["mean"]
        A = np.hstack([z0, np.ones((L, 1))])
        picks = rng.choice(np.flatnonzero(M[:, :4].all(1)),
                           size=args.per_protein, replace=False)
        acc = {int(i): [] for i in picks}

        for R in rots:
            Xr = X @ R.T
            zr = ae.encode(Xr, M, aa, st["resseq"])["mean"]
            sol, *_ = np.linalg.lstsq(A, zr, rcond=None)
            pred = A @ sol
            r2s.append(1 - ((zr - pred) ** 2).sum() / ((zr - zr.mean(0)) ** 2).sum())
            ca = Xr[:, 1, :] * 0.1
            ca = ca - ca.mean(0)
            for i in picks:
                J = latent_jacobian(ae, zr, ca, int(i))
                acc[int(i)].append(pullback_metric(J, int(i), M))
        for i, Ms in acc.items():
            Msym.append(np.mean(Ms, axis=0))
            Mraw.append(Ms[0])
        if len(Msym) >= args.proteins * args.per_protein:
            break

    r2s = np.array(r2s)
    print(f"{len(Msym)} residues x {args.rotations} orientations\n")
    print("=== 1. is z a linear SO(3) representation at all? ===")
    print(f"best 8x8 linear map z -> z(rotated):  R^2 = {r2s.mean():.3f} "
          f"(min {r2s.min():.3f}, max {r2s.max():.3f})")
    print("1.00 would mean exactly equivariant. Anything well below it means the")
    print("rep is approximate, so an irrep decomposition can only be approximate.\n")

    print("=== 2. orientation-averaged pullback metric: look for degeneracies ===")
    S = np.mean(Msym, axis=0)
    w = np.linalg.eigvalsh(S)[::-1]
    w_raw = np.linalg.eigvalsh(np.mean(Mraw, axis=0))[::-1]
    print(f"{'k':>3}{'single orientation':>21}{'orientation-averaged':>23}{'gap to next':>13}")
    for k in range(8):
        gap = (w[k] - w[k + 1]) / w[k] if k < 7 else np.nan
        print(f"{k:>3}{w_raw[k]:>21.4f}{w[k]:>23.4f}"
              + (f"{gap:>12.1%}" if k < 7 else f"{'—':>13}"))

    print("\nwhat each hypothesis predicts (equal eigenvalues inside a vector block):")
    for a, b, name in [(8, 0, "8 scalars, no vector"),
                       (5, 1, "5 scalars + 1 vector"),
                       (2, 2, "2 scalars + 2 vectors")]:
        # best grouping cost: variance within the b triplets of 3 adjacent eigenvalues
        best = np.inf
        idx = list(range(8))
        if b == 0:
            best = 0.0
        elif b == 1:
            for s in range(6):
                g = w[s:s + 3]
                best = min(best, float(np.std(g) / np.mean(g)))
        else:
            for s1 in range(6):
                for s2 in range(6):
                    if abs(s1 - s2) < 3:
                        continue
                    g1, g2 = w[s1:s1 + 3], w[s2:s2 + 3]
                    c = float(np.std(g1) / np.mean(g1) + np.std(g2) / np.mean(g2)) / 2
                    best = min(best, c)
        print(f"  {name:<24} best within-triplet spread: "
              + ("n/a (no constraint)" if b == 0 else f"{best:.1%}"))
    print("\nA genuine vector block should show a within-triplet spread near 0%.")
    pd.DataFrame({"k": range(8), "single_orientation": w_raw,
                  "orientation_averaged": w}).to_csv(
        args.out / "irrep_spectrum.csv", index=False)


if __name__ == "__main__":
    main()
