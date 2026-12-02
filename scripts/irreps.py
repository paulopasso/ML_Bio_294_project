#!/usr/bin/env python
"""Is the latent an SO(3) representation, and if so which irreps?

Two questions, in order, because the second only means something if the first
answers yes.

1. **Is z even a linear representation?** Rotating the structure by R should
   send z to rho(R) z for some 8x8 matrix rho(R). We fit the best such map and
   report how much of the variation it explains. If that is low, z is only
   approximately equivariant and no exact irrep decomposition exists.

   What is fitted is the best AFFINE map -- the design matrix is [z0, 1], so
   rho absorbs a constant offset. That is deliberate and conservative: an
   affine map is strictly more expressive than a linear one, so a low R^2 here
   rules out a linear representation a fortiori. But the reported R^2 is not
   the linear-map R^2, and the two should not be quoted as the same thing.

2. **Which irreps?** The decoder pullback metric is a metric, so it transforms
   by the INVERSE TRANSPOSE: M -> rho(R)^-T M rho(R)^-1. That equals the
   conjugation rho M rho^T only when rho is ORTHOGONAL, and nothing here
   forces it to be -- a representation similar to an orthogonal one by a
   non-orthogonal change of basis is still a representation, and would break
   the eigenvalue degeneracy while remaining perfectly equivariant. So this
   test carries a hidden premise, and it is stated rather than hidden:

       IF rho(R) is orthogonal, THEN the orientation-averaged metric commutes
       with rho, and by Schur's lemma it is scalar on each irrep block: an
       l=0 block contributes one eigenvalue, an l=1 block contributes three
       EQUAL eigenvalues.

   Degeneracies in the averaged spectrum then read the decomposition off
   directly. With a + 3b = 8 the only options are 8 scalars, 5 scalars + 1
   vector, or 2 scalars + 2 vectors.

   Test 1 does not need the premise: it rules out ANY linear (indeed any
   affine) rho, orthogonal or not, and that alone settles the question this
   script was written to answer. Test 2 is corroboration, conditional on the
   premise above.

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

from laprot.rotations import random_rotation
from laprot.constants import AA_INDEX
from laprot.encoder import Autoencoder
from laprot.features import load_atom37
from laprot.jacobian import latent_jacobian, pullback_metric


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
        # [z0, 1] makes this the best AFFINE map, not the best linear one;
        # see the docstring. Conservative in the direction that matters.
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
