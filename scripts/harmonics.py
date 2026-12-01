#!/usr/bin/env python
"""At what angular FREQUENCY does the latent respond to rotation?

Sections 1 and 1b leave one thing unresolved. We know `z` depends strongly on
the global frame (87% drift), that it is not an SO(3) representation (best
linear rho(R) reaches R^2 = 0.614, and there is no vector block), and that
~59% of its bits go on pose. But `scripts/redundancy.py` finds the pose
deviation is only ~13% predictable from the residue's own backbone frame, even
with degree-3 polynomial features. Something is carrying the rotation
dependence that a low-order function of the local frame cannot express.

This measures it without assuming a functional form. Rotate the structure
about a FIXED axis through a full turn and watch z(theta). Because theta is a
closed circle, the Fourier spectrum of z(theta) is exactly the decomposition
of the code's rotation response into angular frequencies:

  * frequency 0      -- the rotation-invariant part
  * frequency 1      -- the part a LINEAR map in the rotation can express
  * frequency k >= 2 -- higher harmonics, reachable only by degree >= k
                        polynomials in the frame entries

So this predicts the other two results rather than restating them: the
combined f = 0, 1 share should land near section 1's R^2 = 0.614 (a linear
rho(R) spans exactly those frequencies), and power above f = 3 explains why
redundancy.py's degree-3 ceiling is where it is. A decaying spectrum also
confirms z(theta) is smooth -- i.e. that the within-residue spread in 1b is
systematic pose encoding and not encoder jitter.

    python scripts/harmonics.py --n 2 --axes 3 --steps 128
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
from laprot.encoder import LATENT_DIM, Autoencoder
from laprot.features import load_atom37
from laprot.rotations import rodrigues


def top2_share(B: np.ndarray) -> tuple[float, np.ndarray, int, float]:
    """How much of the averaged oscillation-plane projector lives in 2-d.

    `B[i]` is residue i's first-harmonic response as an (8, 2) real matrix, so
    its column span is the plane that residue oscillates in. Averaging the
    orthogonal projectors onto those planes gives a matrix whose top-2
    eigenvalue share is 1 when every residue shares one plane and 2/8 = 0.25
    when the planes are independent and N is large.

    Returns (top-2 share, eigenvalues, pairs used, median s2/s1 of the planes).
    The last is a health check: QR of a rank-deficient B returns an arbitrary
    second column, so a plane that is really a line would contribute a
    direction with no meaning.
    """
    proj = np.zeros((LATENT_DIM, LATENT_DIM))
    keep, conds = 0, []
    for b in B:
        sv = np.linalg.svd(b, compute_uv=False)
        if sv[0] < 1e-12:
            continue
        conds.append(sv[1] / sv[0])
        Q, _ = np.linalg.qr(b)                            # (8, 2) orthonormal
        proj += Q @ Q.T
        keep += 1
    proj /= max(keep, 1)
    ev = np.sort(np.linalg.eigvalsh(proj))[::-1]
    return (float(ev[:2].sum() / ev.sum()), ev, keep,
            float(np.median(conds)) if conds else np.nan)


def random_planes(n: int, rng) -> np.ndarray:
    """n independent random 2-planes in the latent, as (n, 8, 2) matrices."""
    return rng.normal(size=(n, LATENT_DIM, 2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures", type=Path, default=Path("data/structures"))
    ap.add_argument("--ckpt", type=Path, default=Path("checkpoints/AE1_ucond_512.ckpt"))
    ap.add_argument("--n", type=int, default=2, help="proteins")
    ap.add_argument("--axes", type=int, default=3, help="random rotation axes each")
    ap.add_argument("--steps", type=int, default=128, help="theta samples per turn")
    ap.add_argument("--residues", type=int, default=24,
                    help="residues sampled per protein")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--null-sims", type=int, default=2000,
                    help="simulations for the independent-planes null")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ae = Autoencoder(str(args.ckpt))
    rng = np.random.default_rng(args.seed)
    paths = sorted(args.structures.glob("*.pdb"))[: args.n]
    thetas = np.arange(args.steps) * 2 * np.pi / args.steps

    spectra, dc_rel, planes = [], [], []
    for p in paths:
        st = load_atom37(p)
        coords, mask = np.nan_to_num(st["coords"]), st["mask"]
        aa = np.array([AA_INDEX[r] for r in st["resname"]])
        pick = rng.choice(len(aa), size=min(args.residues, len(aa)), replace=False)

        for a in range(args.axes):
            u = rng.normal(size=3)
            Z = np.stack([ae.encode(coords @ rodrigues(u, t).T, mask, aa,
                                    st["resseq"])["mean"][pick]
                          for t in thetas])                 # (steps, R, 8)
            # power per angular frequency, per (residue, latent dim)
            C = np.fft.rfft(Z, axis=0) / args.steps
            P = np.abs(C) ** 2
            # fold the negative frequencies onto the positive ones. The DC bin
            # has no partner, and for an even number of samples neither does
            # the Nyquist bin -- doubling it would double-count.
            hi = len(C) - 1 if args.steps % 2 == 0 else len(C)
            P[1:hi] *= 2.0
            spectra.append(P)
            # First-harmonic response per residue, as an 8x2 real matrix.
            # z(theta) = c0 + 2 Re(C1 e^{i theta})
            #          = c0 + 2 (Re C1) cos theta - 2 (Im C1) sin theta
            B = np.stack([2 * C[1].real, -2 * C[1].imag], axis=-1)  # (R, 8, 2)
            planes.append(B)
            # size of the varying part relative to the mean latent magnitude
            dc_rel.append(np.sqrt(P[1:].sum(0)) / np.maximum(np.abs(C[0]), 1e-30))
        print(f"  {p.stem}: {args.axes} axes x {args.steps} orientations")

    P = np.concatenate([s.reshape(s.shape[0], -1) for s in spectra], axis=1)
    np.save(args.out / "harmonics_power.npy", P)

    # POOLED spectrum: total power per frequency over total power. The mean of
    # per-curve shares is NOT the right statistic -- it weights a channel with
    # negligible power the same as a dominant one, which inflates the f=0
    # share (most channels barely move, a few move a lot).
    pooled = P.sum(1) / P.sum()
    # and the shape of the part that actually moves, with the DC removed
    resp = P[1:].sum(1) / P[1:].sum()

    rows = [dict(frequency=f, pooled_share=float(pooled[f]),
                 pooled_cumulative=float(pooled[: f + 1].sum()),
                 response_share=float(resp[f - 1]) if f >= 1 else np.nan)
            for f in range(len(pooled))]
    pd.DataFrame(rows).to_csv(args.out / "harmonics.csv", index=False)

    print(f"\n{P.shape[1]:,} (residue, latent-dim, axis) curves "
          f"x {args.steps} orientations per turn\n")
    print("pooled angular frequency spectrum of z(theta):")
    for f in range(min(9, len(pooled))):
        bar = "#" * int(round(pooled[f] * 60))
        print(f"  f={f}: {pooled[f]:7.2%}  cum {pooled[:f+1].sum():6.2%}  {bar}")
    print(f"  f>=9: {pooled[9:].sum() if len(pooled) > 9 else 0.0:7.2%}")

    print("\nof the ROTATION-VARYING power alone (f >= 1):")
    for f in range(1, min(7, len(pooled))):
        bar = "#" * int(round(resp[f - 1] * 60))
        print(f"  f={f}: {resp[f-1]:7.2%}  cum {resp[:f].sum():6.2%}  {bar}")

    print(f"\nf=0 (rotation-invariant)         : {pooled[0]:.2%}")
    print(f"f=1 share of the varying part     : {resp[0]:.2%}"
          f"   <- a LINEAR map in the rotation spans exactly f<=1")
    print(f"f<=3 share of the varying part    : {resp[:3].sum():.2%}"
          f"   <- redundancy.py's degree-3 design spans f<=3")
    print(f"f>=4 share of the varying part    : {resp[3:].sum():.2%}")
    print(f"\nvarying part / mean |z| per channel (median): "
          f"{np.median(np.concatenate([d.ravel() for d in dc_rel])):.3f}")

    # ---- is the oscillation plane SHARED across residues? --------------
    # f=1 dominance is necessary but NOT sufficient for a vector block. For a
    # fixed axis, a genuine l=1 triplet confines the oscillation to ONE 2-d
    # subspace of the latent -- the vector block's span -- so every residue
    # must oscillate in the same plane, differing only in amplitude and phase.
    # Averaging the per-residue projectors tests exactly that: a shared plane
    # gives two eigenvalues of 1 and six of 0; independent planes give 2/8 =
    # 0.25 everywhere.
    B = np.concatenate(planes, axis=0)                    # (N, 8, 2)
    np.save(args.out / "harmonics_planes.npy", B)
    shared, ev, keep, cond = top2_share(B)

    # The 0.25 floor is the INFINITE-sample value for independent planes. With
    # a few hundred pairs the average projector is noisy and its top-2 share
    # sits well above 0.25, so the measured number has to be read against a
    # finite-sample null at the same N -- otherwise any N this small "proves"
    # alignment. The ceiling is simulated too, as a scale check.
    rng2 = np.random.default_rng(args.seed + 1)
    null = np.array([top2_share(random_planes(keep, rng2))[0]
                     for _ in range(args.null_sims)])
    one = np.linalg.qr(rng2.normal(size=(LATENT_DIM, 2)))[0]
    ceil = top2_share(np.repeat(one[None], keep, axis=0))[0]

    print(f"\nshared-plane test over {keep:,} residue-axis pairs")
    print(f"  mean projector eigenvalues: {np.round(ev, 3)}")
    print(f"  measured top-2 share : {shared:.4f}")
    print(f"  null, independent    : {null.mean():.4f} +/- {null.std():.4f}"
          f"   ({args.null_sims} simulations at N={keep})")
    print(f"  ceiling, one plane   : {ceil:.4f}")
    print(f"  => {(shared - null.mean()) / max(null.std(), 1e-12):.1f} sd above"
          f" the null, and {(shared - null.mean()) / (ceil - null.mean()):.1%}"
          f" of the way to a common subspace")
    print(f"  (median conditioning of the per-residue plane, s2/s1: {cond:.3f};"
          " near 0 would mean\n   the 'plane' is really a line and its second"
          " axis is numerical noise)")
    pd.DataFrame([dict(n_pairs=keep, top2_share=shared,
                       null_mean=float(null.mean()), null_sd=float(null.std()),
                       null_sims=args.null_sims, ceiling=ceil,
                       sd_above_null=float((shared - null.mean())
                                           / max(null.std(), 1e-12)),
                       frac_of_way=float((shared - null.mean())
                                         / (ceil - null.mean())),
                       median_plane_cond=cond,
                       **{f"ev{i}": float(ev[i]) for i in range(LATENT_DIM)})
                  ]).to_csv(args.out / "harmonics_planes.csv", index=False)
    print(f"wrote {args.out/'harmonics.csv'}, {args.out/'harmonics_planes.csv'}")


if __name__ == "__main__":
    main()
