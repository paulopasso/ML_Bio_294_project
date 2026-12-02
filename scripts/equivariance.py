#!/usr/bin/env python
"""Is the latent code invariant, frame-dependent, or neither?

(Named before we knew the answer. It is frame-dependent but NOT an SO(3)
representation -- see scripts/irreps.py, which rules out equivariance, and
scripts/harmonics.py, which measures the frequency content of z(theta).)

The encoder consumes ABSOLUTE atom37 coordinates, so there is no architectural
reason for z to be rotation-invariant -- and it is not. This matters for every
other analysis: if z holds geometry in the global frame, then rotation-invariant
properties (chi1, secondary structure) cannot be linear functions of z, while
frame-independent ones (residue identity) can. That is the explanation for the
accessibility ladder.

A DRIFT WITHOUT A CEILING IS NOT A MEASUREMENT. "Rotation moves z by 85.8% of
its own magnitude" was reported here for a long time with nothing to read it
against, and it invites the conclusion that rotation destroys the code. So the
scramble null is computed alongside: replace each residue's code with another
residue's and measure the same drift. That is what total destruction costs. For
zero-mean independent codes it tends to sqrt(2) = 141.4% of |z|, and measured
here it is 139.6% -- so 85.8% is about 61% of the way to destroyed, leaving a
retained cosine near 0.63. The mean cosine between z and its rotated
re-encoding is therefore reported too; it is the number that says how much
alignment survives, and it is the honest version of this section's headline.

    python scripts/equivariance.py --n 8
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures", type=Path, default=Path("data/structures"))
    ap.add_argument("--ckpt", type=Path, default=Path("checkpoints/AE1_ucond_512.ckpt"))
    ap.add_argument("--n", type=int, default=8, help="proteins")
    ap.add_argument("--reps", type=int, default=4, help="random transforms each")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ae = Autoencoder(str(args.ckpt))
    rng = np.random.default_rng(0)
    # The scramble null draws from its OWN stream. Sharing `rng` with the
    # rotations would shift every rotation drawn after it and silently change
    # the published drift figure, which is exactly what happened the first
    # time this null was added.
    rng_null = np.random.default_rng(1)
    rows = []

    for path in sorted(args.structures.glob("*.pdb"))[: args.n]:
        st = load_atom37(path)
        aa = np.array([AA_INDEX[r] for r in st["resname"]])
        coords = np.nan_to_num(st["coords"])
        z0 = ae.encode(coords, st["mask"], aa, st["resseq"])["mean"]
        scale = float(np.linalg.norm(z0, axis=1).mean())

        for _ in range(args.reps):
            R = random_rotation(rng)
            zr = ae.encode(coords @ R.T, st["mask"], aa, st["resseq"])["mean"]
            zt = ae.encode(coords + rng.normal(0, 50, 3), st["mask"], aa,
                           st["resseq"])["mean"]
            # the ceiling: swap every residue's code for another residue's
            zs = z0[rng_null.permutation(len(z0))]
            cos = ((z0 * zr).sum(1)
                   / (np.linalg.norm(z0, axis=1) * np.linalg.norm(zr, axis=1)))
            rows.append(dict(
                pid=path.stem, n_res=len(aa), z_norm=scale,
                rotation_drift=float(np.linalg.norm(zr - z0, axis=1).mean()),
                translation_drift=float(np.linalg.norm(zt - z0, axis=1).mean()),
                scramble_drift=float(np.linalg.norm(zs - z0, axis=1).mean()),
                rotation_cosine=float(cos.mean()),
            ))

    df = pd.DataFrame(rows)
    df["rotation_rel"] = df.rotation_drift / df.z_norm
    df["translation_rel"] = df.translation_drift / df.z_norm
    df["scramble_rel"] = df.scramble_drift / df.z_norm
    df.to_csv(args.out / "equivariance.csv", index=False)

    print(f"{df.pid.nunique()} proteins x {args.reps} random transforms\n")
    print(f"mean |z| per residue   : {df.z_norm.mean():.3f}")
    print(f"rotation    drift      : {df.rotation_drift.mean():.3f} "
          f"({df.rotation_rel.mean():.1%} of |z|)")
    print(f"translation drift      : {df.translation_drift.mean():.3f} "
          f"({df.translation_rel.mean():.1%} of |z|)")
    print(f"SCRAMBLE    drift      : {df.scramble_drift.mean():.3f} "
          f"({df.scramble_rel.mean():.1%} of |z|)   <- the ceiling; "
          "sqrt(2)=141.4% for independent codes")
    print(f"rotation    cosine     : {df.rotation_cosine.mean():+.3f}  "
          f"(fraction of the way to scrambled: "
          f"{df.rotation_rel.mean() / df.scramble_rel.mean():.1%})")
    print("\nTranslation-invariant (we centre on the Ca centroid, as training does),")
    print("but strongly rotation-DEPENDENT: z stores geometry in the global frame.")
    print("Consequence: rotation-invariant targets are not linear in z.")
    print("Read the drift against the scramble ceiling, not against zero: a")
    print("rotation costs most of the code's alignment, it does not erase it.")


if __name__ == "__main__":
    main()
