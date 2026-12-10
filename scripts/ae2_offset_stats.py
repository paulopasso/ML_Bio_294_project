#!/usr/bin/env python
"""Per-(residue type, atom) statistics of the local-frame offset from Ca.

    python scripts/ae2_offset_stats.py --out laprot/ae2/offset_stats.npz

This is the "normalise what comes out" half of the AE2 intervention. In a
residue's own Ca-trace frame, the offset of each atom from Ca has a tight,
meaningful distribution -- a leucine's CB sits in very nearly the same place
every time -- so a decoder can predict the MEAN conformer plus a small scaled
residual instead of a raw displacement. That both re-scales the gradient
across atoms (a backbone N moves by 0.01 nm, a lysine NZ by ten times that)
and starts the model from a chemically sensible structure.

It is worth being explicit that **this parameterisation only exists because
the frame was removed.** Averaged over the arbitrary deposited orientations
of the global arm, the mean offset of any atom from its Ca is zero by
symmetry, and the per-atom std is isotropic and uninformative. The prior is
not a tunable trick that the global arm was denied; it is a thing
canonicalisation makes available and entanglement does not. The matched
comparison (S1 in `PREREG-ae2.md`) is therefore run WITHOUT it, on both arms.

Computed on the TRAIN split only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from laprot.ae2.atoms import RESTYPE_ATOM37_MASK
from laprot.ae2.data import Cache, collate
from laprot.ae2.frames import ca_frames, to_local

I_CA = 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data/ae2_cache.npz"))
    ap.add_argument("--out", type=Path, default=Path("laprot/ae2/offset_stats.npz"))
    ap.add_argument("--n", type=int, default=1200, help="train proteins to pool")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    train = Cache(args.cache, "train")
    rng = np.random.default_rng(args.seed)
    pick = rng.choice(len(train), size=min(args.n, len(train)), replace=False)

    s1 = np.zeros((21, 37, 3))
    s2 = np.zeros((21, 37, 3))
    cnt = np.zeros((21, 37))
    for j, i in enumerate(pick, 1):
        b = collate([train.protein(int(i))])
        ca = b["coords_nm"][:, :, I_CA, :]
        R, _ = ca_frames(ca, b["mask"])
        loc = to_local(b["coords_nm"], ca, R).numpy()[0]        # n 37 3
        am = b["atom_mask"].numpy()[0]                           # n 37
        aa = b["aatype"].numpy()[0].clip(0, 20)
        for a in np.unique(aa):
            sel = aa == a
            m = am[sel]
            x = loc[sel] * m[..., None]
            s1[a] += x.sum(0)
            s2[a] += (x ** 2).sum(0)
            cnt[a] += m.sum(0)
        if j % 300 == 0:
            print(f"  {j}/{len(pick)}", flush=True)

    n = np.maximum(cnt, 1)[..., None]
    mean = s1 / n
    var = np.maximum(s2 / n - mean ** 2, 0.0)
    # One isotropic scale per (type, atom): a per-axis std would make the
    # residual anisotropic in a frame whose axes have no physical meaning.
    std = np.sqrt(var.sum(-1) / 3.0)

    have = (cnt >= 20) & RESTYPE_ATOM37_MASK
    mean = np.where(have[..., None], mean, 0.0)
    # Floor the scale so a rarely seen atom cannot produce an enormous
    # residual gradient, and so an unobserved slot is a no-op rather than a
    # division by zero.
    std = np.where(have, np.maximum(std, 0.005), 1.0)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, mean=mean, std=std, count=cnt, have=have,
             n_proteins=len(pick))
    print(f"wrote {args.out}")
    print(f"atoms with statistics: {int(have.sum())} of {int(RESTYPE_ATOM37_MASK.sum())}")
    print(f"offset norm: median {np.linalg.norm(mean[have], axis=-1).mean():.4f} nm")
    print(f"residual scale: min {std[have].min():.4f} "
          f"median {np.median(std[have]):.4f} max {std[have].max():.4f} nm")


if __name__ == "__main__":
    main()
