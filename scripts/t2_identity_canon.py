#!/usr/bin/env python
"""Canonical-frame latents for ALL residue types, for the 20-way identity probe.

T1's cache holds local-frame latents only for the residue types under study,
because one encoder pass per residue is the cost. The orthogonalisation in T2
needs an identity probe in the *same* space as the directions it constrains,
so a 20-way sample is built here: a fixed number of residues of random types
per chain, over a subset of chains.

Writes `cache/identity_canon.npz`.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from laprot.canonical import backbone_frame
from laprot.constants import AA_INDEX, ATOM37_INDEX
from latentrot import dataset as D
from latentrot.model import Model

iN, iCA, iC = (ATOM37_INDEX[a] for a in ("N", "CA", "C"))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--chains", default="data/chains.parquet")
    p.add_argument("--ckpt", default="checkpoints/AE1_ucond_512.ckpt")
    p.add_argument("--n-chains", type=int, default=60)
    p.add_argument("--per-chain", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="cache/identity_canon.npz")
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    chains = pd.read_parquet(a.chains)
    chains = chains.iloc[rng.permutation(len(chains))[:a.n_chains]]
    ae = Model(a.ckpt)

    Zg, Zc, aa, grp = [], [], [], []
    t0 = time.time()
    for ci, (_, ch) in enumerate(chains.iterrows()):
        try:
            st = D.load_chain(ch.path, ch.chain)
        except Exception:
            continue
        coords, mask, resname = st["coords"], st["mask"], st["resname"]
        aatype = np.array([AA_INDEX[r] for r in resname])
        zg = ae.encode(coords, mask, aatype, st["resseq"])["mean"]
        ok = np.flatnonzero(mask[:, iN] & mask[:, iCA] & mask[:, iC])
        pick = ok[rng.permutation(len(ok))[:a.per_chain]]
        for i in pick:
            Rm = backbone_frame(coords[i, iN], coords[i, iCA], coords[i, iC])
            rot = (np.nan_to_num(coords) - coords[i, iCA]) @ Rm.T
            rot = np.where(mask[..., None], rot, np.nan)
            Zc.append(ae.encode(rot, mask, aatype, st["resseq"])["mean"][i])
            Zg.append(zg[i])
            aa.append(resname[i])
            grp.append(f"{ch.pdb_id}_{ch.chain}")
        if (ci + 1) % 10 == 0:
            print(f"  {ci+1}/{len(chains)} chains, {len(aa)} residues, "
                  f"{time.time()-t0:.0f}s", flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, z=np.array(Zg), z_canon=np.array(Zc),
                        aa3=np.array(aa), chain=np.array(grp), seed=a.seed)
    u, c = np.unique(aa, return_counts=True)
    print(f"wrote {a.out}: {len(aa)} residues, {len(u)} types, "
          f"min class {c.min()}, max {c.max()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
