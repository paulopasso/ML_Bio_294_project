#!/usr/bin/env python
"""Part B prerequisite: canonical-frame latents for EVERY residue, all 20 types.

T1's cache holds canonical latents only for the studied types (LEU, VAL, MET),
because that is all Part A steered. T9's budget decomposition, T11's GLY/ALA
null probe and T12's swap test all need every residue type, so this script
extends the cache rather than recomputing anything Part A already has: the
global-frame latents and the rotamer labels are read back from `cache/latents`
and `results/ceiling.parquet` unchanged, and only the canonical encode is new.

The canonical frame costs one encoder pass per residue (`laprot.canonical`
explains why: the latent is frame-entangled, so a rotation-invariant target is
not a linear function of raw z). At ~0.25 s per pass single-threaded and 35,843
residues that is two and a half hours in one process, so the work is sharded
and each shard pins torch to one thread --- threading inside the forward pass
buys about 1.3x on this model, while running eight shards buys close to eight.

Everything else stored here is a per-residue property that T9 and T11 regress
the latent against, computed once so that no downstream script has to re-parse
a PDB or re-run DSSP:

    phi, psi, omega        backbone torsions (degrees, NaN across numbering gaps)
    ca_tau, ca_dihedral    Calpha-trace pseudo-angle and pseudo-dihedral, the
                           local curvature T11 step 1 probes for
    ss3, ss8, rsa          DSSP class and relative solvent accessibility
    bfactor, occupancy     per-residue mean over present atoms
    chi                    (L, 4) chi angles, from T1's labeller unchanged
    rotamer, bin           T1's class labels, unchanged
    nb_prev, nb_next       neighbour residue types at i-1 and i+1
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

# single-threaded BLAS per shard: set before torch is imported or it is ignored
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")
torch.set_num_threads(1)

from laprot.canonical import backbone_frame
from laprot.constants import AA_INDEX, ATOM37_INDEX
from laprot.features import backbone_torsions
from latentrot import dataset as D
from latentrot import rotamers as R
from latentrot.model import Model, checkpoint_sha256

iN, iCA, iC = (ATOM37_INDEX[a] for a in ("N", "CA", "C"))


def ca_geometry(ca: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Calpha-trace pseudo-angle tau(i) and pseudo-dihedral at residue i.

    tau is the angle Ca(i-1)-Ca(i)-Ca(i+1) in degrees and the pseudo-dihedral
    is over Ca(i-1..i+2). Together they are the standard two-parameter
    description of local backbone shape from the Calpha trace alone --- which
    is exactly the information the decoder gets for free, so T11 needs them to
    separate "the latent carries this" from "the trace already determined it".
    """
    L = len(ca)
    tau = np.full(L, np.nan)
    dih = np.full(L, np.nan)
    for i in range(1, L - 1):
        a, b, c = ca[i - 1], ca[i], ca[i + 1]
        u, v = a - b, c - b
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        if nu > 0 and nv > 0:
            tau[i] = np.degrees(np.arccos(np.clip(u.dot(v) / (nu * nv), -1, 1)))
    if L >= 4:
        from laprot.features import dihedral
        quads = np.stack([ca[0:L - 3], ca[1:L - 2], ca[2:L - 1], ca[3:L]], axis=1)
        dih[1:L - 2] = dihedral(quads)
    return tau, dih


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--chains", default="data/chains.parquet")
    p.add_argument("--ckpt", default="checkpoints/AE1_ucond_512.ckpt")
    p.add_argument("--cache", default="cache/canon")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--n-chains", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()

    chains = pd.read_parquet(a.chains)
    if a.n_chains:
        chains = chains.head(a.n_chains)
    chains = chains.iloc[a.shard::a.n_shards]
    out_dir = Path(a.cache)
    out_dir.mkdir(parents=True, exist_ok=True)

    ae = Model(a.ckpt)
    t0 = time.time()
    done = n_res = 0
    for _, ch in chains.iterrows():
        dest = out_dir / f"{ch.pdb_id}_{ch.chain}.npz"
        if dest.exists() and not a.overwrite:
            done += 1
            continue
        try:
            st = D.load_chain(ch.path, ch.chain)
            geo = D.dssp_sasa(ch.path, ch.chain, st["resseq"], st["icode"])
        except Exception as exc:
            print(f"  skip {ch.pdb_id}_{ch.chain}: {exc!r}"[:160], flush=True)
            continue

        coords, mask, resname = st["coords"], st["mask"], st["resname"]
        aatype = np.array([AA_INDEX[r] for r in resname])
        L = len(resname)
        enc = ae.encode(coords, mask, aatype, st["resseq"])
        z_global = enc["mean"]

        z_canon = np.full((L, 8), np.nan, dtype=np.float32)
        have = mask[:, iN] & mask[:, iCA] & mask[:, iC]
        for i in np.flatnonzero(have):
            Rm = backbone_frame(coords[i, iN], coords[i, iCA], coords[i, iC])
            rot = (np.nan_to_num(coords) - coords[i, iCA]) @ Rm.T
            rot = np.where(mask[..., None], rot, np.nan)
            z_canon[i] = ae.encode(rot, mask, aatype, st["resseq"])["mean"][i]

        tor = backbone_torsions(coords, mask, st["resseq"])
        tau, cdih = ca_geometry(np.nan_to_num(coords[:, iCA]))
        lab = R.label(coords, mask, resname)
        rsa = D.relative_sasa(geo["sasa"], resname)
        nb_prev = np.array([resname[i - 1] if i > 0 else "" for i in range(L)])
        nb_next = np.array([resname[i + 1] if i < L - 1 else "" for i in range(L)])
        with np.errstate(invalid="ignore"):
            bf = np.array([np.nanmean(st["bfactor"][i][mask[i]]) if mask[i].any()
                           else np.nan for i in range(L)])
            occ = np.array([st["occupancy"][i][mask[i]].min() if mask[i].any()
                            else np.nan for i in range(L)])

        np.savez_compressed(
            dest,
            z=z_global.astype(np.float32), z_canon=z_canon,
            log_scale=enc["log_scale"].astype(np.float32),
            resname=resname, resseq=st["resseq"],
            phi=tor["phi"], psi=tor["psi"], omega=tor.get("omega", np.full(L, np.nan)),
            ca_tau=tau, ca_dihedral=cdih,
            ss3=geo["ss3"].astype(str), ss8=geo["ss8"].astype(str),
            rsa=rsa, bfactor=bf, occupancy=occ,
            chi=lab["chi"], rotamer=np.array(lab["rotamer"], dtype=str),
            rot_bin=np.array(lab["bin"], dtype=str),
            sidechain_complete=R.sidechain_complete(mask, resname),
            nb_prev=nb_prev, nb_next=nb_next,
            has_frame=have,
            resolution=np.float32(ch.resolution), chain_len=np.int32(ch.chain_len),
        )
        done += 1
        n_res += int(have.sum())
        el = time.time() - t0
        print(f"[shard {a.shard}] {done}/{len(chains)} {ch.pdb_id}_{ch.chain} "
              f"L={L} {el:.0f}s ({el / max(n_res, 1):.3f}s/res)", flush=True)

    print(f"[shard {a.shard}] done: {done} chains, {n_res} canonical encodes, "
          f"{time.time() - t0:.0f}s  ckpt={checkpoint_sha256(a.ckpt)[:12]}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
