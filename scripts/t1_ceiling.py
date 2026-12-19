#!/usr/bin/env python
"""T1 steps 2-5: rotamer labelling and the unedited reconstruction ceiling.

For every usable residue of the studied types, encode the native structure and
decode with the latent UNMODIFIED, then record identity, rotamer class, chi
errors and every T4 metric. This is the denominator for T3's success rates: an
edit cannot be credited with reaching a class the autoencoder cannot
round-trip into in the first place.

Writes `results/ceiling.parquet` (+ JSON sidecar) and `cache/latents/*.npz`.
The latent cache is written here rather than in T2 so that the expensive
encoder passes happen exactly once: both the global-frame latent and the
local-backbone-frame (canonicalised) latent are stored, plus one sampled z for
T5's robustness check.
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
from laprot.constants import AA3, AA_INDEX, ATOM37_INDEX
from latentrot import dataset as D
from latentrot import metrics as M
from latentrot import rotamers as R
from latentrot.io import write_table
from latentrot.model import Model, ca_nm, centred_native, checkpoint_sha256

TYPES = ("LEU", "VAL", "MET")
iN, iCA, iC = (ATOM37_INDEX[a] for a in ("N", "CA", "C"))


def canonical_z(ae, coords, mask, aatype, resseq, i, sample_seed=None):
    """Residue i's latent read in its own backbone frame.

    Part A established that this autoencoder's latent is frame-entangled:
    re-encoding after a global rotation moves z by ~87% of its norm, and no
    rotation-invariant linear subspace of z exists. A direction fitted in one
    global orientation therefore does not mean the same thing in another, so
    T2 fits directions in this frame as well as in the global one and T3 runs
    both. Costs one encoder pass per residue.
    """
    R_ = backbone_frame(coords[i, iN], coords[i, iCA], coords[i, iC])
    rot = (np.nan_to_num(coords) - coords[i, iCA]) @ R_.T
    rot = np.where(mask[..., None], rot, np.nan)
    enc = ae.encode(rot, mask, aatype, resseq)
    # The FULL rotated latent matrix is returned, not just residue i's row.
    # Decoding in this frame needs every residue's latent, so caching the
    # matrix here is what lets T3 and T5 steer without re-encoding --- the
    # encoder passes are the whole cost of this project and they happen once.
    out = {"z_canon": enc["mean"][i], "log_scale_canon": enc["log_scale"][i],
           "Z_rot": enc["mean"], "rotation": R_, "origin": coords[i, iCA]}
    if sample_seed is not None:
        rng = np.random.default_rng(sample_seed)
        out["z_canon_sample"] = (enc["mean"][i]
                                 + rng.standard_normal(8) * np.exp(enc["log_scale"][i]))
    return out, R_


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--chains", default="data/chains.parquet")
    p.add_argument("--ckpt", default="checkpoints/AE1_ucond_512.ckpt")
    p.add_argument("--n-chains", type=int, default=0, help="0 = all")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache", default="cache/latents")
    p.add_argument("--out", default="results/ceiling.parquet")
    a = p.parse_args()

    chains = pd.read_parquet(a.chains)
    if a.n_chains:
        chains = chains.head(a.n_chains)
    Path(a.cache).mkdir(parents=True, exist_ok=True)

    ae = Model(a.ckpt)
    cfg = dict(seed=a.seed, ckpt=a.ckpt, ckpt_sha256=checkpoint_sha256(a.ckpt),
               n_chains=len(chains), types=list(TYPES), z_source="mean",
               note="unedited round trip; latents cached for T2")

    rows = []
    t0 = time.time()
    for ci, (_, ch) in enumerate(chains.iterrows()):
        try:
            st = D.load_chain(ch.path, ch.chain)
            geo = D.dssp_sasa(ch.path, ch.chain, st["resseq"], st["icode"])
        except Exception as exc:
            print(f"  skip {ch.entity_id}: {exc!r}"[:140])
            continue
        coords, mask, resname = st["coords"], st["mask"], st["resname"]
        aatype = np.array([AA_INDEX[r] for r in resname])
        rsa = D.relative_sasa(geo["sasa"], resname)

        enc = ae.encode(coords, mask, aatype, st["resseq"])
        z = enc["mean"]
        rng = np.random.default_rng(a.seed + ci)
        z_sample = z + rng.standard_normal(z.shape) * np.exp(enc["log_scale"])
        ca = ca_nm(coords)
        native = centred_native(coords)
        dec = ae.decode_full(z, ca)

        full = R.sidechain_complete(mask, resname)
        targets = [i for i in range(len(resname))
                   if resname[i] in TYPES and full[i] and np.isfinite(rsa[i])]

        zc = np.full((len(resname), 8), np.nan)
        zcs = np.full((len(resname), 8), np.nan)
        rot_idx, rot_Z, rot_R, rot_o = [], [], [], []
        for i in targets:
            if not (mask[i, iN] and mask[i, iC]):
                continue
            got, Rm = canonical_z(ae, coords, mask, aatype, st["resseq"], i,
                                  sample_seed=a.seed * 100003 + ci * 1009 + i)
            zc[i] = got["z_canon"]
            zcs[i] = got["z_canon_sample"]
            rot_idx.append(i)
            rot_Z.append(got["Z_rot"].astype(np.float32))
            rot_R.append(Rm.astype(np.float32))
            rot_o.append(got["origin"].astype(np.float32))

        np.savez_compressed(
            Path(a.cache) / f"{ch.pdb_id}_{ch.chain}.npz",
            z=z, z_sample=z_sample, z_canon=zc, z_canon_sample=zcs,
            log_scale=enc["log_scale"], resname=resname, resseq=st["resseq"],
            rsa=rsa, ss3=geo["ss3"].astype(str), ss8=geo["ss8"].astype(str),
            target=np.array([i in set(targets) for i in range(len(resname))]),
            rot_idx=np.array(rot_idx, dtype=np.int32),
            rot_Z=np.array(rot_Z, dtype=np.float32) if rot_Z else np.zeros((0, 0, 8), np.float32),
            rot_R=np.array(rot_R, dtype=np.float32) if rot_R else np.zeros((0, 3, 3), np.float32),
            rot_origin=np.array(rot_o, dtype=np.float32) if rot_o else np.zeros((0, 3), np.float32))

        dec_resname = np.array([AA3[k] for k in dec["aatype"]])
        logits = dec["seq_logits"]
        tors = M.torsion_pair(dec["coords_ang"], native, mask, st["resseq"])
        for i in targets:
            m = M.all_metrics(dec["coords_ang"], dec["atom_mask"], dec_resname,
                              native, mask, resname, st["resseq"], i,
                              torsions=tors)
            lg = logits[i].copy()
            native_logit = lg[aatype[i]]
            lg[aatype[i]] = -np.inf
            rows.append(dict(
                pdb_id=ch.pdb_id, chain=ch.chain, entity_id=ch.entity_id,
                resi=i, resseq=int(st["resseq"][i]),
                native_aa=resname[i], decoded_aa=dec_resname[i],
                condition="reconstruction", direction_id="none",
                step=0.0, alpha=0.0, seed=a.seed, frame="global",
                z_source="mean",
                native_rotamer=m["native_rotamer"], decoded_rotamer=m["decoded_rotamer"],
                native_bin=m["native_bin"], decoded_bin=m["decoded_bin"],
                native_mode_dist=m["native_mode_dist"],
                decoded_mode_dist=m["decoded_mode_dist"],
                chi1=m["decoded_chi1"], chi2=m["decoded_chi2"],
                chi1_native=m["native_chi1"], chi2_native=m["native_chi2"],
                chi1_err=m["chi1_err"], chi2_err=m["chi2_err"],
                identity_kept=bool(dec_resname[i] == resname[i]),
                logit_margin=float(native_logit - lg.max()),
                bb_rmsd_NCO=m["bb_rmsd_NCO"], cb_dev=m["cb_dev"],
                max_vdw_overlap=m["max_vdw_overlap"], n_clashes=m["n_clashes"],
                n_clashes_native=m["n_clashes_native"],
                max_vdw_overlap_native=m["max_vdw_overlap_native"],
                rotamer_outlier=bool(m["rotamer_outlier"]),
                bond_z_max=m["bond_z_max"], bond_z_mean=m["bond_z_mean"],
                angle_z_max=m["angle_z_max"], angle_z_mean=m["angle_z_mean"],
                cb_chirality_ok=m["cb_chirality_ok"],
                phi_shift=m["phi_shift"], psi_shift=m["psi_shift"],
                phi_shift_nb=m["phi_shift_nb"], psi_shift_nb=m["psi_shift_nb"],
                sc_rmsd=m["sc_rmsd"],
                sasa_rel=float(rsa[i]), ss_dssp=str(geo["ss3"][i]),
                resolution=float(ch.resolution), chain_len=int(ch.chain_len),
                occupancy_min=float(st["occupancy"][i][mask[i]].min()),
                bfactor_mean=float(np.nanmean(st["bfactor"][i][mask[i]])),
            ))
        if (ci + 1) % 5 == 0:
            el = time.time() - t0
            print(f"  {ci+1}/{len(chains)} chains, {len(rows)} residues, "
                  f"{el:.0f}s ({el/(ci+1):.1f}s/chain)")

    df = pd.DataFrame(rows)
    write_table(df, a.out, cfg)
    print(f"\nwrote {a.out}: {len(df)} residues from {df.pdb_id.nunique()} chains")
    for t in TYPES:
        s = df[df.native_aa == t]
        if len(s):
            print(f"  {t}: n={len(s)} identity_kept={s.identity_kept.mean():.4f} "
                  f"class_match={(s.native_rotamer == s.decoded_rotamer).mean():.4f} "
                  f"chi1_mae={s.chi1_err.mean():.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
