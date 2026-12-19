#!/usr/bin/env python
"""T12: does the latent encode physically meaningless atom ordering?

PHE and TYR can have their ring flipped, ASP and GLU their terminal oxygens
swapped, ARG its terminal nitrogens. Each relabelling describes the same
molecule, so a latent that respects physics must not move under it, and
whatever it does spend there is capacity taken from eight dimensions with real
work to do.

No probe is needed for the headline: encode, swap, re-encode, measure. Four
controls make the number readable --- chemically distinct swaps that SHOULD
move the latent (ASN, GLN, HIS), prochiral swaps that are genuine
conformational changes (LEU, VAL), a no-op that is zero by construction, and
an off-target swap that bounds how much of any displacement is simply the
encoder's receptive field rather than ordering sensitivity.

Sizing: the test costs one encoder pass per residue per condition, and Part A
measured that at ~0.25 s. The per-type cap keeps the whole task inside a few
minutes while leaving every type's n in the hundreds; it is recorded in the
sidecar and in the report.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")
torch.set_num_threads(1)

from laprot.canonical import backbone_frame
from laprot.constants import AA3, AA_INDEX, ATOM37_INDEX
from latentrot import dataset as D
from latentrot import rotamers as R
from latentrot import symmetry as SY
from latentrot.io import write_table
from latentrot.model import Model, ca_nm, centred_native, checkpoint_sha256

iN, iCA, iC = (ATOM37_INDEX[a] for a in ("N", "CA", "C"))


def encode_canonical(ae, coords, mask, aatype, resseq, i):
    """Residue i's latent in its own backbone frame. One encoder pass."""
    Rm = backbone_frame(coords[i, iN], coords[i, iCA], coords[i, iC])
    rot = (np.nan_to_num(coords) - coords[i, iCA]) @ Rm.T
    rot = np.where(mask[..., None], rot, np.nan)
    return ae.encode(rot, mask, aatype, resseq)["mean"][i]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--chains", default="data/chains.parquet")
    p.add_argument("--ckpt", default="checkpoints/AE1_ucond_512.ckpt")
    p.add_argument("--cache", default="cache/canon")
    p.add_argument("--per-type", type=int, default=250,
                   help="cap on residues measured per (type, swap kind)")
    p.add_argument("--n-chains", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--out", default="results/symmetry.parquet")
    p.add_argument("--meta", default="results/symmetry_meta.json")
    a = p.parse_args()

    chains = pd.read_parquet(a.chains)
    if a.n_chains:
        chains = chains.head(a.n_chains)
    chains = chains.iloc[a.shard::a.n_shards]
    ae = Model(a.ckpt)
    cfg = dict(seed=a.seed, ckpt=a.ckpt, ckpt_sha256=checkpoint_sha256(a.ckpt),
               per_type=a.per_type, n_chains=len(chains),
               shard=a.shard, n_shards=a.n_shards,
               symmetric=list(SY.SYMMETRIC_SWAPS),
               note="T12; canonical frame headline, global frame as a control")

    rows = []
    seen = {}
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    for ci, (_, ch) in enumerate(chains.iterrows()):
        try:
            st = D.load_chain(ch.path, ch.chain)
        except Exception as exc:
            print(f"  skip {ch.pdb_id}_{ch.chain}: {exc!r}"[:140])
            continue
        coords, mask, resname = st["coords"], st["mask"], st["resname"]
        aatype = np.array([AA_INDEX[r] for r in resname])
        resseq = st["resseq"]
        native = centred_native(coords)
        ca = ca_nm(coords)
        z_glob = ae.encode(coords, mask, aatype, resseq)["mean"].astype(float)
        dec_ref = ae.decode_full(z_glob, ca)
        have = mask[:, iN] & mask[:, iCA] & mask[:, iC]
        chi_nat = R.label(coords, mask, resname)["chi"]

        # candidate residues: anything with a defined swap, plus the no-op types
        cand = []
        for i in np.flatnonzero(have):
            for kind, pairs in SY.swap_kinds(resname[i]):
                if SY.swappable(mask, i, pairs):
                    cand.append((int(i), kind, pairs))
            if resname[i] in SY.NOOP_SWAP_TYPES:
                cand.append((int(i), "noop", ()))
        rng.shuffle(cand)

        for i, kind, pairs in cand:
            key = (resname[i], kind)
            if seen.get(key, 0) >= a.per_type:
                continue
            seen[key] = seen.get(key, 0) + 1

            c2, m2 = (SY.apply_swap(coords, mask, i, pairs) if pairs
                      else (coords, mask))
            z_c = encode_canonical(ae, coords, mask, aatype, resseq, i)
            z_c_sw = encode_canonical(ae, c2, m2, aatype, resseq, i)
            # the FULL swapped global matrix: the row is what the displacement
            # needs, the matrix is what step 3's decode needs, and encoding
            # once for both is the only reason this is affordable
            Z_g_sw = ae.encode(c2, m2, aatype, resseq)["mean"].astype(float)

            dc = SY.displacement(z_c, z_c_sw)
            dg = SY.displacement(z_glob[i], Z_g_sw[i])

            # off-target control: swap a DIFFERENT residue of the same kind and
            # read the latent at i. Bounds how much of `dc` is the encoder's
            # receptive field rather than ordering sensitivity.
            off = [j for j, k2, p2 in cand if j != i and k2 == kind and p2]
            d_off = np.nan
            off_j = -1
            if off and pairs:
                off_j = int(off[rng.integers(len(off))])
                c3, m3 = SY.apply_swap(coords, mask, off_j, pairs)
                z_off = encode_canonical(ae, c3, m3, aatype, resseq, i)
                d_off = SY.displacement(z_c, z_off)["swap_displacement"]

            # step 3: does the decoder reproduce the input ordering?
            ord_in = SY.ordering_label(coords, mask, i, resname[i])
            dec_sw = ae.decode_full(Z_g_sw, ca)
            dec_aa = AA3[int(dec_ref["aatype"][i])]
            ord_out = SY.ordering_label(dec_ref["coords_ang"],
                                        dec_ref["atom_mask"], i, dec_aa)
            ord_out_sw = SY.ordering_label(dec_sw["coords_ang"],
                                           dec_sw["atom_mask"], i,
                                           AA3[int(dec_sw["aatype"][i])])

            rows.append(dict(
                pdb_id=ch.pdb_id, chain=ch.chain, resi=int(i),
                resseq=int(resseq[i]), native_aa=resname[i],
                decoded_aa=dec_aa, condition="swap", swap_kind=kind,
                swap_pairs="+".join("".join(q) for q in pairs) if pairs else "none",
                direction_id="none", step=0.0, alpha=0.0, seed=a.seed,
                frame="canonical",
                swap_displacement=dc["swap_displacement"],
                swap_displacement_abs=dc["swap_displacement_abs"],
                swap_cosine=dc["cosine"],
                ordering_label=ord_in,
                offtarget_resi=off_j,
                chi1_native=float(chi_nat[i, 0]), chi2_native=float(chi_nat[i, 1]),
                sasa_rel=float(np.load(Path(a.cache) /
                                       f"{ch.pdb_id}_{ch.chain}.npz")["rsa"][i])
                if (Path(a.cache) / f"{ch.pdb_id}_{ch.chain}.npz").exists() else np.nan,
            ))
            # the labelled global-frame control and the off-target control go in
            # as their own rows so nothing is averaged across conditions
            rows.append(dict(
                pdb_id=ch.pdb_id, chain=ch.chain, resi=int(i),
                resseq=int(resseq[i]), native_aa=resname[i], decoded_aa=dec_aa,
                condition="swap_global_CONTROL", swap_kind=kind,
                swap_pairs="+".join("".join(q) for q in pairs) if pairs else "none",
                direction_id="none", step=0.0, alpha=0.0, seed=a.seed,
                frame="global",
                swap_displacement=dg["swap_displacement"],
                swap_displacement_abs=dg["swap_displacement_abs"],
                swap_cosine=dg["cosine"], ordering_label=ord_in,
                offtarget_resi=-1,
            ))
            if np.isfinite(d_off):
                rows.append(dict(
                    pdb_id=ch.pdb_id, chain=ch.chain, resi=int(i),
                    resseq=int(resseq[i]), native_aa=resname[i],
                    decoded_aa=dec_aa, condition="swap_offtarget_CONTROL",
                    swap_kind=kind,
                    swap_pairs="+".join("".join(q) for q in pairs),
                    direction_id="none", step=0.0, alpha=0.0, seed=a.seed,
                    frame="canonical", swap_displacement=float(d_off),
                    ordering_label=ord_in, offtarget_resi=off_j))
            # decoder ordering behaviour
            rows.append(dict(
                pdb_id=ch.pdb_id, chain=ch.chain, resi=int(i),
                resseq=int(resseq[i]), native_aa=resname[i], decoded_aa=dec_aa,
                condition="decoder_ordering", swap_kind=kind,
                swap_pairs="+".join("".join(q) for q in pairs) if pairs else "none",
                direction_id="none", step=0.0, alpha=0.0, seed=a.seed,
                frame="global", ordering_label=f"{ord_in}>{ord_out}>{ord_out_sw}",
                offtarget_resi=-1))

        if (ci + 1) % 10 == 0:
            el = time.time() - t0
            print(f"[shard {a.shard}] {ci+1}/{len(chains)} chains, "
                  f"{len(rows)} rows, {el:.0f}s", flush=True)
        if all(seen.get((aa, k), 0) >= a.per_type
               for aa in list(SY.SYMMETRIC_SWAPS) + list(SY.ALL_SWAPS)
               for k, _ in SY.swap_kinds(aa)):
            print("  per-type caps reached for every (type, kind); stopping early")
            break

    df = pd.DataFrame(rows)
    write_table(df, a.out, cfg)
    print(f"\nwrote {a.out}: {len(df)} rows")
    Path(a.meta).write_text(json.dumps(dict(config=cfg, counts={
        f"{k[0]}|{k[1]}": v for k, v in seen.items()}), indent=1, default=str))
    print(f"wrote {a.meta}")

    sw = df[df.condition == "swap"]
    if len(sw):
        print("\nswap displacement by kind (canonical frame):")
        for (kind, aa), g in sw.groupby(["swap_kind", "native_aa"]):
            print(f"  {kind:22s} {aa}  n={len(g):4d}  "
                  f"median={g.swap_displacement.median():.4f}  "
                  f"mean={g.swap_displacement.mean():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
