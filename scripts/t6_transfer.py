#!/usr/bin/env python
"""T6: transfer, stratification, and the confound checks.

Three parts, each written to `results/transfer.parquet` or its JSON sidecars:

  1. stratified transfer --- fit a direction inside one burial/secondary-
     structure stratum, test it in every stratum, giving the full
     fit x test matrix. This is the key confound check: a direction fitted on
     exposed leucines that fails on buried ones may have learned "exposed
     leucines tend to be tp" rather than a conformational axis.
  2. length --- joint success against chain length.
  3. novelty --- joint success against homology to the training set, measured
     with UniRef50 clusters (see `latentrot.dataset.uniref50_cluster`).

Cross-protein transfer (step 1 of the plan's T6) comes from running
`scripts/t3_sweep.py` with `--which fit` and `--which test`; the comparison is
made in `analysis/aggregate.py`, since both runs share one schema.

Residue generalisation (step 3) likewise comes from `t3_sweep.py --aa VAL`
and `--aa MET`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from laprot.constants import AA_INDEX
from latentrot import dataset as D
from latentrot import metrics as M
from latentrot import probes as P
from latentrot import steer as S
from latentrot.io import write_table
from latentrot.model import Model, ca_nm, centred_native, checkpoint_sha256


def burial_label(rsa) -> str:
    return "buried" if rsa < 0.1 else ("intermediate" if rsa < 0.35 else "exposed")


def fit_stratum_directions(cache_dir, split, probe_rows, aa, frame, src, dst,
                           by: str, min_n: int = 20):
    """Direction fitted within each stratum, using fit-split chains only."""
    col = "z_canon" if frame == "canonical" else "z"
    rows = probe_rows[(probe_rows.aa3 == aa) & (probe_rows.split == "fit")]
    idx = {(r.chain, int(r.resi)): r for r in rows.itertuples()}
    Z, y, strat = [], [], []
    for f in sorted(Path(cache_dir).glob("*.npz")):
        if split.get(f.stem) != "fit":
            continue
        d = np.load(f, allow_pickle=True)
        for i in np.flatnonzero(d["target"]):
            r = idx.get((f.stem, int(i)))
            if r is None or not np.isfinite(d[col][i]).all():
                continue
            Z.append(d[col][i])
            y.append(r.native_rotamer)
            strat.append(r.burial if by == "burial" else r.ss3)
    Z, y, strat = np.array(Z), np.array(y), np.array(strat)
    out = {}
    for s in np.unique(strat):
        m = strat == s
        if (y[m] == src).sum() < min_n or (y[m] == dst).sum() < min_n:
            continue
        d_, meta = P.mean_diff_direction(Z[m], y[m], src, dst)
        if d_ is None:
            continue
        out[str(s)] = dict(direction=d_, latent_scale=P.dose_scale(Z[m]),
                           n=int(m.sum()), **meta)
    g, gm = P.mean_diff_direction(Z, y, src, dst)
    if g is not None:
        out["ALL"] = dict(direction=g, latent_scale=P.dose_scale(Z),
                          n=int(len(Z)), **gm)
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ceiling", default="results/ceiling.parquet")
    p.add_argument("--directions", default="results/probes/directions.json")
    p.add_argument("--split", default="results/probes/chain_split.json")
    p.add_argument("--probe-rows", default="results/probes/probe_rows.parquet")
    p.add_argument("--cache", default="cache/latents")
    p.add_argument("--chains", default="data/chains.parquet")
    p.add_argument("--ckpt", default="checkpoints/AE1_ucond_512.ckpt")
    p.add_argument("--aa", default="LEU")
    p.add_argument("--frame", default="canonical")
    p.add_argument("--by", default="burial", choices=["burial", "ss3"])
    p.add_argument("--n-residues", type=int, default=240)
    p.add_argument("--n-alpha", type=int, default=9)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-novelty", action="store_true")
    p.add_argument("--out", default="results/transfer.parquet")
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    ceil = pd.read_parquet(a.ceiling)
    split = json.loads(Path(a.split).read_text())
    probe_rows = pd.read_parquet(a.probe_rows)
    chains = pd.read_parquet(a.chains)
    dirs = [d for d in json.loads(Path(a.directions).read_text())
            if d["aa"] == a.aa and d["frame"] == a.frame
            and d["kind"] == "d_raw_mean"]
    dirs = [d for d in dirs if d["target_rotamer"] != "outlier"
            and d["source_rotamer"] != "outlier"]
    if not dirs:
        raise SystemExit("no directions")
    # see the note in scripts/t5_controls.py: n_src alone does not identify
    # the dominant transition, because it is shared across all targets of one
    # source class
    main_dir = max(dirs, key=lambda d: min(d.get("n_src", 0), d.get("n_dst", 0)))
    src, dst = main_dir["source_rotamer"], main_dir["target_rotamer"]
    print(f"transfer for {a.aa} {src}->{dst}, {a.frame} frame, by {a.by}")

    strat_dirs = fit_stratum_directions(a.cache, split, probe_rows, a.aa,
                                        a.frame, src, dst, a.by)
    print(f"  fitted in strata: "
          f"{ {k: v['n'] for k, v in strat_dirs.items()} }")

    cos = {}
    names = [k for k in strat_dirs if k != "ALL"]
    for i in range(len(names)):
        for j in range(len(names)):
            cos[f"{names[i]}|{names[j]}"] = float(
                strat_dirs[names[i]]["direction"] @ strat_dirs[names[j]]["direction"])
    for k in names:
        cos[f"{k}|ALL"] = float(strat_dirs[k]["direction"]
                                @ strat_dirs["ALL"]["direction"])

    sub = ceil[(ceil.native_aa == a.aa) & (ceil.native_rotamer == src)].copy()
    sub["chain_key"] = sub.pdb_id + "_" + sub.chain
    sub = sub[sub.chain_key.map(lambda c: split.get(c, "test")) == "test"]
    sub["test_stratum"] = (sub.sasa_rel.map(burial_label) if a.by == "burial"
                           else sub.ss_dssp)
    # keep strata balanced so an off-diagonal cell is not just a small-n cell
    keep = []
    per = max(1, a.n_residues // max(1, sub.test_stratum.nunique()))
    for s, g in sub.groupby("test_stratum"):
        keep.append(g.iloc[rng.permutation(len(g))[:per]])
    sub = pd.concat(keep).reset_index(drop=True)
    print(f"  {len(sub)} test residues: "
          f"{sub.test_stratum.value_counts().to_dict()}")

    ae = Model(a.ckpt)
    alphas = S.alpha_grid(a.n_alpha)
    alphas = alphas[alphas >= 0]
    meta_by = chains.set_index(["pdb_id", "chain"])
    cfg = dict(seed=a.seed, ckpt_sha256=checkpoint_sha256(a.ckpt), aa=a.aa,
               frame=a.frame, by=a.by, pair=[src, dst],
               stratum_n={k: v["n"] for k, v in strat_dirs.items()},
               stratum_cosine=cos, alphas=alphas.tolist(), args=vars(a))

    rows = []
    t0 = time.time()
    for key, grp in sub.groupby("chain_key"):
        pid, chain = grp.pdb_id.iloc[0], grp.chain.iloc[0]
        m_ = meta_by.loc[(pid, chain)]
        npz = Path(a.cache) / f"{key}.npz"
        if not npz.exists():
            continue
        cd = np.load(npz, allow_pickle=True)
        st = D.load_chain(m_.path, chain)
        coords, mask, resname = st["coords"], st["mask"], st["resname"]
        aatype = np.array([AA_INDEX[r] for r in resname])
        rot_idx = list(cd["rot_idx"])
        for _, row in grp.iterrows():
            i = int(row.resi)
            if a.frame == "canonical":
                if i not in rot_idx:
                    continue
                k = rot_idx.index(i)
                Z = cd["rot_Z"][k].astype(np.float64)
                Rm = cd["rot_R"][k].astype(np.float64)
                org = cd["rot_origin"][k].astype(np.float64)
                rc = np.where(mask[..., None],
                              (np.nan_to_num(coords) - org) @ Rm.T, np.nan)
            else:
                Z, rc = cd["z"].astype(np.float64), coords
            nat = centred_native(rc)
            H = S.Harness(ae, Z, ca_nm(rc), nat, mask, resname, st["resseq"])
            for fs, info in strat_dirs.items():
                _, decs = H.sweep(i, info["direction"], alphas,
                                  float(info["latent_scale"]))
                for al, dec in zip(alphas, decs):
                    dres = S.decoded_resname(dec["aatype"])
                    tors = M.torsion_pair(dec["coords_ang"], nat, mask,
                                          st["resseq"])
                    mm = M.all_metrics(dec["coords_ang"], dec["atom_mask"],
                                       dres, nat, mask, resname, st["resseq"],
                                       i, torsions=tors)
                    kept = bool(dres[i] == resname[i])
                    reached = bool(mm["decoded_rotamer"] == dst)
                    rows.append(dict(
                        pdb_id=pid, chain=chain, entity_id=m_.entity_id,
                        resi=i, resseq=int(st["resseq"][i]),
                        native_aa=resname[i], decoded_aa=dres[i],
                        condition="transfer", direction_id=f"stratum:{fs}",
                        frame=a.frame, step=float(al), alpha=float(al),
                        seed=a.seed, z_source="mean",
                        fit_stratum=fs, test_stratum=str(row.test_stratum),
                        stratum_burial=burial_label(row.sasa_rel),
                        stratum_ss=str(row.ss_dssp),
                        source_rotamer=src, target_rotamer=dst,
                        native_rotamer=mm["native_rotamer"],
                        decoded_rotamer=mm["decoded_rotamer"],
                        native_bin=mm["native_bin"], decoded_bin=mm["decoded_bin"],
                        native_mode_dist=mm["native_mode_dist"],
                        decoded_mode_dist=mm["decoded_mode_dist"],
                        chi1=mm["decoded_chi1"], chi2=mm["decoded_chi2"],
                        chi1_native=mm["native_chi1"],
                        chi2_native=mm["native_chi2"],
                        chi1_err=mm["chi1_err"], chi2_err=mm["chi2_err"],
                        identity_kept=kept, reached_target=reached,
                        joint_success=bool(reached and kept),
                        bb_rmsd_NCO=mm["bb_rmsd_NCO"], cb_dev=mm["cb_dev"],
                        max_vdw_overlap=mm["max_vdw_overlap"],
                        n_clashes=mm["n_clashes"],
                        n_clashes_native=mm["n_clashes_native"],
                        rotamer_outlier=bool(mm["rotamer_outlier"]),
                        bond_z_max=mm["bond_z_max"],
                        angle_z_max=mm["angle_z_max"],
                        sc_rmsd=mm["sc_rmsd"],
                        sasa_rel=float(row.sasa_rel), ss_dssp=str(row.ss_dssp),
                        resolution=float(m_.resolution),
                        chain_len=int(m_.chain_len)))
        print(f"  {key}: {len(rows)} rows, {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    write_table(df, a.out, cfg)
    Path("results/transfer_strata.json").write_text(json.dumps(
        dict(stratum_cosine=cos,
             stratum_n={k: v["n"] for k, v in strat_dirs.items()},
             directions={k: v["direction"].tolist() for k, v in strat_dirs.items()}),
        indent=1))
    print(f"\nwrote {a.out}: {len(df)} rows")

    # ------------------------------------------------------------- novelty
    if not a.skip_novelty:
        print("novelty: UniRef50 homology to the training set")
        # BOTH published lists, as in T1's exclusion: this checkpoint was
        # fine-tuned from an earlier run whose length range the config does
        # not record, so the 896 list is the conservative bound. Using the
        # 512 list alone reports 0 homologs here; with both it is 3.
        train = (D.afdb_accessions("data/AFDB_IDs-512.txt")
                 | D.afdb_accessions("data/AFDB_IDs-896.txt"))
        nov = []
        test_chains = chains[chains.apply(
            lambda r: split.get(f"{r.pdb_id}_{r.chain}") == "test", axis=1)]
        for _, r in test_chains.iterrows():
            accs = [x for x in str(r.uniprot).split(";") if x]
            best = dict(cluster=None, n_members=0, n_in_training=0)
            for acc in accs[:1]:
                try:
                    c = D.uniref50_cluster(acc)
                except Exception as exc:
                    c = dict(cluster=f"error:{exc!r}"[:60], n_members=0, members=[])
                hits = [m for m in c.get("members", []) if m in train]
                best = dict(cluster=c.get("cluster"),
                            n_members=int(c.get("n_members") or 0),
                            n_in_training=len(hits),
                            truncated=bool(c.get("truncated")),
                            examples=hits[:5])
            nov.append(dict(pdb_id=r.pdb_id, chain=r.chain, uniprot=accs[:1],
                            chain_len=int(r.chain_len), **best))
        Path("results/novelty.json").write_text(json.dumps(nov, indent=1))
        n_hom = sum(1 for x in nov if x["n_in_training"] > 0)
        print(f"  {len(nov)} test chains, {n_hom} with a UniRef50 cluster-mate "
              f"in the training list")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
