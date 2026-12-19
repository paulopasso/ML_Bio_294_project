#!/usr/bin/env python
"""T5: the control suite, at conditions matched to T3's sweep.

Five controls, all written to `results/controls.parquet` with the same schema
as the sweep so that every T3 number can be restated beside its control:

  random        norm-matched random unit directions, same alpha grid
  shuffled      directions built from permuted rotamer labels
  offtarget     the real direction applied to a DIFFERENT residue's latent,
                measuring the rotamer change at the intended target
  collateral    for every T3 edit, what happened at the neighbours
  sampled_z     a reduced sweep on the sampled latent instead of the mean,
                which is also what upstream's own inference path uses

The first three write rows; `collateral` writes a row per (edit, neighbour
set) with aggregate collateral statistics, because a row per neighbour would
be 30x the table for no extra information.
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

from laprot.constants import AA_INDEX, ATOM37_INDEX
from latentrot import dataset as D
from latentrot import metrics as M
from latentrot import probes as P
from latentrot import rotamers as R
from latentrot import steer as S
from latentrot.io import write_table
from latentrot.model import Model, ca_nm, centred_native, checkpoint_sha256

iCA = ATOM37_INDEX["CA"]


def random_unit(rng, n: int, d: int = 8) -> np.ndarray:
    v = rng.standard_normal((n, d))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def base_row(pid, chain, meta, st, i, resname, cond, did, frame, al, seed,
             src, tgt, m, dres, aatype, logits, row):
    lg = logits[i].copy()
    nl = lg[aatype[i]]
    lg[aatype[i]] = -np.inf
    kept = bool(dres[i] == resname[i])
    reached = bool(m["decoded_rotamer"] == tgt)
    return dict(
        pdb_id=pid, chain=chain, entity_id=meta.entity_id, resi=i,
        resseq=int(st["resseq"][i]), native_aa=resname[i], decoded_aa=dres[i],
        condition=cond, direction_id=did, frame=frame, step=float(al),
        alpha=float(al), seed=seed, z_source="mean",
        source_rotamer=src, target_rotamer=tgt,
        native_rotamer=m["native_rotamer"], decoded_rotamer=m["decoded_rotamer"],
        native_bin=m["native_bin"], decoded_bin=m["decoded_bin"],
        native_mode_dist=m["native_mode_dist"],
        decoded_mode_dist=m["decoded_mode_dist"],
        chi1=m["decoded_chi1"], chi2=m["decoded_chi2"],
        chi1_native=m["native_chi1"], chi2_native=m["native_chi2"],
        chi1_err=m["chi1_err"], chi2_err=m["chi2_err"],
        identity_kept=kept, logit_margin=float(nl - lg.max()),
        reached_target=reached, joint_success=bool(reached and kept),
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
        sc_rmsd=m["sc_rmsd"], sasa_rel=float(row.sasa_rel),
        ss_dssp=str(row.ss_dssp), resolution=float(meta.resolution),
        chain_len=int(meta.chain_len))


def collateral_stats(dec, nat, nmask, resname, dres, i, seq, space, aatype):
    """Aggregate change at neighbours: identity flips, class changes, RMSD, clashes."""
    out = {}
    for name, idx in (("seq", seq), ("space", space)):
        if not idx:
            out[name] = dict(n=0, identity_flips=0, rotamer_changes=0,
                             sc_rmsd=np.nan, new_clashes=0)
            continue
        flips = sum(1 for j in idx if dres[j] != resname[j])
        rm, chg, newc = [], 0, 0
        lab_d = R.label(dec["coords_ang"], dec["atom_mask"], dres)
        lab_n = R.label(nat, nmask, resname)
        for j in idx:
            r = M.sidechain_rmsd(dec["coords_ang"], nat, nmask & dec["atom_mask"],
                                 resname, j)
            if np.isfinite(r):
                rm.append(r)
            # A neighbour whose identity flipped is counted as an identity
            # flip and not also as a rotamer change: its native and decoded
            # chi angles are defined over different atoms, so the two class
            # labels are not comparable and the "change" would be an artefact
            # of the relabelling rather than a conformational effect.
            if dres[j] != resname[j]:
                continue
            if lab_n["rotamer"][j] and lab_d["rotamer"][j] and \
                    lab_n["rotamer"][j] != lab_d["rotamer"][j]:
                chg += 1
            cd = M.clashes(dec["coords_ang"], dec["atom_mask"], dres, j)
            cn = M.clashes(nat, nmask, resname, j)
            newc += max(0, cd["n_clashes"] - cn["n_clashes"])
        out[name] = dict(n=len(idx), identity_flips=flips, rotamer_changes=chg,
                         sc_rmsd=float(np.mean(rm)) if rm else np.nan,
                         new_clashes=newc)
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
    p.add_argument("--n-residues", type=int, default=120)
    p.add_argument("--n-random", type=int, default=20)
    p.add_argument("--n-perm", type=int, default=10)
    p.add_argument("--n-alpha", type=int, default=10)
    p.add_argument("--alpha-lo", type=float, default=0.1)
    p.add_argument("--alpha-hi", type=float, default=8.0,
                   help="must match scripts/t3_sweep.py, or the controls are "
                        "not run at matched conditions")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--controls", nargs="*",
                   default=["fitted", "random", "shuffled", "offtarget",
                            "collateral", "sampled_z"],
                   help="`fitted` is the real direction on the SAME residues "
                        "and the SAME dose grid as every control, which is "
                        "what makes the comparison paired rather than a "
                        "comparison against T3's different residue sample")
    p.add_argument("--out", default="results/controls.parquet")
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    ceil = pd.read_parquet(a.ceiling)
    split = json.loads(Path(a.split).read_text())
    dirs = [d for d in json.loads(Path(a.directions).read_text())
            if d["aa"] == a.aa and d["frame"] == a.frame
            and d["kind"] == "d_raw_mean"]
    chains = pd.read_parquet(a.chains).set_index(["pdb_id", "chain"])
    probe_rows = pd.read_parquet(a.probe_rows)
    alphas = S.alpha_grid(a.n_alpha, a.alpha_lo, a.alpha_hi)
    pos_alphas = alphas[alphas >= 0]

    # The dominant transition, which every control is matched to. Ranking by
    # n_src alone is wrong: every direction out of LEU's mt shares the same
    # n_src (1,245), so the winner would be whichever ordered pair happened to
    # come first -- possibly mt->outlier, which is not a conformational state
    # and which T1 shows the decoder round-trips at only 0.68. Rank by the
    # smaller of the two class counts instead, and exclude `outlier` as a
    # target outright.
    usable = [d for d in dirs if d["target_rotamer"] != "outlier"
              and d["source_rotamer"] != "outlier"]
    if not usable:
        raise SystemExit("no usable d_raw_mean directions for this aa/frame")
    main_dir = max(usable, key=lambda d: min(d.get("n_src", 0), d.get("n_dst", 0)))
    main_pair = (main_dir["source_rotamer"], main_dir["target_rotamer"])
    scale = float(main_dir["latent_scale"])
    print(f"controls matched to {a.aa} {main_pair[0]}->{main_pair[1]} "
          f"in the {a.frame} frame, scale {scale:.4f}")

    sub = ceil[(ceil.native_aa == a.aa)
               & (ceil.native_rotamer == main_pair[0])].copy()
    sub["chain_key"] = sub.pdb_id + "_" + sub.chain
    sub = sub[sub.chain_key.map(lambda c: split.get(c, "test")) == "test"]
    sub = sub.iloc[rng.permutation(len(sub))[:a.n_residues]].reset_index(drop=True)
    print(f"{len(sub)} residues in {sub.chain_key.nunique()} test chains")

    # shuffled-label directions, built exactly like the real one
    shuffled_dirs = []
    if "shuffled" in a.controls:
        fitrows = probe_rows[(probe_rows.aa3 == a.aa)
                             & (probe_rows.split == "fit")]
        keys = set(zip(fitrows.chain, fitrows.resi))
        Zfit, yfit = [], []
        for f in sorted(Path(a.cache).glob("*.npz")):
            if split.get(f.stem) != "fit":
                continue
            d = np.load(f, allow_pickle=True)
            col = "z_canon" if a.frame == "canonical" else "z"
            for i in np.flatnonzero(d["target"]):
                if (f.stem, int(i)) in keys and np.isfinite(d[col][i]).all():
                    Zfit.append(d[col][i])
                    yfit.append(fitrows[(fitrows.chain == f.stem)
                                        & (fitrows.resi == int(i))
                                        ].native_rotamer.iloc[0])
        Zfit, yfit = np.array(Zfit), np.array(yfit)
        for k in range(a.n_perm):
            r2 = np.random.default_rng(a.seed * 7919 + k)
            yp = yfit[r2.permutation(len(yfit))]
            dv, _ = P.mean_diff_direction(Zfit, yp, main_pair[0], main_pair[1])
            if dv is not None:
                shuffled_dirs.append(dv)
        print(f"  {len(shuffled_dirs)} shuffled-label directions "
              f"from {len(Zfit)} fit-split latents")

    ae = Model(a.ckpt)
    cfg = dict(seed=a.seed, ckpt_sha256=checkpoint_sha256(a.ckpt), aa=a.aa,
               frame=a.frame, main_pair=list(main_pair), scale=scale,
               n_residues=len(sub), n_random=a.n_random, n_perm=a.n_perm,
               alphas=alphas.tolist(), controls=a.controls, args=vars(a))

    rows, coll_rows = [], []
    t0 = time.time()
    for key, grp in sub.groupby("chain_key"):
        pid, chain = grp.pdb_id.iloc[0], grp.chain.iloc[0]
        meta = chains.loc[(pid, chain)]
        npz = Path(a.cache) / f"{key}.npz"
        if not npz.exists():
            continue
        cd = np.load(npz, allow_pickle=True)
        st = D.load_chain(meta.path, chain)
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
                rc = (np.nan_to_num(coords) - org) @ Rm.T
                rc = np.where(mask[..., None], rc, np.nan)
            else:
                Z = cd["z"].astype(np.float64)
                rc = coords
            nat = centred_native(rc)
            ca = ca_nm(rc)
            H = S.Harness(ae, Z, ca, nat, mask, resname, st["resseq"])
            dvec = np.array(main_dir["direction"])

            def run(did, cond, vec, idx, alphagrid, Zuse=None):
                H2 = H if Zuse is None else S.Harness(
                    ae, Zuse, ca, nat, mask, resname, st["resseq"])
                _, decs = H2.sweep(idx, vec, alphagrid, scale)
                for al, dec in zip(alphagrid, decs):
                    dres = S.decoded_resname(dec["aatype"])
                    tors = M.torsion_pair(dec["coords_ang"], nat, mask,
                                          st["resseq"])
                    m = M.all_metrics(dec["coords_ang"], dec["atom_mask"], dres,
                                      nat, mask, resname, st["resseq"], i,
                                      torsions=tors)
                    r = base_row(pid, chain, meta, st, i, resname, cond, did,
                                 a.frame, al, a.seed, main_pair[0],
                                 main_pair[1], m, dres, aatype,
                                 dec["seq_logits"], row)
                    if idx != i:
                        r["edited_resi"] = int(idx)
                    rows.append(r)
                return decs

            if "fitted" in a.controls:
                run(main_dir["direction_id"], "fitted", dvec, i, pos_alphas)

            if "random" in a.controls:
                for rk, v in enumerate(random_unit(
                        np.random.default_rng(a.seed * 104729 + i), a.n_random)):
                    run(f"random_{rk}", "random", v, i, pos_alphas)

            if "shuffled" in a.controls:
                for pk, v in enumerate(shuffled_dirs):
                    run(f"shuffled_{pk}", "shuffled", v, i, pos_alphas)

            if "offtarget" in a.controls:
                # a different residue of the SAME type where possible, so the
                # only difference from the real edit is where it was applied
                cand = [j for j in np.flatnonzero(resname == a.aa) if j != i]
                if not cand:
                    cand = [j for j in range(len(resname)) if j != i]
                if cand:
                    j = int(cand[np.random.default_rng(a.seed + i).integers(len(cand))])
                    run(f"offtarget:{main_dir['direction_id']}", "offtarget",
                        dvec, j, pos_alphas)

            if "sampled_z" in a.controls:
                col = "z_canon_sample" if a.frame == "canonical" else "z_sample"
                Zs = Z.copy()
                zs = cd[col][i]
                if np.isfinite(zs).all():
                    Zs[i] = zs
                    run(main_dir["direction_id"], "sampled_z", dvec, i,
                        pos_alphas, Zuse=Zs)

            if "collateral" in a.controls:
                decs = H.sweep(i, dvec, pos_alphas, scale)[1]
                seq, space = S.neighbour_sets(rc[:, iCA], i)
                for al, dec in zip(pos_alphas, decs):
                    dres = S.decoded_resname(dec["aatype"])
                    cs = collateral_stats(dec, nat, mask, resname, dres, i,
                                          seq, space, aatype)
                    tors = M.torsion_pair(dec["coords_ang"], nat, mask,
                                          st["resseq"])
                    m = M.all_metrics(dec["coords_ang"], dec["atom_mask"], dres,
                                      nat, mask, resname, st["resseq"], i,
                                      torsions=tors)
                    on_target = M.sidechain_rmsd(
                        dec["coords_ang"], nat, mask & dec["atom_mask"], resname, i)
                    for scope in ("seq", "space"):
                        c = cs[scope]
                        r = base_row(pid, chain, meta, st, i, resname,
                                     f"collateral_{scope}",
                                     main_dir["direction_id"], a.frame, al,
                                     a.seed, main_pair[0], main_pair[1], m,
                                     dres, aatype, dec["seq_logits"], row)
                        r.update(
                            collateral_sc_rmsd=c["sc_rmsd"],
                            collateral_identity_flips=c["identity_flips"],
                            collateral_rotamer_changes=c["rotamer_changes"],
                            collateral_new_clashes=c["new_clashes"],
                            n_neighbours_seq=cs["seq"]["n"],
                            n_neighbours_space=cs["space"]["n"],
                            specificity_ratio=(
                                float(on_target / c["sc_rmsd"])
                                if np.isfinite(c["sc_rmsd"]) and c["sc_rmsd"] > 0
                                else np.nan))
                        rows.append(r)
        print(f"  {key}: {len(rows)} rows, {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    write_table(df, a.out, cfg)
    print(f"\nwrote {a.out}: {len(df)} rows")
    for cond, g in df.groupby("condition"):
        print(f"  {cond:20s} n={len(g):6d}  "
              f"reached {g.reached_target.mean():.3f}  "
              f"identity {g.identity_kept.mean():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
