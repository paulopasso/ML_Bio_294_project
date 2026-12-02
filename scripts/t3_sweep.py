#!/usr/bin/env python
"""T3: the main steering sweep.

For every selected residue, every direction and every dose, edit one residue's
latent, decode with Calpha held fixed, and record every T4 metric. Writes
`results/sweep.parquet`.

Three things this script refuses to do, because the plan forbids them and
because each one would make the result unreadable:

  * collapse the dose sweep to a single alpha --- the deliverable is a curve;
  * report a rate without the matched unedited row (alpha = 0) in the same
    table, which is the per-residue tie to the T1 ceiling;
  * drop `outlier` rotamers, which are the smearing signal.

Both frames are run (see `latentrot.steer`). The forced-sequence ablation is
run as a separate `condition` on the same residues and doses, so the pairing
is exact.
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
from latentrot import steer as S
from latentrot.io import write_table
from latentrot.model import Model, ca_nm, centred_native, checkpoint_sha256


def pick_residues(ceil: pd.DataFrame, split: dict, aa: str, which: str,
                  n: int, seed: int) -> pd.DataFrame:
    """Residues to steer: uniform random within the requested split.

    Uniform rather than class-stratified on purpose. Oversampling the
    minority rotamers would buy tighter error bars on the interesting
    transitions at the cost of making every aggregate rate a weighted
    estimate, and the plan already requires per-class reporting, so the
    unbiased sample is the one that keeps both readable.
    """
    df = ceil[(ceil.native_aa == aa) & (ceil.native_rotamer != "")].copy()
    df["chain_key"] = df.pdb_id + "_" + df.chain
    df = df[df.chain_key.map(lambda c: split.get(c, "test")) == which]
    if n and len(df) > n:
        rng = np.random.default_rng(seed)
        df = df.iloc[rng.permutation(len(df))[:n]]
    return df.reset_index(drop=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ceiling", default="results/ceiling.parquet")
    p.add_argument("--directions", default="results/probes/directions.json")
    p.add_argument("--split", default="results/probes/chain_split.json")
    p.add_argument("--cache", default="cache/latents")
    p.add_argument("--chains", default="data/chains.parquet")
    p.add_argument("--ckpt", default="checkpoints/AE1_ucond_512.ckpt")
    p.add_argument("--aa", default="LEU")
    p.add_argument("--which", default="test", choices=["test", "fit"])
    p.add_argument("--n-residues", type=int, default=200)
    p.add_argument("--n-alpha", type=int, default=10,
                   help="points per sign; the grid is 2n+1 including alpha=0")
    p.add_argument("--alpha-lo", type=float, default=0.1)
    p.add_argument("--alpha-hi", type=float, default=8.0,
                   help="T2 measures that moving a canonical-frame latent "
                        "from one class mean to another takes alpha 2.5-5.1, "
                        "so the grid has to reach past that to show "
                        "saturation and overshoot rather than stopping "
                        "mid-transition")
    p.add_argument("--frames", nargs="*", default=["global", "canonical"])
    p.add_argument("--kinds", nargs="*",
                   default=["d_raw_mean", "d_raw_logit", "d_orth", "d_soft"])
    p.add_argument("--global-kinds", nargs="*", default=["d_raw_mean"],
                   help="kinds to run in the global frame. The full cross "
                        "product is run in the canonical frame; the global "
                        "frame only needs the headline direction, because "
                        "the question it answers is whether the frame alone "
                        "accounts for the difference")
    p.add_argument("--forced-kinds", nargs="*", default=["d_raw_mean"],
                   help="kinds that also get the forced-sequence ablation")
    p.add_argument("--pairs", nargs="*", default=None,
                   help="restrict to these src->dst transitions, e.g. "
                        "mt->tp tp->mt. The main sweep runs the dominant "
                        "pair in both directions, which for LEU covers 90.4%% "
                        "of residues; the minor pairs are run separately at "
                        "lower resolution, because every extra target "
                        "multiplies the decode count by the number of "
                        "direction families")
    p.add_argument("--allow-outlier-target", action="store_true",
                   help="also steer toward the `outlier` class. Off by "
                        "default: `outlier` is not a conformational state but "
                        "the absence of one, so it is not a coherent target, "
                        "though it is always recorded as an OUTCOME")
    p.add_argument("--forced-seq", action="store_true", default=True)
    p.add_argument("--no-forced-seq", dest="forced_seq", action="store_false")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/sweep.parquet")
    a = p.parse_args()

    ceil = pd.read_parquet(a.ceiling)
    split = json.loads(Path(a.split).read_text())
    dirs = json.loads(Path(a.directions).read_text())
    chains = pd.read_parquet(a.chains).set_index(["pdb_id", "chain"])
    alphas = S.alpha_grid(a.n_alpha, a.alpha_lo, a.alpha_hi)

    targets = pick_residues(ceil, split, a.aa, a.which, a.n_residues, a.seed)
    print(f"{len(targets)} {a.aa} residues in {targets.chain_key.nunique()} "
          f"{a.which} chains; {len(alphas)} doses")

    by_frame_aa = {}
    for d in dirs:
        if d["aa"] != a.aa or d["frame"] not in a.frames:
            continue
        if d["kind"] not in a.kinds:
            continue
        if d["target_rotamer"] == "outlier" and not a.allow_outlier_target:
            continue
        if a.pairs and f"{d['source_rotamer']}->{d['target_rotamer']}" not in a.pairs:
            continue
        if d["frame"] == "global" and d["kind"] not in a.global_kinds:
            continue
        by_frame_aa.setdefault(d["frame"], []).append(d)
    for f, v in by_frame_aa.items():
        print(f"  {f}: {len(v)} directions "
              f"({sorted({x['kind'] for x in v})})")

    ae = Model(a.ckpt)
    cfg = dict(seed=a.seed, ckpt_sha256=checkpoint_sha256(a.ckpt), aa=a.aa,
               split=a.which, n_residues=len(targets), alphas=alphas.tolist(),
               frames=a.frames, kinds=a.kinds, forced_seq=a.forced_seq,
               n_directions={k: len(v) for k, v in by_frame_aa.items()},
               alpha_unit="per-dimension latent std of the fitting cloud",
               args=vars(a))

    rows: list[dict] = []
    t0 = time.time()
    for key, grp in targets.groupby("chain_key"):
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
            for frame in a.frames:
                if frame == "global":
                    Z = cd["z"]
                    nat = centred_native(coords)
                    ca = ca_nm(coords)
                    nmask, nres = mask, resname
                else:
                    if i not in rot_idx:
                        continue
                    k = rot_idx.index(i)
                    Z = cd["rot_Z"][k]
                    Rm = cd["rot_R"][k].astype(np.float64)
                    org = cd["rot_origin"][k].astype(np.float64)
                    rc = (np.nan_to_num(coords) - org) @ Rm.T
                    rc = np.where(mask[..., None], rc, np.nan)
                    nat = centred_native(rc)
                    ca = ca_nm(rc)
                    nmask, nres = mask, resname

                H = S.Harness(ae, Z, ca, nat, nmask, nres, st["resseq"])
                for dd in by_frame_aa.get(frame, []):
                    if dd["source_rotamer"] != row.native_rotamer:
                        continue
                    dvec = np.array(dd["direction"], dtype=np.float64)
                    # Dose unit comes from the FITTING cloud, recorded in
                    # T2, not from this protein's own latents: a dose must
                    # mean the same thing in every chain, and the random
                    # control in T5 reads the same number.
                    scale = float(dd["latent_scale"])
                    conds = [("edit", False)]
                    if a.forced_seq and dd["kind"] in a.forced_kinds:
                        conds.append(("edit_forced_seq", True))
                    for cond, forced in conds:
                        _, decs = H.sweep(i, dvec, alphas, scale,
                                          force_native_seq=forced)
                        for al, dec in zip(alphas, decs):
                            dres = S.decoded_resname(dec["aatype"])
                            use_res = resname if forced else dres
                            tors = M.torsion_pair(dec["coords_ang"], nat,
                                                  nmask, st["resseq"])
                            m = M.all_metrics(
                                dec["coords_ang"], dec["atom_mask"], use_res,
                                nat, nmask, resname, st["resseq"], i,
                                torsions=tors)
                            lg = dec["seq_logits"][i].copy()
                            nl = lg[aatype[i]]
                            lg[aatype[i]] = -np.inf
                            kept = bool(dres[i] == resname[i])
                            reached = bool(m["decoded_rotamer"] == dd["target_rotamer"])
                            rows.append(dict(
                                pdb_id=pid, chain=chain, entity_id=meta.entity_id,
                                resi=i, resseq=int(st["resseq"][i]),
                                native_aa=resname[i], decoded_aa=dres[i],
                                condition=cond, direction_id=dd["direction_id"],
                                frame=frame, step=float(al), alpha=float(al),
                                seed=a.seed, z_source="mean",
                                source_rotamer=dd["source_rotamer"],
                                target_rotamer=dd["target_rotamer"],
                                native_rotamer=m["native_rotamer"],
                                decoded_rotamer=m["decoded_rotamer"],
                                native_bin=m["native_bin"],
                                decoded_bin=m["decoded_bin"],
                                native_mode_dist=m["native_mode_dist"],
                                decoded_mode_dist=m["decoded_mode_dist"],
                                chi1=m["decoded_chi1"], chi2=m["decoded_chi2"],
                                chi1_native=m["native_chi1"],
                                chi2_native=m["native_chi2"],
                                chi1_err=m["chi1_err"], chi2_err=m["chi2_err"],
                                identity_kept=kept,
                                logit_margin=float(nl - lg.max()),
                                reached_target=reached,
                                joint_success=bool(reached and kept),
                                bb_rmsd_NCO=m["bb_rmsd_NCO"], cb_dev=m["cb_dev"],
                                max_vdw_overlap=m["max_vdw_overlap"],
                                n_clashes=m["n_clashes"],
                                n_clashes_native=m["n_clashes_native"],
                                max_vdw_overlap_native=m["max_vdw_overlap_native"],
                                rotamer_outlier=bool(m["rotamer_outlier"]),
                                bond_z_max=m["bond_z_max"],
                                bond_z_mean=m["bond_z_mean"],
                                angle_z_max=m["angle_z_max"],
                                angle_z_mean=m["angle_z_mean"],
                                cb_chirality_ok=m["cb_chirality_ok"],
                                phi_shift=m["phi_shift"], psi_shift=m["psi_shift"],
                                phi_shift_nb=m["phi_shift_nb"],
                                psi_shift_nb=m["psi_shift_nb"],
                                sc_rmsd=m["sc_rmsd"],
                                sasa_rel=float(row.sasa_rel),
                                ss_dssp=str(row.ss_dssp),
                                resolution=float(meta.resolution),
                                chain_len=int(meta.chain_len),
                            ))
        el = time.time() - t0
        print(f"  {key}: {len(rows)} rows, {el:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    if not len(df):
        # An empty sweep is always a misconfiguration, never a result, and it
        # used to be silent: unquoted `--pairs mt->tp` in a shell script is
        # read as a redirection, so the filter matched nothing and an empty
        # Parquet file was written with a zero exit status.
        raise SystemExit(
            f"no rows produced. Directions matched per frame: "
            f"{ {k: len(v) for k, v in by_frame_aa.items()} }; "
            f"requested pairs {a.pairs}; "
            f"native classes among the targets "
            f"{sorted(set(targets.native_rotamer))}. If --pairs was passed "
            f"from a shell script, check it is quoted: bash reads the bare "
            f"'>' in mt->tp as a redirection.")
    write_table(df, a.out, cfg)
    print(f"\nwrote {a.out}: {len(df)} rows")
    if len(df):
        for frame in df.frame.unique():
            s = df[(df.frame == frame) & (df.condition == "edit")
                   & (df.direction_id.str.startswith("d_raw_mean"))]
            if not len(s):
                continue
            print(f"  {frame} d_raw_mean joint success by alpha:")
            for al, g in s.groupby("alpha"):
                if al < 0:
                    continue
                print(f"    a={al:5.2f}  reached {g.reached_target.mean():.3f}  "
                      f"identity {g.identity_kept.mean():.3f}  "
                      f"joint {g.joint_success.mean():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
