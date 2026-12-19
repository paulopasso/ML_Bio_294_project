#!/usr/bin/env python
"""T10: build and test a quantitative predictor of steerability.

The order of operations in this script is the deliverable, not an
implementation detail. It runs in four phases and each one is written to disk
before the next begins:

  phase 1  fit directions and measure the local quantities (the decoder's own
           identity margin, its slope along the direction, the distance between
           rotamer wells) for every type, including the four new ones.
  phase 2  turn those into predictions --- `alpha_reach`, `alpha_break_pred`,
           and the verdict `steerable iff alpha_reach < alpha_break` --- and
           write `results/t10_predictions.json`, with a SHA-256 printed to the
           log. Nothing has been steered at this point.
  phase 3  measure: sweep the four new types, and read the observed break and
           reach doses for LEU, VAL and MET out of Part A's existing sweeps
           without re-running them.
  phase 4  score. Calibrate on LEU alone, then apply that calibration unchanged
           to everything else.

The out-of-sample test is the point, so three things are deliberately not done.
The gradient estimator is chosen on LEU and then frozen; the reference dose at
which the secant is taken is fixed from LEU and never read off a test type's
own sweep; and the calibration is a two-parameter fit, so "calibrated on LEU"
cannot quietly mean "flexible enough to fit anything".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from laprot.canonical import backbone_frame
from laprot.constants import AA3, AA_INDEX, ATOM37_INDEX
from latentrot import law as LW
from latentrot import dataset as D
from latentrot import metrics as M
from latentrot import probes as PR
from latentrot import rotamers as R
from latentrot import steer as ST
from latentrot.io import write_table
from latentrot.model import Model, ca_nm, centred_native, checkpoint_sha256

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t9_budget import load_canon  # noqa: E402

iN, iCA, iC = (ATOM37_INDEX[a] for a in ("N", "CA", "C"))
CALIBRATION_TYPE = "LEU"
NEW_TYPES = ("SER", "ILE", "GLN", "LYS")
PARTA_TYPES = ("LEU", "VAL", "MET")


def dominant_pair(labels, min_n: int = 40):
    """The (src, dst) rotamer transition with the most support, outliers excluded.

    Ranked by min(n_src, n_dst) rather than n_src alone. Ranking by the source
    alone picks whichever transition happens to leave the most populated well
    and can land on a destination with a handful of members, which is the bug
    that sent Part A's controls to a 45-residue target before it was caught.
    """
    vals, cnt = np.unique([l for l in labels if l not in ("", "outlier")],
                          return_counts=True)
    pop = dict(zip(vals.tolist(), cnt.tolist()))
    best, score = None, -1
    for s in pop:
        for d in pop:
            if s == d:
                continue
            k = min(pop[s], pop[d])
            if k > score and pop[s] >= min_n and pop[d] >= min_n:
                best, score = (s, d), k
    return best, pop


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--chains", default="data/chains.parquet")
    p.add_argument("--ckpt", default="checkpoints/AE1_ucond_512.ckpt")
    p.add_argument("--cache", default="cache/canon")
    p.add_argument("--sweeps", nargs="*", default=[
        "results/sweep.parquet", "results/sweep_VAL.parquet",
        "results/sweep_MET.parquet"])
    p.add_argument("--ref-alpha", type=float, default=4.92,
                   help="dose at which the secant is taken; FIXED from LEU")
    p.add_argument("--alpha-hi", type=float, default=8.0)
    p.add_argument("--n-alpha", type=int, default=13)
    p.add_argument("--grad-residues", type=int, default=40,
                   help="residues per type for the margin/gradient measurement")
    p.add_argument("--sweep-residues", type=int, default=60,
                   help="residues per NEW type for the measurement sweep")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reuse-sweep", action="store_true",
                   help="load results/sweep_new_types.parquet instead of "
                        "re-sweeping the four new types; the sweep is "
                        "deterministic given the seed, so this only skips "
                        "recomputation")
    p.add_argument("--predictions", default="results/t10_predictions.json")
    p.add_argument("--out", default="results/steerability.parquet")
    p.add_argument("--meta", default="results/steerability_meta.json")
    a = p.parse_args()

    df, Z = load_canon(a.cache, "canon")
    chains = pd.read_parquet(a.chains).set_index(["pdb_id", "chain"])
    ae = Model(a.ckpt)
    rng = np.random.default_rng(a.seed)
    cfg = dict(seed=a.seed, ckpt=a.ckpt, ckpt_sha256=checkpoint_sha256(a.ckpt),
               ref_alpha=a.ref_alpha, alpha_hi=a.alpha_hi, n_alpha=a.n_alpha,
               grad_residues=a.grad_residues, sweep_residues=a.sweep_residues,
               calibration_type=CALIBRATION_TYPE, new_types=list(NEW_TYPES),
               note="T10; predictions written before measurement")
    meta = dict(config=cfg)
    alphas = ST.alpha_grid(a.n_alpha, 0.1, a.alpha_hi, signed=True)

    # =================================================== phase 1
    print("=== phase 1: directions and local quantities")
    types_all = PARTA_TYPES + NEW_TYPES
    local = {}
    for aa in types_all:
        m = (df.native_aa.to_numpy() == aa)
        rot = df.native_rotamer.to_numpy()[m]
        if m.sum() < 100:
            print(f"  {aa}: only {m.sum()} residues, skipped")
            continue
        pair, pop = dominant_pair(rot)
        if pair is None:
            print(f"  {aa}: no transition with enough support; pop={pop}")
            continue
        src, dst = pair
        Zt = Z[m]
        d, info = PR.mean_diff_direction(Zt, rot, src, dst)
        if d is None:
            continue
        scale = PR.dose_scale(Zt)
        reach = LW.alpha_reach(Zt, rot, src, dst, d, scale)
        # `reach` and `info` both report n_src/n_dst, for the same two wells
        # but counted at different stages (direction fit vs reach estimate).
        # Collisions are prefixed rather than silently resolved by dict order,
        # so if the two ever disagree it is visible in the meta.
        entry = dict(src=src, dst=dst, direction=d.tolist(),
                     latent_scale=scale, population=pop,
                     direction_id=f"d_raw_mean:{src}->{dst}",
                     n_fit=int(m.sum()))
        entry.update(reach)
        for k, v in info.items():
            if k == "classes":
                continue
            entry[k if k not in entry else f"fit_{k}"] = v
        local[aa] = entry
        print(f"  {aa}: {src}->{dst}  n_src={reach['n_src']} n_dst={reach['n_dst']}  "
              f"scale={scale:.4f}  alpha_reach={reach['alpha_reach']:.3f}  "
              f"reach_half={reach['alpha_reach_half']:.3f}")

    # margins and gradients, per residue
    print("\n  measuring decoder margins and slopes")
    grad_rows = []
    t0 = time.time()
    for aa in local:
        sel = df[(df.native_aa == aa) & (df.native_rotamer == local[aa]["src"])]
        if len(sel) > a.grad_residues:
            sel = sel.iloc[rng.permutation(len(sel))[:a.grad_residues]]
        d = np.array(local[aa]["direction"])
        scale = local[aa]["latent_scale"]
        for _, row in sel.iterrows():
            try:
                meta_ch = chains.loc[(row.pdb_id, row.chain)]
                st = D.load_chain(meta_ch.path, row.chain)
            except Exception:
                continue
            coords, mask, resname = st["coords"], st["mask"], st["resname"]
            i = int(row.resi)
            if not (mask[i, iN] and mask[i, iCA] and mask[i, iC]):
                continue
            aat = np.array([AA_INDEX[r] for r in resname])
            Rm = backbone_frame(coords[i, iN], coords[i, iCA], coords[i, iC])
            rc = (np.nan_to_num(coords) - coords[i, iCA]) @ Rm.T
            rc = np.where(mask[..., None], rc, np.nan)
            Zc = ae.encode(rc, mask, aat, st["resseq"])["mean"].astype(float)
            ca = ca_nm(rc)
            prof = LW.margin_profile(ae, Zc, ca, i, resname[i], d, scale,
                                     operating_alpha=a.ref_alpha,
                                     ref_alpha=a.ref_alpha)
            m0 = prof["at_zero"]["margin"]
            for name, g in (("tangent@0", prof["at_zero"]["margin_gradient"]),
                            ("tangent@operating",
                             prof["at_operating"]["margin_gradient"]),
                            ("secant", prof["secant"]["margin_gradient"])):
                grad_rows.append(dict(
                    pdb_id=row.pdb_id, chain=row.chain, resi=i,
                    resseq=int(row.resseq), native_aa=aa,
                    condition="margin", direction_id=local[aa]["direction_id"],
                    frame="canonical", step=0.0, alpha=0.0, seed=a.seed,
                    margin_native=float(m0), margin_gradient=float(g),
                    margin_gradient_method=name,
                    margin_competitor=prof["at_zero"]["competitor"],
                    alpha_break_pred=float(LW.alpha_break(m0, g)),
                    alpha_reach_pred=float(local[aa]["alpha_reach_half"]),
                    ref_alpha=a.ref_alpha,
                    source_rotamer=local[aa]["src"],
                    target_rotamer=local[aa]["dst"],
                ))
        print(f"    {aa}: {len(sel)} residues  ({time.time()-t0:.0f}s)")
    gdf = pd.DataFrame(grad_rows)

    # =================================================== phase 2
    print("\n=== phase 2: predictions, written BEFORE any measurement")
    pred = dict(ref_alpha=a.ref_alpha, calibration_type=CALIBRATION_TYPE,
                note=("alpha_break_pred is the median over residues of "
                      "margin_native / |slope|; alpha_reach is the half-gap "
                      "between class means along the direction, in dose units"),
                per_type={})
    for aa in local:
        g = gdf[gdf.native_aa == aa]
        if not len(g):
            continue
        entry = dict(src=local[aa]["src"], dst=local[aa]["dst"],
                     alpha_reach=local[aa]["alpha_reach_half"],
                     n_residues=int(g.resi.nunique()))
        for name, gg in g.groupby("margin_gradient_method"):
            fin = gg[np.isfinite(gg.alpha_break_pred)]
            med_m = float(gg.margin_native.median())
            med_g = float(gg.margin_gradient.median())
            # Two aggregates, and the stable one is the headline.
            #
            # `median_of_ratios` is the median over residues of
            # margin / |slope|. It is unusable as a point estimate here
            # because the slopes straddle zero --- a residue whose margin is
            # locally INCREASING contributes +inf, so the median is dragged by
            # how many residues happen to fall on each side rather than by how
            # fast identity erodes.
            #
            # `median_alpha_break` instead asks when the MEDIAN residue's
            # margin reaches zero: median margin divided by the magnitude of
            # the median slope. That is a ratio of two well-behaved order
            # statistics, it has no pole, and it is the quantity the observed
            # 50%-retention dose is the empirical counterpart of --- the
            # observed break is also a median over residues, not a mean of
            # per-residue breaks.
            stable = LW.alpha_break(med_m, med_g)
            entry[name] = dict(
                median_margin=med_m, median_gradient=med_g,
                median_alpha_break=float(stable),
                median_of_ratios=(float(fin.alpha_break_pred.median())
                                  if len(fin) else float("inf")),
                frac_never_breaks=float(
                    (~np.isfinite(gg.alpha_break_pred)).mean()),
                frac_gradient_positive=float((gg.margin_gradient >= 0).mean()),
                predicted_steerable=bool(
                    local[aa]["alpha_reach_half"] < stable),
            )
        pred["per_type"][aa] = entry
        print(f"  {aa}: reach={entry['alpha_reach']:.2f}  "
              + "  ".join(f"{k.split('@')[0][:7]}:break={entry[k]['median_alpha_break']:.2f}"
                          f"/steer={entry[k]['predicted_steerable']}"
                          for k in ("tangent@0", "tangent@operating", "secant")
                          if k in entry))
    Path(a.predictions).write_text(json.dumps(pred, indent=1, default=str))
    sha = hashlib.sha256(Path(a.predictions).read_bytes()).hexdigest()
    print(f"\n  wrote {a.predictions}")
    print(f"  SHA-256 {sha}")
    print("  (predictions above are now fixed on disk; measurement follows)")
    meta["predictions"] = pred
    meta["predictions_sha256"] = sha

    # =================================================== phase 3
    print("\n=== phase 3: measurement")
    reuse_path = Path("results/sweep_new_types.parquet")
    if a.reuse_sweep and reuse_path.exists():
        new_df = pd.read_parquet(reuse_path)
        print(f"  --reuse-sweep: loaded {reuse_path} ({len(new_df)} rows) "
              f"instead of re-sweeping")
        rows = None
    else:
        rows = []
    for aa in (() if rows is None else NEW_TYPES):
        if aa not in local:
            continue
        src = local[aa]["src"]
        d = np.array(local[aa]["direction"])
        scale = local[aa]["latent_scale"]
        sel = df[(df.native_aa == aa) & (df.native_rotamer == src)]
        if len(sel) > a.sweep_residues:
            sel = sel.iloc[rng.permutation(len(sel))[:a.sweep_residues]]
        t1 = time.time()
        for _, row in sel.iterrows():
            try:
                meta_ch = chains.loc[(row.pdb_id, row.chain)]
                st = D.load_chain(meta_ch.path, row.chain)
            except Exception:
                continue
            coords, mask, resname = st["coords"], st["mask"], st["resname"]
            i = int(row.resi)
            if not (mask[i, iN] and mask[i, iCA] and mask[i, iC]):
                continue
            aat = np.array([AA_INDEX[r] for r in resname])
            Rm = backbone_frame(coords[i, iN], coords[i, iCA], coords[i, iC])
            rc = (np.nan_to_num(coords) - coords[i, iCA]) @ Rm.T
            rc = np.where(mask[..., None], rc, np.nan)
            Zc = ae.encode(rc, mask, aat, st["resseq"])["mean"].astype(float)
            nat = centred_native(rc)
            ca = ca_nm(rc)
            H = ST.Harness(ae, Zc, ca, nat, mask, resname, st["resseq"])
            _, decs = H.sweep(i, d, alphas, scale)
            for al, dec in zip(alphas, decs):
                dres = ST.decoded_resname(dec["aatype"])
                tors = M.torsion_pair(dec["coords_ang"], nat, mask, st["resseq"])
                mm = M.all_metrics(dec["coords_ang"], dec["atom_mask"], dres,
                                   nat, mask, resname, st["resseq"], i,
                                   torsions=tors)
                lg = dec["seq_logits"][i].copy()
                nl = lg[aat[i]]
                lg[aat[i]] = -np.inf
                kept = bool(dres[i] == resname[i])
                reached = bool(mm["decoded_rotamer"] == local[aa]["dst"])
                rows.append(dict(
                    pdb_id=row.pdb_id, chain=row.chain, resi=i,
                    resseq=int(row.resseq), native_aa=aa, decoded_aa=dres[i],
                    condition="edit", direction_id=local[aa]["direction_id"],
                    frame="canonical", step=float(al), alpha=float(al),
                    seed=a.seed, z_source="mean",
                    source_rotamer=src, target_rotamer=local[aa]["dst"],
                    native_rotamer=mm["native_rotamer"],
                    decoded_rotamer=mm["decoded_rotamer"],
                    native_bin=mm["native_bin"], decoded_bin=mm["decoded_bin"],
                    native_mode_dist=mm["native_mode_dist"],
                    decoded_mode_dist=mm["decoded_mode_dist"],
                    chi1=mm["decoded_chi1"], chi2=mm["decoded_chi2"],
                    chi1_native=mm["native_chi1"], chi2_native=mm["native_chi2"],
                    chi1_err=mm["chi1_err"], chi2_err=mm["chi2_err"],
                    identity_kept=kept, logit_margin=float(nl - lg.max()),
                    reached_target=reached,
                    joint_success=bool(reached and kept),
                    bb_rmsd_NCO=mm["bb_rmsd_NCO"], cb_dev=mm["cb_dev"],
                    max_vdw_overlap=mm["max_vdw_overlap"],
                    n_clashes=mm["n_clashes"],
                    n_clashes_native=mm["n_clashes_native"],
                    rotamer_outlier=bool(mm["rotamer_outlier"]),
                    bond_z_max=mm["bond_z_max"], angle_z_max=mm["angle_z_max"],
                    sc_rmsd=mm["sc_rmsd"], sasa_rel=float(row.sasa_rel),
                    ss_dssp=str(row.ss_dssp),
                ))
        print(f"  {aa}: {sel.resi.nunique()} residues swept "
              f"({time.time()-t1:.0f}s, {len(rows)} rows so far)")

    if rows is not None:
        new_df = pd.DataFrame(rows)
        if len(new_df):
            write_table(new_df, "results/sweep_new_types.parquet", cfg)
            print(f"  wrote results/sweep_new_types.parquet: {len(new_df)} rows")

    # observed doses, new types from the sweep just run and Part A types from
    # Part A's own tables --- not re-run, so Part A's numbers stay untouched
    obs = {}
    for aa in NEW_TYPES:
        g = new_df[new_df.native_aa == aa] if len(new_df) else new_df
        if len(g):
            obs[aa] = dict(
                alpha_break_obs=LW.observed_break(g),
                alpha_reach_obs=LW.observed_reach(g),
                joint_rate_max=float(g.groupby("alpha").joint_success.mean().max()),
                identity_at_ref=float(
                    g[np.isclose(g.alpha, g.alpha[g.alpha > 0].min())]
                    .identity_kept.mean()),
                n=int(g.resi.nunique()), source="this script")
    for s in a.sweeps:
        if not Path(s).exists():
            continue
        t = pd.read_parquet(s)
        t = t[(t.frame == "canonical") & (t.condition == "edit")]
        for aa, g in t.groupby("native_aa"):
            if aa in obs or aa not in local:
                continue
            # Part A's sweeps hold several direction families and both
            # transition directions in one table --- LEU alone has twelve.
            # Pooling them would measure a different thing from the single
            # direction phase 1 fitted, so the observed dose is read off the
            # matching direction_id only. Without this the predicted and the
            # observed quantities are not comparable at all.
            want = local[aa]["direction_id"]
            fam = want.split(":")[0]
            # Two different poolings, because they answer two questions and
            # conflating them is how this went wrong twice.
            #
            #   family  = every transition of the headline direction family
            #             (d_raw_mean). This reproduces Part A / T6's per-type
            #             rate exactly -- VAL 0.515 and MET 0.948 -- which is
            #             what the plan pre-registered, so it is the number the
            #             pre-registered test is scored against.
            #   matched = the single transition phase 1 actually fitted. The
            #             predicted reach and break are properties of that one
            #             transition, so this is the only pooling they can
            #             honestly be compared with.
            #
            # What is never done is pooling across direction FAMILIES. LEU's
            # sweep holds six of them and the ablations mostly fail (d_soft_100
            # reaches 0.035), so averaging them with the headline method would
            # report the mean of a method and its own ablations.
            gfam = g[g.direction_id.str.startswith(fam + ":")]
            gg = g[g.direction_id == want]
            if not len(gg) or not len(gfam):
                print(f"    {aa}: no rows for {want} in {Path(s).name}; "
                      f"available {sorted(g.direction_id.unique())}")
                continue
            obs[aa] = dict(
                alpha_break_obs=LW.observed_break(gg),
                alpha_reach_obs=LW.observed_reach(gg),
                joint_rate_max=float(
                    gg.groupby("alpha").joint_success.mean().max()),
                n=int(gg.resi.nunique()), source=str(s),
                direction_id=want, pooling="matched transition",
                # the pre-registered comparison
                joint_rate_max_family=float(
                    gfam.groupby("alpha").joint_success.mean().max()),
                alpha_break_obs_family=LW.observed_break(gfam),
                alpha_reach_obs_family=LW.observed_reach(gfam),
                n_family=int(gfam.resi.nunique()),
                n_transitions_in_family=int(gfam.direction_id.nunique()),
                n_families_in_file=int(
                    g.direction_id.str.split(":").str[0].nunique()))
    meta["observed"] = obs
    preg = {aa: dict(joint_rate_max=v["joint_rate_max_family"],
                     n=v["n_family"],
                     n_transitions=v["n_transitions_in_family"])
            for aa, v in obs.items() if "joint_rate_max_family" in v}
    meta["preregistered_joint_rates"] = preg
    if preg:
        print("\n  pre-registered comparison (headline direction family, "
              "pooled over its transitions --- the plan named VAL 0.515 and "
              "MET 0.948):")
        for aa, v in preg.items():
            print(f"    {aa}: joint_max={v['joint_rate_max']:.3f} "
                  f"(n={v['n']}, {v['n_transitions']} transitions)")
    print("\n  observed doses:")
    for aa, v in obs.items():
        print(f"    {aa}: break={v['alpha_break_obs']:.2f} "
              f"reach={v['alpha_reach_obs']:.2f} "
              f"joint_max={v['joint_rate_max']:.3f} n={v['n']} "
              f"[{Path(str(v['source'])).name}]")

    # =================================================== phase 4
    print("\n=== phase 4: scoring")
    scoring = {}
    for method in ("tangent@0", "tangent@operating", "secant"):
        pts = []
        for aa, v in pred["per_type"].items():
            if aa not in obs or method not in v:
                continue
            pts.append(dict(native_aa=aa,
                            alpha_break_pred=v[method]["median_alpha_break"],
                            alpha_break_obs=obs[aa]["alpha_break_obs"],
                            alpha_reach_pred=v["alpha_reach"],
                            alpha_reach_obs=obs[aa]["alpha_reach_obs"]))
        cal_pts = [q for q in pts if q["native_aa"] == CALIBRATION_TYPE]
        oos = [q for q in pts if q["native_aa"] != CALIBRATION_TYPE]
        # one calibration point cannot fit a line, so the LEU-only calibration
        # is an offset on the identity slope: predicted*1 + (obs - pred)
        cal = (dict(slope=1.0,
                    intercept=float(cal_pts[0]["alpha_break_obs"]
                                    - cal_pts[0]["alpha_break_pred"]),
                    n=1, kind="offset-only, one calibration type")
               if cal_pts and np.isfinite(cal_pts[0]["alpha_break_pred"])
               and np.isfinite(cal_pts[0]["alpha_break_obs"]) else {})
        scoring[method] = dict(
            points=pts, calibration=cal,
            all_types=LW.score(pts, cal=cal or None),
            out_of_sample=LW.score(oos, cal=cal or None),
            reach_score=LW.score(pts, "alpha_reach_pred", "alpha_reach_obs"),
        )
        s = scoring[method]["all_types"]
        o = scoring[method]["out_of_sample"]
        print(f"  {method:20s} all: n={s.get('n')} "
              f"r2={s.get('r2_about_identity', float('nan')):+.3f} "
              f"rho={s.get('spearman', float('nan')):+.3f}   "
              f"out-of-sample: n={o.get('n')} "
              f"r2={o.get('r2_about_identity', float('nan')):+.3f} "
              f"rho={o.get('spearman', float('nan')):+.3f}")
    meta["scoring"] = scoring

    # the law's verdict per type, predicted vs observed
    # The observed side of the law is measured in the SAME form as the
    # predicted side --- does the target get reached before identity breaks ---
    # rather than by thresholding a joint rate. Thresholding at 0.5 would call
    # VAL steerable on a joint rate of 0.515, when the thing to be explained is
    # precisely that VAL loses its identity while MET does not. Comparing
    # observed reach against observed break keeps the two sides commensurate
    # and keeps the test from turning on where a threshold is placed.
    print("\n  the law, per type (reach < break => steerable):")
    verdicts = {}
    for aa, v in pred["per_type"].items():
        if aa not in obs:
            continue
        brk = v["secant"]["median_alpha_break"]
        reach = v["alpha_reach"]
        want = bool(reach < brk)
        r_obs, b_obs = obs[aa]["alpha_reach_obs"], obs[aa]["alpha_break_obs"]
        got = bool(np.isfinite(r_obs) and r_obs < b_obs)
        verdicts[aa] = dict(alpha_reach=reach, alpha_break_pred=brk,
                            predicted_steerable=want,
                            alpha_reach_obs=float(r_obs),
                            alpha_break_obs=float(b_obs),
                            observed_joint_max=obs[aa]["joint_rate_max"],
                            observed_steerable=got, agrees=bool(want == got),
                            out_of_sample=bool(aa != CALIBRATION_TYPE))
        print(f"    {aa}: predicted reach={reach:.2f} < break={brk:.2f} ? {want}"
              f"   |   observed reach={r_obs:.2f} < break={b_obs:.2f} ? {got}"
              f"   (joint_max={obs[aa]['joint_rate_max']:.3f})  "
              f"{'AGREE' if want == got else 'DISAGREE'}"
              f"{'  [out-of-sample]' if aa != CALIBRATION_TYPE else ''}")
    meta["law_verdicts"] = verdicts
    n_ok = sum(v["agrees"] for v in verdicts.values())
    print(f"\n  law agrees on {n_ok}/{len(verdicts)} types "
          f"({sum(v['agrees'] and v['out_of_sample'] for v in verdicts.values())}"
          f"/{sum(v['out_of_sample'] for v in verdicts.values())} out of sample)")

    # An agreement count means nothing without the base rate. If the law
    # predicts the same verdict for every type then it has no discriminative
    # power whatever its hit rate, and the honest comparison is against the
    # constant predictor that always says so. This is computed rather than
    # left to the report, because it is the number that decides whether the
    # law is a law.
    preds = [v["predicted_steerable"] for v in verdicts.values()]
    obss = [v["observed_steerable"] for v in verdicts.values()]
    n = len(obss)
    best_const = max(sum(o is True for o in obss), sum(o is False for o in obss))
    degenerate = len(set(preds)) < 2
    meta["law_baseline"] = dict(
        n=n, n_agree=int(n_ok),
        predictor_is_constant=bool(degenerate),
        predicted_true=int(sum(preds)), observed_true=int(sum(obss)),
        best_constant_predictor_agrees=int(best_const),
        beats_constant=bool(n_ok > best_const))
    print(f"  baseline: the best constant predictor agrees on "
          f"{best_const}/{n}; the law agrees on {n_ok}/{n}")
    if degenerate:
        print("  WARNING: the law predicted the SAME verdict for every type, "
              "so it has no discriminative power here and its agreement rate "
              "is the base rate, not evidence.")

    # step 7: which term explains "into a dominant rotamer is easy"
    print("\n=== step 7: the dominant-rotamer asymmetry")
    asym = {}
    for aa in local:
        src, dst = local[aa]["src"], local[aa]["dst"]
        pop = local[aa]["population"]
        Zt = Z[df.native_aa.to_numpy() == aa]
        rot = df.native_rotamer.to_numpy()[df.native_aa.to_numpy() == aa]
        d = np.array(local[aa]["direction"])
        scale = local[aa]["latent_scale"]
        fwd = LW.alpha_reach(Zt, rot, src, dst, d, scale)
        rev = LW.alpha_reach(Zt, rot, dst, src, -d, scale)
        g = gdf[(gdf.native_aa == aa) & (gdf.margin_gradient_method == "secant")]

        # alpha_reach is |mean_dst - mean_src| / scale, which is INVARIANT
        # under swapping the wells and negating the direction: the reverse
        # reach equals the forward reach as an algebraic identity, not as a
        # finding. So the distance between the wells cannot explain the
        # asymmetry and a ratio of reaches would be a constant 1.00 dressed
        # up as a measurement.
        #
        # What is not symmetric is how wide the destination well is. Landing
        # in a broad well tolerates an imprecise dose; landing in a narrow one
        # does not. The quantity below is the gap measured in units of the
        # DESTINATION well's spread along the direction, which differs between
        # the two directions exactly when the two wells have different spreads.
        sd_src = max(fwd["src_std_along"], 1e-12)
        sd_dst = max(fwd["dst_std_along"], 1e-12)
        gap = abs(fwd["gap_raw"])
        asym[aa] = dict(
            into_dominant=bool(pop.get(dst, 0) > pop.get(src, 0)),
            n_src=pop.get(src, 0), n_dst=pop.get(dst, 0),
            reach_forward=fwd["alpha_reach_half"],
            reach_reverse=rev["alpha_reach_half"],
            reach_ratio=float(rev["alpha_reach_half"]
                              / max(fwd["alpha_reach_half"], 1e-9)),
            reach_is_symmetric_by_construction=True,
            median_gradient=float(g.margin_gradient.median()) if len(g) else np.nan,
            src_spread=float(sd_src), dst_spread=float(sd_dst),
            # the asymmetric quantities
            gap_in_dst_sd=float(gap / sd_dst),     # forward difficulty
            gap_in_src_sd=float(gap / sd_src),     # reverse difficulty
            difficulty_ratio=float(sd_dst / sd_src),
        )
        a_ = asym[aa]
        print(f"  {aa} {src}->{dst}: n_src={a_['n_src']} n_dst={a_['n_dst']}  "
              f"into_dominant={a_['into_dominant']}  "
              f"gap/sd(dst)={a_['gap_in_dst_sd']:.2f} (forward)  "
              f"gap/sd(src)={a_['gap_in_src_sd']:.2f} (reverse)  "
              f"sd(dst)/sd(src)={a_['difficulty_ratio']:.2f}")

    # Does the destination's width track where the population is? That is the
    # claim "into a dominant rotamer is easy" reduced to two numbers per type.
    dom = [v for v in asym.values() if v["into_dominant"]]
    sub = [v for v in asym.values() if not v["into_dominant"]]
    rat = [v["difficulty_ratio"] for v in asym.values()]
    pops = [np.log(max(v["n_dst"], 1) / max(v["n_src"], 1)) for v in asym.values()]
    rho = (float(spearmanr(pops, rat).statistic) if len(rat) > 2 else float("nan"))
    meta["asymmetry_summary"] = dict(
        n_into_dominant=len(dom), n_into_minor=len(sub),
        median_ratio_into_dominant=(float(np.median(
            [v["difficulty_ratio"] for v in dom])) if dom else None),
        median_ratio_into_minor=(float(np.median(
            [v["difficulty_ratio"] for v in sub])) if sub else None),
        spearman_logpopratio_vs_widthratio=rho, n=len(rat))
    print(f"\n  reach is symmetric by construction, so it cannot explain the "
          f"asymmetry; destination width can.")
    print(f"  sd(dst)/sd(src) > 1 means the destination well is the broader "
          f"one, i.e. the easier direction.")
    print(f"  into-dominant transitions: n={len(dom)}, median width ratio "
          f"{np.median([v['difficulty_ratio'] for v in dom]):.2f}"
          if dom else "  into-dominant: none")
    if sub:
        print(f"  into-minor transitions:    n={len(sub)}, median width ratio "
              f"{np.median([v['difficulty_ratio'] for v in sub]):.2f}")
    print(f"  Spearman(log n_dst/n_src, sd_dst/sd_src) = {rho:+.3f} over "
          f"{len(rat)} types")
    meta["asymmetry"] = asym

    # ------------------------------------------------------------- the table
    out_rows = list(grad_rows)
    for aa, v in verdicts.items():
        out_rows.append(dict(
            pdb_id="ALL", chain="ALL", resi=-1, native_aa=aa,
            condition="law_verdict", direction_id=local[aa]["direction_id"],
            frame="canonical", step=0.0, alpha=0.0, seed=a.seed,
            alpha_reach_pred=float(v["alpha_reach"]),
            alpha_break_pred=float(v["alpha_break_pred"]),
            alpha_break_obs=float(obs[aa]["alpha_break_obs"]),
            predicted_steerable=bool(v["predicted_steerable"]),
            observed_steerable=bool(v["observed_steerable"]),
            joint_rate_obs=float(obs[aa]["joint_rate_max"]),
            ref_alpha=a.ref_alpha,
            prediction_recorded_before_measurement=True,
            margin_gradient_method="secant",
        ))
    out = pd.DataFrame(out_rows)
    write_table(out, a.out, cfg)
    Path(a.meta).write_text(json.dumps(meta, indent=1, default=str))
    print(f"\nwrote {a.out}: {len(out)} rows")
    print(f"wrote {a.meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
