#!/usr/bin/env python
"""What does frame-entanglement actually COST?

Section 1 establishes that `z` is rotation-entangled: re-encoding a rotated
copy of the same structure moves `z` by 87% of its own magnitude. That is a
mechanism, not yet a price. This script attaches two prices to it, both
measured rather than argued, by round-tripping each structure in many random
global orientations.

1. BITS. The code is a Gaussian channel with a known noise level (the
   posterior scale). Decompose the variance of `z` over the population of
   (residue, orientation) pairs into a between-residue part (content) and a
   within-residue part (pose), then read off how many of the code's bits
   identify the residue's content versus how many identify the arbitrary
   orientation the structure happened to be deposited in. Pose bits are
   nuisance: the flow model that generates `z` must learn them anyway.

2. DEGREES. Every quantity reported by `roundtrip` is rotation-invariant
   (dihedrals, within-residue RMSD, identity), so the decoded chi1 of a given
   residue should not depend on the orientation it was encoded in. Any spread
   across orientations is reconstruction error caused purely by pose -- the
   same residue, the same information, a different answer. That is directly
   comparable to the 2.15 deg headline in section 2.

    python scripts/pose_cost.py --n 20 --reps 16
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
from laprot.constants import ROTAMER_RESIDUES
from laprot.encoder import LATENT_DIM, Autoencoder
from laprot.features import rotamer_state
from laprot.recon import roundtrip

ZCOLS = [f"z{k}" for k in range(LATENT_DIM)]


def circular_sd(deg: np.ndarray) -> float:
    """Circular SD in degrees of a set of angles (Mardia), NaN-safe."""
    a = np.radians(np.asarray(deg, dtype=float))
    a = a[~np.isnan(a)]
    if a.size < 2:
        return np.nan
    rbar = np.abs(np.exp(1j * a).mean())
    rbar = min(max(rbar, 1e-12), 1.0)
    return float(np.degrees(np.sqrt(-2.0 * np.log(rbar))))


def logdet(M: np.ndarray) -> float:
    sign, ld = np.linalg.slogdet(M)
    if sign <= 0:
        raise ValueError("non-positive-definite covariance")
    return float(ld)


def n_distinct_bins(chi1: np.ndarray) -> int:
    """How many distinct Dunbrack bins this residue's decoded chi1 visits.

    `rotamer_state` returns "" for an undefined angle, which is not a bin: if
    one orientation failed to produce the atoms, counting "" alongside "m"
    would report a bin FLIP where there was only a missing measurement.
    """
    bins = set(rotamer_state(np.asarray(chi1, dtype=float))) - {""}
    return len(bins)


def bits_decomposition(df: pd.DataFrame, sigma: np.ndarray) -> dict:
    """Split the code's Gaussian-channel bits into content bits and pose bits.

    Treating pose as channel noise:
        total        = 0.5 log2 det(Sb + Sw + Sp) / det(Sp)
        pose alone   = 0.5 log2 det(     Sw + Sp) / det(Sp)
        content alone= 0.5 log2 det(Sb      + Sp) / det(Sp)
        content      = total - pose alone

    The two "alone" terms SUM TO MORE THAN THE TOTAL, and the excess is the
    overlap: bits that either factor explains equally well. Section 1b reports
    all three ways of assigning it -- all to pose, all to content, and evenly
    (the Shapley value, which for two players is just half each) -- because
    they answer different questions and the choice is not forced by the data.
    The quantity the report leans on is `bits_content`, the pose-blind budget,
    since it is one of the two directly measured terms.
    where Sb is the between-residue covariance of the orientation-averaged
    latent, Sw the mean within-residue covariance across orientations, and Sp
    the posterior (encoder) noise covariance.

    Sp IS diag(E[sigma^2]), NOT diag((E sigma)^2). An earlier version of this
    function squared the mean posterior scale, which by Jensen understates the
    noise power -- by up to 3.3x in some dimensions here -- and therefore
    inflates every bit figure. Corrected, the total falls from 15.27 to 12.41
    bits and the pose share from 63.7% to 58.7%; the conclusion (pose takes
    the larger share of the code) is unchanged, but the numbers were wrong.

    Sb has a known upward bias: each residue's "content" is estimated from a
    finite number of orientations, so the orientation mean carries its own
    sampling noise of about Sw/reps, and that noise lands in Sb as if it were
    content. The corrected split is reported alongside; it moves the pose share
    from 58.8% to 59.1% on our sample, so the headline number is the
    conservative one and the bias does not change any conclusion.
    """
    g = df.groupby(["pid", "resi"], sort=False)[ZCOLS]
    per_res_mean = g.mean().to_numpy()

    Sb = np.cov(per_res_mean, rowvar=False, ddof=1)
    Sw = np.zeros((LATENT_DIM, LATENT_DIM))
    n = 0
    for _, blk in g:
        a = blk.to_numpy()
        if len(a) > LATENT_DIM:          # need a full-rank within-residue cov
            Sw += np.cov(a, rowvar=False, ddof=1)
            n += 1
    Sw /= max(n, 1)
    Sp = np.diag(sigma ** 2)

    def split(Sb_):
        tot = 0.5 * (logdet(Sb_ + Sw + Sp) - logdet(Sp)) / np.log(2)
        ps = 0.5 * (logdet(Sw + Sp) - logdet(Sp)) / np.log(2)
        return tot, ps

    total, pose = split(Sb)
    content_alone = 0.5 * (logdet(Sb + Sp) - logdet(Sp)) / np.log(2)
    overlap = pose + content_alone - total
    # de-bias Sb by the orientation mean's own sampling covariance
    reps = int(df.groupby(["pid", "resi"], sort=False).size().median())
    Sb_c = Sb - Sw / max(reps, 1)
    corrected = split(Sb_c) if np.linalg.eigvalsh(Sb_c).min() > 0 else (np.nan, np.nan)
    return dict(
        n_residues=len(per_res_mean), n_res_for_Sw=n,
        bits_total=total, bits_pose=pose, bits_content=total - pose,
        bits_content_alone=content_alone, bits_overlap=overlap,
        overlap_frac=overlap / total,
        pose_bit_frac=pose / total,
        content_first_pose=total - content_alone,
        content_first_pose_frac=(total - content_alone) / total,
        shapley_pose=pose - overlap / 2,
        shapley_pose_frac=(pose - overlap / 2) / total,
        bits_total_debiased=corrected[0],
        pose_bit_frac_debiased=corrected[1] / corrected[0],
        pose_trace_frac=float(np.trace(Sw) / np.trace(Sb + Sw)),
        Sb=Sb, Sw=Sw,
    )


def convergence(df: pd.DataFrame, sigma: np.ndarray, reps: int) -> pd.DataFrame:
    """Is the pose/content split converged, or an artefact of sample size?

    Two ways it could be fake. Too few proteins under-samples the CONTENT
    covariance, which inflates the pose share. Too few orientations makes the
    within-residue covariance noisy, and a noisy covariance has a
    downward-biased determinant, which deflates it. Both are checked by
    recomputing the split on nested subsets; a converged number is flat in the
    last few rows of each table.
    """
    pids = list(dict.fromkeys(df.pid))
    rows = []
    for k in [2, 4, 8, 16, len(pids)]:
        if k > len(pids):
            continue
        sub = df[df.pid.isin(pids[:k])]
        b = bits_decomposition(sub, sigma)
        rows.append(dict(axis="proteins", level=k, n_residues=b["n_residues"],
                         bits_total=b["bits_total"], bits_pose=b["bits_pose"],
                         bits_content=b["bits_content"],
                         pose_bit_frac=b["pose_bit_frac"],
                         pose_trace_frac=b["pose_trace_frac"]))
    for m in sorted({10, 12, 16, 20, reps}):
        if m > reps:
            continue
        sub = df[df.orient < m]
        b = bits_decomposition(sub, sigma)
        rows.append(dict(axis="orientations", level=m, n_residues=b["n_residues"],
                         bits_total=b["bits_total"], bits_pose=b["bits_pose"],
                         bits_content=b["bits_content"],
                         pose_bit_frac=b["pose_bit_frac"],
                         pose_trace_frac=b["pose_trace_frac"]))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures", type=Path, default=Path("data/structures"))
    ap.add_argument("--ckpt", type=Path, default=Path("checkpoints/AE1_ucond_512.ckpt"))
    ap.add_argument("--n", type=int, default=20, help="proteins")
    ap.add_argument("--reps", type=int, default=16, help="random orientations each")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--capacity", type=Path,
                    default=Path("results/channel_capacity.csv"),
                    help="source of the per-dimension posterior noise power "
                         "(rms_sigma = sqrt(E[sigma^2]); written by audit.py)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reuse", action="store_true",
                    help="load pose_cost.parquet instead of re-encoding every "
                         "structure in every orientation; the rotations are "
                         "seeded, so this reproduces the same table")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cap = pd.read_csv(args.capacity).sort_values("dim")
    if "rms_sigma" not in cap.columns:
        sys.exit(f"{args.capacity} has no rms_sigma column; run "
                 "scripts/audit.py first (Sp needs E[sigma^2], not (E sigma)^2)")
    sigma = cap.rms_sigma.to_numpy()
    print(f"posterior noise sqrt(E[sigma^2]) from {args.capacity.name}: "
          f"{np.round(sigma, 3)}")
    print(f"  (E[sigma] would be {np.round(cap.mean_sigma.to_numpy(), 3)} -- "
          "the wrong quantity, see bits_decomposition)")

    if args.reuse:
        df = pd.read_parquet(args.out / "pose_cost.parquet")
        args.reps = int(df.orient.max()) + 1
        print(f"reusing {args.out / 'pose_cost.parquet'}")
    else:
        ae = Autoencoder(str(args.ckpt))
        rng = np.random.default_rng(args.seed)
        paths = sorted(args.structures.glob("*.pdb"))[: args.n]

        frames = []
        for i, p in enumerate(paths, 1):
            for m in range(args.reps):
                # orientation 0 is the deposited frame, reproducing section 2
                R = None if m == 0 else random_rotation(rng)
                try:
                    d = roundtrip(ae, p, p.stem, R=R, with_z=True)
                except Exception as e:
                    print(f"  skip {p.stem}/{m}: {type(e).__name__}")
                    continue
                d["orient"] = m
                frames.append(d)
            print(f"  {i}/{len(paths)} {p.stem}")
        df = pd.concat(frames, ignore_index=True)
        df.to_parquet(args.out / "pose_cost.parquet", index=False)

    print(f"\n{df.pid.nunique()} proteins x {args.reps} orientations, "
          f"{len(df):,} residue-orientation pairs")

    # ---- 1. bits -------------------------------------------------------
    bd = bits_decomposition(df, sigma)
    print("\n== 1. where do the code's bits go? ==")
    print(f"residues {bd['n_residues']:,} (Sw from {bd['n_res_for_Sw']:,})")
    print(f"total bits/residue   : {bd['bits_total']:.2f}")
    print(f"  content            : {bd['bits_content']:.2f}")
    print(f"  POSE (nuisance)    : {bd['bits_pose']:.2f}  "
          f"({bd['pose_bit_frac']:.1%} of the code)")
    print("\nthe overlap, and the three ways to assign it:")
    print(f"  pose alone    {bd['bits_pose']:6.2f} | content alone "
          f"{bd['bits_content_alone']:6.2f} | total {bd['bits_total']:6.2f}"
          f"  => overlap {bd['bits_overlap']:5.2f} bits "
          f"({bd['overlap_frac']:.1%} of the channel)")
    print(f"  all to pose    : pose {bd['bits_pose']:6.2f}  content "
          f"{bd['bits_content']:6.2f}  pose share {bd['pose_bit_frac']:.1%}")
    print(f"  all to content : pose {bd['content_first_pose']:6.2f}  content "
          f"{bd['bits_content_alone']:6.2f}  pose share "
          f"{bd['content_first_pose_frac']:.1%}")
    print(f"  split evenly   : pose {bd['shapley_pose']:6.2f}  content "
          f"{bd['bits_total'] - bd['shapley_pose']:6.2f}  pose share "
          f"{bd['shapley_pose_frac']:.1%}")
    print(f"pose share of variance (trace): {bd['pose_trace_frac']:.1%}")
    print(f"pose share with Sb de-biased  : {bd['pose_bit_frac_debiased']:.1%}"
          "  (the orientation mean's own sampling noise sits in Sb as content,"
          "\n                                 so the headline figure is the"
          " conservative one)")
    conv = convergence(df, sigma, args.reps)
    conv.to_csv(args.out / "pose_convergence.csv", index=False)
    print("\nconvergence (flat in the last rows of each block = converged):")
    print(conv.round(3).to_string(index=False))

    print("\nper-dimension pose share of variance:")
    pose_dim = np.diag(bd["Sw"]) / (np.diag(bd["Sb"]) + np.diag(bd["Sw"]))
    for k in range(LATENT_DIM):
        print(f"  z{k}: {pose_dim[k]:6.1%}")

    # ---- 2. degrees ----------------------------------------------------
    print("\n== 2. does the answer depend on the orientation? ==")
    per_or = df.groupby("orient").agg(
        chi1_mae=("chi1_err", "mean"), seq=("seq_ok", "mean"),
        rmsd=("res_rmsd", "mean"), psi_mae=("psi_err", "mean"))
    dep = per_or.loc[0]
    rot = per_or.drop(index=0)
    print(f"deposited frame   : chi1 {dep.chi1_mae:.2f} deg | seq {dep.seq:.4f} "
          f"| rmsd {dep.rmsd:.3f} A")
    print(f"random orientations: chi1 {rot.chi1_mae.mean():.2f} deg "
          f"(sd across orientations {rot.chi1_mae.std():.3f}) "
          f"| seq {rot.seq.mean():.4f}")

    has = df[df.chi1_true.notna()].copy()
    jit = has.groupby(["pid", "resi"]).agg(
        n=("chi1_dec", "size"),
        chi1_true=("chi1_true", "first"),
        aa3=("aa3", "first"),
        pose_sd=("chi1_dec", lambda s: circular_sd(s.to_numpy())),
        err_mean=("chi1_err", "mean"),
        err_max=("chi1_err", "max"),
        n_bins=("chi1_dec", lambda s: n_distinct_bins(s.to_numpy())),
        seq_all=("seq_ok", "all"),
    ).reset_index()
    jit.to_csv(args.out / "pose_jitter.csv", index=False)

    print(f"\nper-residue chi1 spread caused by pose alone, {len(jit):,} residues:")
    print(f"  median circular SD : {jit.pose_sd.median():.2f} deg")
    print(f"  mean circular SD   : {jit.pose_sd.mean():.2f} deg")
    print(f"  90th pct           : {jit.pose_sd.quantile(0.90):.2f} deg")
    print(f"  residues whose worst-case chi1 error exceeds 20 deg : "
          f"{(jit.err_max > 20).mean():.2%}")
    # PRO's chi1 is pinned near +/-30 deg by its ring, i.e. right on the p/m
    # boundary at 0, so it flips bins for free; both populations are reported.
    free = jit[jit.aa3.isin(ROTAMER_RESIDUES)]
    print(f"  residues that change ROTAMER BIN with orientation   : "
          f"{(jit.n_bins > 1).mean():.2%} over all types, "
          f"{(free.n_bins > 1).mean():.2%} over the 17 free-chi1 types")
    print(f"  residues whose identity is stable in all {args.reps} orientations: "
          f"{jit.seq_all.mean():.4f}")

    pd.DataFrame([{k: v for k, v in bd.items() if not isinstance(v, np.ndarray)}
                  | dict(chi1_mae_deposited=float(dep.chi1_mae),
                         chi1_mae_rotated=float(rot.chi1_mae.mean()),
                         chi1_pose_sd_median=float(jit.pose_sd.median()),
                         frac_rotamer_bin_unstable=float((jit.n_bins > 1).mean()),
                         frac_bin_unstable_free_chi1=float((free.n_bins > 1).mean()),
                         frac_identity_stable=float(jit.seq_all.mean()))
                  ]).to_csv(args.out / "pose_cost.csv", index=False)
    print(f"\nwrote {args.out/'pose_cost.csv'}, {args.out/'pose_jitter.csv'}")


if __name__ == "__main__":
    main()
