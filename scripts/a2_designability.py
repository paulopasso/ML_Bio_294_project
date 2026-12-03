"""Agent 2 — the primary designability column for the benchmark arms.

Primary designability, PROTOCOL-benchmark.md section 5:
    scTM + scRMSD of ESMFold(the model's OWN sequence) vs the generated
    structure, plus mean pLDDT.

Writes one row per protein to results/a2_designability.parquet with
    arm, seed, index, L, scTM, scRMSD, plddt_mean, seconds
plus diagnostics (scTM_indexed, scRMSD_aligned, ptm, confident) and the
validity-gate geometry of the GENERATED structure so an arm that fails V1/V3
cannot have its designability quoted without that being visible.

Agent 2 is the sole executor of ESMFold, one process at a time.

Usage:
    OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 python scripts/a2_designability.py [arm ...]
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.a2_refold import (  # noqa: E402
    acquire_lock, compare, load_model, refold, release_lock, peak_rss_gb,
    PLDDT_CONFIDENT,
)

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "a2_designability.parquet"

# Arm -> {seed: npz key prefix}. Seeds are matched across arms as the protocol
# requires (section 3): arm A seed 1 is compared against arm B seed 1.
#
# NOTE ON NAMING: `highnoise_global_1.0` is the coordinator's earlier
# high-latent-noise exploration from results/correction_samples.npz. It is NOT
# arm B1 ("tuned noise", best noise found by sweep), which Agent 3 owns and
# whose samples land separately. Do not relabel it B1.
#
# BANK PROVENANCE (protocol 9a, commit e6ae738): `correction_samples.npz` is the
# canonical B0 bank. Agent 6 found two B0 banks in circulation -- designability
# was being scored on this one while diversity was scored on a3_samples.npz --
# which would have assembled a Pareto frontier from DIFFERENT proteins. Every
# row carries a `bank` column so that can never silently recur.
CANONICAL_BANK = "results/correction_samples.npz"

ARMS = {
    "B0_default": {
        "source": "results/correction_samples.npz",
        "keys": {0: "baseline", 1: "baseline_s1", 2: "baseline_s2"},
        "note": "shipped settings, local_latents.sc_scale_noise = 0.1",
    },
    "highnoise_global_1.0": {
        "source": "results/correction_samples.npz",
        "keys": {0: "noise_global_1.0", 1: "noise_global_1.0_s1",
                 2: "noise_global_1.0_s2"},
        "note": "global latent noise scale 1.0; NOT arm B1",
    },
}


def decode_seq(aa):
    """Generated aatype -> one-letter sequence.

    `laprot.encoder` documents that residue_type follows OpenFold's
    restype_order, which laprot.constants.AA_INDEX reproduces exactly
    (verified against the vendored openfold). ESMFold's own tokenizer vocab is
    ordered to match restypes_with_x, so the index spaces coincide. Verified
    rather than assumed, below.
    """
    from transformers.models.esm.openfold_utils import residue_constants as rc
    aa = np.asarray(aa).astype(int)
    if aa.min() < 0 or aa.max() > 19:
        raise ValueError(f"aatype out of 0..19: {aa.min()}..{aa.max()}")
    return "".join(rc.restypes[i] for i in aa)


def _verify_alphabet():
    """Fail loudly if the repo's index order ever stops matching OpenFold's."""
    from transformers.models.esm.openfold_utils import residue_constants as rc
    from laprot.constants import AA_INDEX
    three_to_one = {
        "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
        "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
        "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
        "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    }
    inv = {v: k for k, v in AA_INDEX.items()}
    repo = "".join(three_to_one[inv[i]] for i in range(20))
    ref = "".join(rc.restypes)
    if repo != ref:
        raise RuntimeError(f"alphabet mismatch: repo {repo} vs openfold {ref}")
    return repo


def gen_geometry(X, mask=None):
    """Validity-gate geometry of a GENERATED structure (protocol section 6)."""
    ca = X[:, 1, :]
    if mask is not None:
        ca = ca[mask.astype(bool)]
    d = np.linalg.norm(np.diff(ca, axis=0), axis=1)
    rg = float(np.sqrt(((ca - ca.mean(0)) ** 2).sum(1).mean()))
    L = len(ca)
    return {
        "gen_ca_ca_mean": float(d.mean()), "gen_ca_ca_sd": float(d.std()),
        "gen_rg": rg, "gen_rg_norm": rg / L ** 0.38,
        "gen_V1_pass": bool(3.75 <= d.mean() <= 3.85 and d.std() <= 0.10),
        "gen_V3_pass": bool(1.95 <= rg / L ** 0.38 <= 2.45),
    }


def run_arm(arm, spec, rows, out=OUT):
    src = np.load(REPO / spec["source"])
    for seed, key in sorted(spec["keys"].items()):
        X_all = src[f"{key}_X"]
        aa_all = src[f"{key}_aa"]
        n = len(X_all)
        for i in range(n):
            X = np.asarray(X_all[i], dtype=np.float64)
            seq = decode_seq(aa_all[i])
            pred = refold(seq)
            met = compare(pred["ca"], X, pred["seq"], seq)
            row = {
                "arm": arm, "seed": seed, "index": i, "L": len(seq),
                "scTM": met["tm"],
                "scRMSD": met["rmsd_full"],
                "plddt_mean": pred["plddt_mean"],
                "seconds": pred["seconds"],
                # diagnostics
                "scTM_indexed": met["tm_indexed"],
                "scRMSD_aligned": met["rmsd_aligned"],
                "ptm": pred.get("ptm"),
                "confident": bool(pred["plddt_mean"] >= PLDDT_CONFIDENT),
                "src_key": key, "bank": spec["source"],
                **gen_geometry(X),
            }
            rows.append(row)
            shift = (row["scTM"] - row["scTM_indexed"]) if row["scTM_indexed"] is not None else 0.0
            print(f"[a2] {arm} s{seed} #{i} L={row['L']} scTM={row['scTM']:.3f} "
                  f"(idx {row['scTM_indexed']:.3f}, d={shift:+.3f}) "
                  f"scRMSD={row['scRMSD']:.2f} pLDDT={row['plddt_mean']:.1f} "
                  f"{row['seconds']:.1f}s", flush=True)
            pd.DataFrame(rows).to_parquet(out)
    return rows


def run_b4(rows, mpnn_idx=None, out=OUT):
    """Arm B4: ESMFold(MPNN sequence) vs LD1's OWN backbone.

    Paired with B0 by construction -- identical backbones, only the sequence
    differs. Unlike B2 (repacking), this is a real measurement, because MPNN
    changes residue identity and the sequence is ESMFold's only input.
    """
    seqs = pd.read_parquet(REPO / "results" / "a2_mpnn_seqs.parquet")
    if mpnn_idx is not None:
        seqs = seqs[seqs.mpnn_i.isin(mpnn_idx)]
    src = np.load(REPO / "results" / "correction_samples.npz")
    bb_key = {0: "baseline", 1: "baseline_s1", 2: "baseline_s2"}
    print(f"[a2] === B4_mpnn: ProteinMPNN redesign on LD1's own backbones "
          f"({len(seqs)} sequences) ===", flush=True)
    for _, s in seqs.sort_values(["seed", "index", "mpnn_i"]).iterrows():
        X = np.asarray(src[f"{bb_key[int(s['seed'])]}_X"][int(s["index"])],
                       dtype=np.float64)
        pred = refold(s["seq"])
        met = compare(pred["ca"], X, pred["seq"], s["native_seq"])
        row = {
            "arm": "B4_mpnn", "seed": int(s["seed"]), "index": int(s["index"]),
            "L": int(s["L"]), "scTM": met["tm"], "scRMSD": met["rmsd_full"],
            "plddt_mean": pred["plddt_mean"], "seconds": pred["seconds"],
            "scTM_indexed": met["tm_indexed"],
            "scRMSD_aligned": met["rmsd_aligned"], "ptm": pred.get("ptm"),
            "confident": bool(pred["plddt_mean"] >= PLDDT_CONFIDENT),
            "src_key": s["tag"], "mpnn_i": int(s["mpnn_i"]),
            "bank": CANONICAL_BANK,
            "identity_to_ld1": float(s["identity_to_ld1"]),
            **gen_geometry(X),
        }
        rows.append(row)
        print(f"[a2] B4 s{row['seed']} #{row['index']}.{row['mpnn_i']} "
              f"scTM={row['scTM']:.3f} (idx {row['scTM_indexed']:.3f}) "
              f"scRMSD={row['scRMSD']:.2f} pLDDT={row['plddt_mean']:.1f} "
              f"id={row['identity_to_ld1']:.2f} {row['seconds']:.1f}s", flush=True)
        pd.DataFrame(rows).to_parquet(out)
    return rows


def tm_sweep(x, cuts=(0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
    """Threshold sweep, because a single cut is fragile (amendment 5b)."""
    return "  ".join(f">={c}: {(np.asarray(x) >= c).mean():.3f}" for c in cuts)


def boot_ci(x, n=4000, seed=0):
    """Protein-level bootstrap, percentile CI (protocol section 3)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    draws = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(x.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def summarise(df):
    print("\n==== PRIMARY DESIGNABILITY ====")
    print(f"(protein-level bootstrap, 4000 draws; pLDDT confident >= {PLDDT_CONFIDENT})")
    for arm, g in df.groupby("arm", sort=False):
        m, lo, hi = boot_ci(g.scTM)
        rm, rlo, rhi = boot_ci(g.scRMSD)
        pm, plo, phi = boot_ci(g.plddt_mean)
        print(f"\n--- {arm}  n={len(g)} (seeds {sorted(g.seed.unique())}) ---")
        print(f"  scTM        {m:.3f}  95% CI [{lo:.3f}, {hi:.3f}]   "
              f"median {g.scTM.median():.3f}  min {g.scTM.min():.3f}  max {g.scTM.max():.3f}")
        print(f"  scRMSD      {rm:.2f} A  95% CI [{rlo:.2f}, {rhi:.2f}]   "
              f"median {g.scRMSD.median():.2f}")
        print(f"  mean pLDDT  {pm:.1f}  95% CI [{plo:.1f}, {phi:.1f}]")
        print(f"  scTM threshold sweep (report this, not one cut): {tm_sweep(g.scTM)}")
        print(f"  deciles     {np.percentile(g.scTM, [10,20,30,40,50,60,70,80,90]).round(3)}")
        print(f"  confident(pLDDT>={PLDDT_CONFIDENT:.0f}) {(g.confident).mean():.3f}")
        print(f"  V1 pass {g.gen_V1_pass.mean():.3f}  V3 pass {g.gen_V3_pass.mean():.3f}  "
              f"V5 n>=24 {len(g) >= 24}")
        d = (g.scTM - g.scTM_indexed)
        print(f"  register-shift check: scTM - scTM_indexed  mean {d.mean():+.3f} "
              f"max {d.max():+.3f}  (large => TM-align realigned repeats)")
        print(f"  runtime     {g.seconds.mean():.1f} s/protein "
              f"(total {g.seconds.sum() / 60:.1f} min)")
        print(f"  bank        {g.bank.unique().tolist() if 'bank' in g else 'UNRECORDED'}")
        # Continuous distribution, because a mean hides bimodality and this
        # project no longer trusts thresholded proportions.
        srt = np.sort(g.scTM.to_numpy())
        print("  sorted scTM: " + " ".join(f"{v:.3f}" for v in srt))
        hi, lo = (srt >= 0.8).sum(), (srt < 0.5).sum()
        mid = len(srt) - hi - lo
        print(f"  shape: {lo} below 0.5 | {mid} in [0.5,0.8) | {hi} at/above 0.8")
        if len(srt) > 3:
            gaps = np.diff(srt)
            j = int(np.argmax(gaps))
            # A big gap alone does not mean bimodal: the largest gap is usually
            # between the two most extreme values, i.e. inside a thin tail. Only
            # call it bimodal if the gap separates substantial mass on BOTH
            # sides (>=20% each); otherwise it is a tail, and saying "bimodal"
            # would misdescribe the distribution.
            lo_frac = (j + 1) / len(srt)
            both_sides = 0.20 <= lo_frac <= 0.80
            verdict = ("BIMODAL: gap separates two masses" if gaps[j] > 0.15 and both_sides
                       else f"unimodal + tail (gap sits at {lo_frac:.0%} of the mass)")
            print(f"  largest gap {gaps[j]:.3f} between {srt[j]:.3f} and "
                  f"{srt[j + 1]:.3f} -> {verdict}")
        # Robustness of the arm's headline to the alignment choice.
        if "scTM_indexed" in g:
            print(f"  headline robustness: scTM {g.scTM.mean():.4f} vs "
                  f"index-paired {g.scTM_indexed.mean():.4f} "
                  f"(delta {g.scTM.mean() - g.scTM_indexed.mean():+.4f})")
    # by-seed, to expose seed effects
    print("\n--- scTM mean by (arm, seed) ---")
    print(df.pivot_table(index="arm", columns="seed", values="scTM",
                         aggfunc="mean").round(3).to_string())

    # B4 "method as practiced": best of the N MPNN sequences per backbone.
    if "mpnn_i" in df.columns and df.arm.eq("B4_mpnn").any():
        b4 = df[df.arm == "B4_mpnn"]
        n_per = b4.groupby(["seed", "index"]).size()
        best = b4.loc[b4.groupby(["seed", "index"]).scTM.idxmax()]
        m, lo, hi = boot_ci(best.scTM)
        print(f"\n--- B4_mpnn best-of-{int(n_per.max())} per backbone  n={len(best)} ---")
        print(f"  scTM {m:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  median "
              f"{best.scTM.median():.3f}  min {best.scTM.min():.3f}")
        print(f"  sweep: {tm_sweep(best.scTM)}")
        print("  (best-of-N is how redesign methods are normally reported; the "
              "per-sequence rows above are the 1:1 pairing with B0)")

    # Paired comparison against B0 where backbones are shared.
    if {"B0_default", "B4_mpnn"} <= set(df.arm):
        b0 = df[df.arm == "B0_default"].set_index(["seed", "index"]).scTM
        b4 = df[df.arm == "B4_mpnn"]
        b4b = b4.loc[b4.groupby(["seed", "index"]).scTM.idxmax()].set_index(
            ["seed", "index"]).scTM
        common = b0.index.intersection(b4b.index)
        if len(common):
            d = (b4b.loc[common] - b0.loc[common]).to_numpy()
            rng = np.random.default_rng(0)
            draws = rng.choice(d, size=(4000, len(d)), replace=True).mean(axis=1)
            print(f"\n--- PAIRED B4(best) - B0, same {len(common)} backbones ---")
            print(f"  mean delta scTM {d.mean():+.3f}  95% CI "
                  f"[{np.percentile(draws, 2.5):+.3f}, {np.percentile(draws, 97.5):+.3f}]")
            print(f"  B4 better on {(d > 0).mean():.3f} of backbones")
            print("  This pairing is valid because both arms share the SAME "
                  "backbones; only the sequence differs.")


def main(argv):
    which = argv or list(ARMS)
    alphabet = _verify_alphabet()
    print(f"[a2] alphabet verified: {alphabet}", flush=True)
    rows = []
    if OUT.exists():
        prev = pd.read_parquet(OUT)
        rows = prev[~prev.arm.isin(which)].to_dict("records")
        if rows:
            print(f"[a2] keeping {len(rows)} existing rows for other arms", flush=True)
    slot = acquire_lock("a2-designability")
    try:
        t0 = time.time()
        load_model()
        print(f"[a2] model ready in {time.time() - t0:.1f}s", flush=True)
        for arm in which:
            if arm.startswith("B4"):
                idx = None
                if ":" in arm:          # e.g. B4_mpnn:0  -> only first sequence
                    idx = [int(x) for x in arm.split(":", 1)[1].split(",")]
                rows = [r for r in rows if r.get("arm") != "B4_mpnn"] + \
                       [r for r in rows if r.get("arm") == "B4_mpnn"
                        and idx is not None and r.get("mpnn_i") not in idx]
                run_b4(rows, mpnn_idx=idx)
                continue
            if arm not in ARMS:
                print(f"[a2] unknown arm {arm}, skipping", flush=True)
                continue
            print(f"\n[a2] === {arm}: {ARMS[arm]['note']} ===", flush=True)
            run_arm(arm, ARMS[arm], rows)
    finally:
        release_lock(slot)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT)
    print(f"\n[a2] wrote {len(df)} rows -> {OUT}")
    print(f"[a2] peak RSS {peak_rss_gb():.2f} GB")
    summarise(df)





def resummarise():
    """Re-run the summary from the parquet, backfilling bank provenance.

    Used because a long run's own printout is produced by the code it loaded at
    start; this reads the saved rows with the current summariser.
    """
    df = pd.read_parquet(OUT)
    if "bank" not in df.columns:
        df["bank"] = CANONICAL_BANK
    else:
        df["bank"] = df["bank"].fillna(CANONICAL_BANK)
    df.to_parquet(OUT)
    print(f"[a2] {len(df)} rows; bank column backfilled -> {CANONICAL_BANK}")
    summarise(df)
    return df


if __name__ == "__main__":
    if sys.argv[1:2] == ["resummarise"]:
        resummarise()
    else:
        main(sys.argv[1:])
