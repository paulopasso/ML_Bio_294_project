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
    ESMFOLD_SLOTS, acquire_lock, allatom_rmsd, compare, load_model,
    ref_atom37_mask, refold, release_lock, peak_rss_gb, PLDDT_CONFIDENT,
)

# Persist predicted coordinates so an all-atom question never again requires
# re-folding. Earlier runs stored only scalars, which is why La-Proteina's
# co-designability definition (all-atom RMSD < 2 A) cannot be retrofitted to
# them for free.
SAVE_PRED = True

# A2_FORCE=1 disables the resume skip, to RE-fold proteins already scored. The
# only legitimate use is recovering predicted coordinates that an earlier run
# discarded: ESMFold is deterministic, so the scalars must come back identical,
# which doubles as a reproducibility check. Never set it to "redo" an arm.
FORCE = os.environ.get("A2_FORCE") == "1"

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

# OVERNIGHT PROTOCOL section 1, frozen 00:15 PST, LABELLING RULE (non-negotiable):
# after any sequence redesign, scTM measures fixed-backbone designability of a
# NEW sequence on LD1's backbone -- NOT La-Proteina's all-atom co-designability.
# These are different quantities and must never share a column heading. Every
# row therefore carries `metric_kind`, and consumers must group by it before
# comparing. B0/B1/eta_z arms refold the model's OWN sequence (co-designability);
# every MPNN arm refolds a replacement sequence (fixed-backbone designability).
KIND_CODESIGN = "all_atom_codesignability"       # model's own sequence
KIND_FIXEDBB = "fixed_backbone_designability"    # redesigned sequence

# openfold restype order, for mapping a redesigned one-letter sequence back to
# atom37 masks. Matches rc.restypes (verified in a2_codesignable._verify_alphabet).
AA1 = "ARNDCQEGHILKMFPSTWYV"

# Frozen usable-design thresholds (U1, U2). U1 is deliberately on the
# RESIDUE-INDEXED alignment, not raw TM-align, per amendment 16/19: TM-align may
# realign repeats and return a high but residue-wrong score.
U1_SCTM_INDEXED = 0.8
U2_PLDDT = 70.0

ARMS = {
    # The small retrained pipeline (AE2 + its flow model), written by
    # scripts/ae2_sample.py. Refolds the model's OWN sequence, so this is
    # all-atom CO-designability, directly comparable to the B0/B1/eta_z arms
    # and not to the MPNN arms. The default fmt "{key}_{field}" already
    # matches the keys that script writes.
    # CONTROL, and possibly the most important arm in the file: REAL 128-residue
    # val crops scored with their OWN real sequences, through the identical
    # pipeline. 92.5% of training residues come from proteins longer than 128,
    # so nearly every crop is a FRAGMENT of a larger protein with its core cut
    # through. If real crops do not score well here, the generator's target is
    # itself largely non-designable and no amount of capacity fixes it - the
    # evaluation would be mis-specified rather than the model being bad.
    "big34_50k": {
        "source": "results/ae2_samples_big34_50k.npz",
        "keys": {0: "big34_50k"},
        "note": "23.8M AE + 34.0M flow (16L/512/128), MID-TRAINING checkpoint at "
                "50k of 250k steps, best val 1.5147. Sampled 200 Euler steps, "
                "no bond projection. Read against ae2_small_200k (16.904 A, the "
                "FINISHED 14.4M model) and real_crops (3.450 A, the real bar).",
    },
    "big34_50k_fixed": {
        "source": "results/ae2_samples_big34_50k_fixed.npz",
        "keys": {0: "big34_50k_fixed"},
        "note": "IDENTICAL chains to big34_50k (same ckpt, same seed), plus 20 "
                "passes of Ca-Ca bond projection onto 3.8413 A. The ONLY "
                "difference is bond length, so this is the paired test that was "
                "never actually run: ae2_small_refined (80k, refined) was only "
                "ever compared against ae2_small_200k (200k, raw) - different "
                "checkpoints, so it never isolated the bond term at all.",
    },
    "real_crops": {
        "source": "results/real_crops_30.npz",
        "keys": {0: "real_crop"},
        "note": "REAL val crops, real sequences - upper bound / target sanity check",
    },
    "ae2_small": {
        "source": "results/ae2_samples.npz",
        "keys": {0: "ae2_flow", 1: "ae2_flow_s1", 2: "ae2_flow_s2"},
        "note": "23.8M AE + 14.4M flow, canonicalised, trained on 9.93M residues",
    },
    # The same pipeline with the Ca-Ca bond projection applied before decoding
    # (ae2_sample.py --refine 20). A SEPARATE arm on purpose: rows key on
    # (arm, seed, index), so scoring the refined samples under "ae2_small"
    # would be skipped as already-done and silently report the raw numbers.
    # The flow's objective has no bond term, so raw samples carry a 0.614 A
    # spacing spread against a real 0.0433; this arm measures what the fix buys
    # and must always be quoted as post-processed, never as the model's own.
    "ae2_small_refined": {
        "source": "results/ae2_samples_refined.npz",
        "keys": {0: "ae2_flow", 1: "ae2_flow_s1", 2: "ae2_flow_s2"},
        "note": "as ae2_small, plus 20 passes of Ca-Ca bond projection "
                "(post-processing, not a model change)",
    },
    # The finished 200k flow run (best checkpoint 190k), raw samples, no
    # post-processing. A SEPARATE arm from ae2_small on purpose: rows key on
    # (arm, seed, index), so reusing an arm name silently skips the new samples
    # and reports the old 80k numbers. Local geometry measured much closer to
    # real than at 80k - Ca(i)->Ca(i+3) helix band 36.1% against a real 48.0%,
    # up from 16.4% - which is why this is worth ESMFold time at all.
    "ae2_small_200k": {
        "source": "results/ae2_samples_200k.npz",
        "keys": {0: "ae2_flow"},
        "note": "23.8M AE + 14.4M flow, canonicalised, 200k flow steps "
                "(best val at 190k), raw samples, no bond projection",
    },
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
    # Agent 3's final tuned-noise arm. This is the baseline the protocol says a
    # novelty claim must beat ("Any claim of novelty must beat a *tuned* noise
    # baseline, not the default"), so B1-vs-B4 is the decisive contrast.
    # Different bank from B0 -- recorded in the `bank` column, which is why that
    # column exists.
    "B1_tuned_noise": {
        "source": "results/a3_samples.npz",
        "keys": {0: "bb0.1_lat1.5_FINAL|L128|s0",
                 1: "bb0.1_lat1.5_FINAL|L128|s1",
                 2: "bb0.1_lat1.5_FINAL|L128|s2"},
        "fmt": "{key}|{field}",
        "note": "Agent 3 tuned noise bb=0.1 lat=1.5 (agent-3 bank)",
    },
}
# NOTE on coordinates: use the `X` field (atom37, ANGSTROM). The sibling `ca`
# field in a3_samples.npz is in NANOMETRES -- verified, the ratio is exactly
# 10.0 -- which is the protocol's documented ca_nm/coords_ang trap. Reading
# `ca` would silently scale every structure by 10x and destroy every scTM.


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


def _save_preds(arm, store, quiet=False):
    """Persist predicted atom37 coords + masks so all-atom questions are free.

    Called periodically DURING an arm as well as at its end. Holding the store
    in memory until the arm completes meant a crash discarded every predicted
    structure -- the failure that cost ~60 refolds to recover for Agent 5.
    """
    if not SAVE_PRED or not store:
        return
    path = REPO / "results" / f"a2_pred_{arm.replace('.', '_')}.npz"
    # MERGE, never overwrite. Each run holds only its own proteins in `store`,
    # so a plain savez silently deleted every protein folded by an earlier run:
    # the recovery's 30 canonical B0 predictions were destroyed by a later
    # scale-up write, and the scale-up's s3 predictions by the recovery. These
    # files are now load-bearing for Agent 4's recomputation on folded
    # structures, so losing them costs refolds nobody has budget for.
    merged = {}
    if path.exists():
        with np.load(path) as old:
            merged = {k: old[k] for k in old.files}
        n_before = len(merged) // 3
        merged.update(store)
        if not quiet:
            print(f"[a2] merging {len(store) // 3} new into {n_before} existing "
                  f"predicted structures in {path.name}", flush=True)
    else:
        merged = dict(store)
    np.savez_compressed(path, **merged)
    store = merged
    if not quiet:
        print(f"[a2] saved {len(store) // 3} predicted structures -> {path.name}",
              flush=True)


def run_arm(arm, spec, rows, out=OUT):
    store = {}
    src = np.load(REPO / spec["source"])
    fmt = spec.get("fmt", "{key}_{field}")
    for seed, key in sorted(spec["keys"].items()):
        X_all = src[fmt.format(key=key, field="X")]
        aa_all = src[fmt.format(key=key, field="aa")]
        n = len(X_all)
        for i in range(n):
            if not FORCE and (seed, i) in {
                    (r["seed"], r["index"]) for r in rows
                    if r.get("arm") == arm}:
                continue
            X = np.asarray(X_all[i], dtype=np.float64)
            seq = decode_seq(aa_all[i])
            pred = refold(seq)
            met = compare(pred["ca"], X, pred["seq"], seq)
            # Same residue identities on both sides (the model's OWN sequence),
            # so La-Proteina's all-atom co-designability is well defined here.
            aa_r, aa_n = allatom_rmsd(pred["atom_coords"], pred["atom_mask"],
                                      X, ref_atom37_mask(aa_all[i]))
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
                "metric_kind": KIND_CODESIGN,
                "scRMSD_allatom_codesign": aa_r,
                "allatom_n": aa_n,
                "codesign_laproteina": (aa_r is not None and aa_r < 2.0),
                "U1": bool(met["tm_indexed"] is not None
                           and met["tm_indexed"] >= U1_SCTM_INDEXED),
                "U2": bool(pred["plddt_mean"] >= U2_PLDDT),
                **gen_geometry(X),
            }
            if FORCE:
                # FORCE previously only skipped the resume check, so a re-fold
                # APPENDED a second row for the same protein instead of
                # replacing it. Values are identical (ESMFold is deterministic),
                # so means were unaffected -- but n was inflated, which would
                # have silently narrowed every confidence interval.
                rows[:] = [r for r in rows
                           if not (r.get("arm") == arm
                                   and r.get("seed") == row["seed"]
                                   and r.get("index") == row["index"])]
            rows.append(row)
            tag = f"s{seed}_{i:02d}"
            store[f"{tag}|atom37"] = pred["atom_coords"].astype(np.float32)
            store[f"{tag}|mask"] = pred["atom_mask"]
            store[f"{tag}|plddt"] = pred["plddt"].astype(np.float32)
            shift = (row["scTM"] - row["scTM_indexed"]) if row["scTM_indexed"] is not None else 0.0
            print(f"[a2] {arm} s{seed} #{i} L={row['L']} scTM={row['scTM']:.3f} "
                  f"(idx {row['scTM_indexed']:.3f}, d={shift:+.3f}) "
                  f"scRMSD={row['scRMSD']:.2f} pLDDT={row['plddt_mean']:.1f} "
                  f"{row['seconds']:.1f}s", flush=True)
            pd.DataFrame(rows).to_parquet(out)
            if len(store) % 30 == 0:          # every 10 proteins (3 keys each)
                _save_preds(arm, store, quiet=True)
    _save_preds(arm, store)
    return rows


# Which backbone set each MPNN arm was designed on, and what it pairs with.
MPNN_ARMS = {
    "B4_mpnn": {"keys": {0: "baseline", 1: "baseline_s1", 2: "baseline_s2"},
                "pairs_with": "B0_default"},
    # Decisive separation of backbone quality from sequence quality: MPNN
    # sequences on OUR 200k backbones, scored against those same backbones.
    "mpnn_ae2_200k": {"source": "results/ae2_samples_200k.npz",
                      "keys": {0: "ae2_flow"},
                      "pairs_with": "ae2_small_200k"},
    "mpnn_highnoise": {"keys": {0: "noise_global_1.0",
                                1: "noise_global_1.0_s1",
                                2: "noise_global_1.0_s2"},
                       "pairs_with": "highnoise_global_1.0"},
    # --- Agent 4 selective repair (results/a4_seqs.parquet) ---
    # rep_hyd6 protects the 15 exposed HYD6 positions and redesigns the rest.
    # Pre-registered by Agent 4 BEFORE this refold: scTM 0.90-0.95, below
    # rep_full's ~0.965; above 0.95 clears the method in full.
    "rep_hyd6": {"keys": {0: "noise_global_1.0", 1: "noise_global_1.0_s1",
                          2: "noise_global_1.0_s2"},
                 "seq_file": "a4_seqs.parquet",
                 "pairs_with": "highnoise_global_1.0"},
    # rep_full is full redesign at T=0.1 with zero alanine bias -- the SAME
    # condition as mpnn_highnoise, a fresh MPNN draw (69.7% identity to mine).
    # mpnn_highnoise already covers it at n=30 with up to 4 draws per backbone,
    # so it is held pending the coordinator rather than run by default.
    "rep_full": {"keys": {0: "noise_global_1.0"},
                 "seq_file": "a4_seqs.parquet",
                 "pairs_with": "highnoise_global_1.0"},
    # --- arms authorised overnight; sequences supplied by Agent 4 ---
    # Same high-noise backbones as mpnn_highnoise, MPNN run with a NEGATIVE
    # alanine bias. Tests whether the retracted patch gain was alanine padding.
    # Pre-registered prediction (recorded before the refolds): pLDDT falls
    # slightly, scTM barely moves. If scTM collapses the bias is damaging
    # foldability rather than removing padding, and the arm is not a clean test.
    "mpnn_highnoise_abias": {
        "keys": {0: "noise_global_1.0", 1: "noise_global_1.0_s1",
                 2: "noise_global_1.0_s2"},
        "pairs_with": "highnoise_global_1.0"},
    # MPNN sampling-temperature sweep on B0 DEFAULT backbones. Asks whether
    # MPNN's own temperature -- the other temperature-like knob -- reproduces
    # the surface-chemistry gain we attributed entirely to latent noise.
    # Pilot: n=10, seed 0 only.
    "b4_mpnnT0.2": {"keys": {0: "baseline"}, "pairs_with": "B0_default"},
    "b4_mpnnT0.3": {"keys": {0: "baseline"}, "pairs_with": "B0_default"},
    "b4_mpnnT0.5": {"keys": {0: "baseline"}, "pairs_with": "B0_default"},
    # Selective repair: protects the exposed HYD6 set on high-noise parents.
    # Must reach B1's chemistry (+1.633 HYD6) AND B4's yield (96.7%).
    "mpnn_highnoise_selrep": {
        "keys": {0: "noise_global_1.0"},
        "pairs_with": "highnoise_global_1.0"},
    "mpnn_etaz1.5": {"keys": {0: "bb0.1_lat1.5_FINAL|L128|s0",
                              1: "bb0.1_lat1.5_FINAL|L128|s1",
                              2: "bb0.1_lat1.5_FINAL|L128|s2"},
                     "source": "results/a3_samples.npz",
                     "fmt": "{key}|{field}",
                     "pairs_with": "etaz1.5_a3bank"},
}


def run_b4(rows, mpnn_idx=None, out=OUT, arm="B4_mpnn"):
    """Arm B4: ESMFold(MPNN sequence) vs LD1's OWN backbone.

    Paired with B0 by construction -- identical backbones, only the sequence
    differs. Unlike B2 (repacking), this is a real measurement, because MPNN
    changes residue identity and the sequence is ESMFold's only input.
    """
    # Sequence source is per-arm: arms generated by Agent 4 live in their own
    # parquet. Schema must match a2_mpnn_seqs.parquet.
    seq_file = (MPNN_ARMS.get(arm, {}) or {}).get("seq_file", "a2_mpnn_seqs.parquet")
    seqs = pd.read_parquet(REPO / "results" / seq_file)
    seqs = seqs[seqs.arm == arm]
    if "identity_to_ld1" not in seqs.columns:
        raise RuntimeError(f"{seq_file} lacks identity_to_ld1 for arm {arm}")
    if mpnn_idx is not None:
        seqs = seqs[seqs.mpnn_i.isin(mpnn_idx)]
    # Arms whose spec covers fewer seeds than the sequence file (e.g. rep_hyd6,
    # seed 0 only) previously crashed with KeyError on the first unseen seed,
    # AFTER doing the refolds. Filter to seeds that actually have a backbone key.
    bb_keys = set((MPNN_ARMS.get(arm, {}) or {}).get("keys", {}))
    if bb_keys:
        drop = sorted(set(seqs.seed.unique()) - bb_keys)
        if drop:
            print(f"[a2] {arm}: no backbone key for seed(s) {drop}; "
                  f"restricting to seeds {sorted(bb_keys)}", flush=True)
            seqs = seqs[seqs.seed.isin(bb_keys)]
    if seqs.empty:
        raise SystemExit(f"no MPNN sequences for arm {arm}; run a2_mpnn_b4.py "
                         f"with A2_MPNN_ARM={arm} first")
    meta = MPNN_ARMS[arm]
    bank = meta.get("source", CANONICAL_BANK)
    src = np.load(REPO / bank)
    bb_fmt = meta.get("fmt", "{key}_{field}")
    bb_key = meta["keys"]
    store = {}
    done = set() if FORCE else {(r["seed"], r["index"], r.get("mpnn_i"))
                                for r in rows if r.get("arm") == arm}
    print(f"[a2] === {arm}: ProteinMPNN redesign on "
          f"{MPNN_ARMS[arm]['pairs_with']} backbones "
          f"({len(seqs)} sequences; {len(done)} already scored, skipping) ===",
          flush=True)
    for _, s in seqs.sort_values(["seed", "index", "mpnn_i"]).iterrows():
        if (int(s["seed"]), int(s["index"]), int(s["mpnn_i"])) in done:
            continue
        X = np.asarray(
            src[bb_fmt.format(key=bb_key[int(s["seed"])], field="X")][
                int(s["index"])], dtype=np.float64)
        pred = refold(s["seq"])
        met = compare(pred["ca"], X, pred["seq"], s["native_seq"])
        # The sequence was REPLACED, so this is design-backbone vs refold of a
        # replacement sequence -- NOT La-Proteina co-designability. Different
        # column name on purpose; do not pool with scRMSD_allatom_codesign.
        aa_r, aa_n = allatom_rmsd(
            pred["atom_coords"], pred["atom_mask"], X,
            ref_atom37_mask([AA1.index(c) if c in AA1 else 20
                             for c in s["seq"]]))
        row = {
            "arm": arm, "seed": int(s["seed"]), "index": int(s["index"]),
            "L": int(s["L"]), "scTM": met["tm"], "scRMSD": met["rmsd_full"],
            "plddt_mean": pred["plddt_mean"], "seconds": pred["seconds"],
            "scTM_indexed": met["tm_indexed"],
            "scRMSD_aligned": met["rmsd_aligned"], "ptm": pred.get("ptm"),
            "confident": bool(pred["plddt_mean"] >= PLDDT_CONFIDENT),
            "src_key": s["tag"], "mpnn_i": int(s["mpnn_i"]),
            "bank": bank,
            "metric_kind": KIND_FIXEDBB,
            "scRMSD_allatom_fixedbb": aa_r,
            "allatom_n": aa_n,
            "U1": bool(met["tm_indexed"] is not None
                       and met["tm_indexed"] >= U1_SCTM_INDEXED),
            "U2": bool(pred["plddt_mean"] >= U2_PLDDT),
            "identity_to_ld1": float(s["identity_to_ld1"]),
            **gen_geometry(X),
        }
        if FORCE:
            rows[:] = [r for r in rows
                       if not (r.get("arm") == arm
                               and r.get("seed") == row["seed"]
                               and r.get("index") == row["index"]
                               and r.get("mpnn_i") == row["mpnn_i"])]
        rows.append(row)
        tag = f"s{row['seed']}_{row['index']:02d}_m{row['mpnn_i']}"
        store[f"{tag}|atom37"] = pred["atom_coords"].astype(np.float32)
        store[f"{tag}|mask"] = pred["atom_mask"]
        store[f"{tag}|plddt"] = pred["plddt"].astype(np.float32)
        print(f"[a2] {arm} s{row['seed']} #{row['index']}.{row['mpnn_i']} "
              f"scTM={row['scTM']:.3f} (idx {row['scTM_indexed']:.3f}) "
              f"scRMSD={row['scRMSD']:.2f} pLDDT={row['plddt_mean']:.1f} "
              f"id={row['identity_to_ld1']:.2f} {row['seconds']:.1f}s", flush=True)
        pd.DataFrame(rows).to_parquet(out)
        if len(store) % 30 == 0:           # every 10 proteins (3 keys each)
            _save_preds(arm, store, quiet=True)
    # run_b4 previously populated `store` and never wrote it: every predicted
    # structure for every MPNN arm was discarded. That is what made Agent 5's
    # patch-survival test impossible and cost a recovery run.
    _save_preds(arm, store)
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
        rows = prev.to_dict("records")
        print(f"[a2] loaded {len(rows)} existing rows (resume-aware: already "
              f"scored proteins are skipped, never re-folded)", flush=True)
    slot = acquire_lock("a2-designability", slots=ESMFOLD_SLOTS)
    try:
        t0 = time.time()
        load_model()
        print(f"[a2] model ready in {time.time() - t0:.1f}s", flush=True)
        for arm in which:
            base, _, sel = arm.partition(":")
            if base in MPNN_ARMS:
                idx = [int(x) for x in sel.split(",")] if sel else None
                # RESUME, do not redo: keep rows already scored for this arm and
                # skip those combinations below. Re-folding work already paid for
                # is the most expensive mistake available tonight.
                run_b4(rows, mpnn_idx=idx, arm=base)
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
