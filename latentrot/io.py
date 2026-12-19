"""Parquet output with a JSON provenance sidecar, and the canonical schema.

The plan fixes a column vocabulary and forbids any metric that exists only in
memory. `write_table` enforces both: it refuses a frame carrying a column name
that is not in the vocabulary (a typo or a rename is an error, not a silent
new column), and it always writes the sidecar.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

# The canonical columns from the plan, plus the ones the tasks here add. Any
# addition belongs in this list with a comment, so the vocabulary stays a
# single reviewable object.
CANONICAL = {
    # identity of the row
    "pdb_id", "resi", "native_aa", "decoded_aa", "native_rotamer",
    "decoded_rotamer", "chi1", "chi2", "condition", "direction_id", "step",
    "seed",
    # metrics
    "bb_rmsd_NCO", "cb_dev", "max_vdw_overlap", "n_clashes", "rotamer_outlier",
    "bond_z_max", "angle_z_max", "sasa_rel", "ss_dssp",
    # --- additions, each used by a named task ---
    "chain",                  # auth chain id; pdb_id alone is not a key
    "entity_id",              # RCSB polymer entity, for the cluster/exclusion audit
    "resseq",                 # author residue number, for cross-reference to the PDB
    "target_rotamer",         # T3: the class an edit was aimed at
    "source_rotamer",         # T3: the class it started from
    "native_bin", "decoded_bin",          # staggered p/t/m label (rotamers.py)
    "native_mode_dist", "decoded_mode_dist",  # T3 smearing: distance to the well
    "chi1_native", "chi2_native",         # native angles alongside decoded
    "chi1_err", "chi2_err",               # wrapped error vs native
    "identity_kept",          # decoded_aa == native_aa
    "logit_margin",           # native-identity logit minus best competitor
    "reached_target",         # decoded_rotamer == target_rotamer
    "joint_success",          # reached_target AND identity_kept
    "sc_rmsd",                # side-chain heavy-atom RMSD vs native
    "frame",                  # "global" or "canonical" (local backbone frame)
    "alpha",                  # step size in latent std units (alias of `step`)
    "n_clashes_native", "max_vdw_overlap_native",   # per-residue native baseline
    "phi_shift", "psi_shift",            # at the edited residue
    "phi_shift_nb", "psi_shift_nb",      # max over +/-2 neighbours
    "bond_z_mean", "angle_z_mean",
    "bond_z_max_generic", "angle_z_max_generic",   # side-chain, generic ideals
    "cb_chirality_ok",
    "collateral_sc_rmsd", "collateral_identity_flips",
    "collateral_rotamer_changes", "collateral_new_clashes",
    "specificity_ratio",
    "n_neighbours_seq", "n_neighbours_space",
    "plddt",                  # AFDB only; NaN for crystal structures
    "occupancy_min", "bfactor_mean",
    "resolution", "chain_len",
    "stratum_burial", "stratum_ss",
    "fit_stratum", "test_stratum",
    "permutation",            # T5 shuffled-label control index
    "z_source",               # "mean" or "sample"
    "edited_resi",            # T5 off-target control: where the edit was applied
    "nearest_training_identity",   # T6 novelty check

    # ------------------------------------------------------------------
    # Part B (PLAN_T8_T13). The plan fixes twelve names and they are first
    # here; the rest are the keys and controls those twelve need in order to
    # be a row rather than a number, each tagged with the task that writes it.
    # ------------------------------------------------------------------
    "shadow_type",            # T8: residue type whose chi definition was used
    "shadow_chi1", "shadow_chi2",
    "shadow_bond_len",
    "fiber_dim",              # T9
    "between_rank",
    "margin_native",          # T10
    "margin_gradient",
    "alpha_break_pred", "alpha_break_obs",
    "swap_displacement",      # T12
    "payload_r2",             # T11

    # T8 support
    "shadow_slot",            # the atom37 slot read; `shadow_type` may share it
    "shadow_circ_sd",         # across-slot circular SD of chi1 at this residue
    "shadow_circ_mean",
    "shadow_agrees",          # circ SD below the pre-registered 15 deg line
    "shadow_n_slots",
    "gate_passed",
    # T9 support
    "n_chi",                  # chi angles the type possesses (not: classified)
    "fiber_dim_95",
    "total_variance",
    "mi_identity", "mi_rotamer",   # per-dimension, bits
    "latent_dim",
    # T10 support
    "margin_gradient_method",      # tangent@0 | tangent@operating | secant
    "margin_competitor",
    "alpha_reach_pred",
    "predicted_steerable", "observed_steerable",
    "ref_alpha",
    "joint_rate_obs",
    "prediction_recorded_before_measurement",
    # T11 support
    "ablation",               # class_mean | zero | prior_sample | dim<k>_zero | ...
    "ablated_dim",
    "dev_N", "dev_C", "dev_O",
    "backbone_share",
    "phi_err", "psi_err",
    "ca_shift",
    # T12 support
    "swap_kind",              # symmetric | asymmetric_heteroatom | ... | noop
    "swap_pairs",
    "swap_displacement_abs",
    "swap_cosine",
    "ordering_label",
    "offtarget_resi",         # T12 non-locality control: which residue was swapped
}


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def git_dirty() -> bool:
    try:
        return bool(subprocess.check_output(["git", "status", "--porcelain"],
                                            text=True).strip())
    except Exception:
        return False


def check_columns(df: pd.DataFrame) -> None:
    extra = set(df.columns) - CANONICAL
    if extra:
        raise ValueError(
            f"non-canonical columns {sorted(extra)}; add them to "
            "latentrot.io.CANONICAL with a comment, or fix the name")


def write_table(df: pd.DataFrame, path, config: dict,
                strict: bool = True) -> Path:
    """Write Parquet plus `<path>.json` provenance. Returns the Parquet path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if strict:
        check_columns(df)
    df.to_parquet(path, index=False)
    side = dict(
        path=str(path), n_rows=int(len(df)), columns=list(df.columns),
        written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        git_sha=git_sha(), git_dirty=git_dirty(),
        python=sys.version.split()[0], argv=sys.argv, config=config,
    )
    path.with_suffix(path.suffix + ".json").write_text(json.dumps(side, indent=1,
                                                                 default=str))
    return path


def read_table(path) -> pd.DataFrame:
    return pd.read_parquet(path)
