"""Agent 2 — identify arms by their PHYSICS, not by a reusable label.

Why this exists. The label "B1" has already been reassigned once: amendment 20
redefined **B1 := eta_z 1.0** (backbone 0.1), which is the arm I had been
calling `highnoise_global_1.0`. Meanwhile I had scored Agent 3's
`bb0.1_lat1.5_FINAL` under the arm name `B1_tuned_noise`, which is now actively
wrong -- that arm is eta_z = 1.5, not B1. A label that can be reassigned is not
a safe join key for a benchmark, so every row gets the noise scales it was
actually generated with, plus the parent it was redesigned from.

Also annotates, for every redesign arm, BOTH:
  * `mut_frac`      absolute mutated fraction = 1 - identity to the parent
  * `mut_frac_of_full`  that fraction divided by the fraction a FULL MPNN
    redesign mutates **on the same parent**

The second column is required because full redesign mutates a different amount
on each parent (~43% on B0 vs ~62% on B1-as-eta_z-1.0). Without it a "20%
budget" means 47% of full redesign on B0 but only 32% on B1, and the
cross-parent comparison is confounded by construction.

Idempotent. Usage: python scripts/a2_arm_meta.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

REPO = Path(__file__).resolve().parent.parent
DESIG = REPO / "results" / "a2_designability.parquet"

# Arms I have scored. `canonical` is the protocol's current name for the same
# physical configuration; None means the arm has no protocol letter.
# `redesign_of` names the parent arm whose BACKBONES were reused.
ARM_META = {
    "B0_default": dict(eta_z=0.1, eta_x=0.1, canonical="B0",
                       redesign_of=None, seq_source="model"),
    # amendment 20: B1 := eta_z 1.0, backbone 0.1
    "highnoise_global_1.0": dict(eta_z=1.0, eta_x=0.1, canonical="B1",
                                 redesign_of=None, seq_source="model"),
    # NOT B1. eta_z 1.5, from Agent 3's bank. (Legacy name: B1_tuned_noise.)
    "etaz0.5_a3bank": dict(eta_z=0.5, eta_x=0.1, canonical=None,
                           redesign_of=None, seq_source="model"),
    "mpnn_highnoise_abias": dict(eta_z=1.0, eta_x=0.1, canonical=True,
                                 redesign_of="highnoise_global_1.0",
                                 seq_source="mpnn", mpnn_T=0.1,
                                 aa_bias="A:negative"),
    "b4_mpnnT0.2": dict(eta_z=0.1, eta_x=0.1, canonical=True,
                        redesign_of="B0_default", seq_source="mpnn",
                        mpnn_T=0.2, aa_bias="none"),
    "b4_mpnnT0.3": dict(eta_z=0.1, eta_x=0.1, canonical=True,
                        redesign_of="B0_default", seq_source="mpnn",
                        mpnn_T=0.3, aa_bias="none"),
    "b4_mpnnT0.5": dict(eta_z=0.1, eta_x=0.1, canonical=True,
                        redesign_of="B0_default", seq_source="mpnn",
                        mpnn_T=0.5, aa_bias="none"),
    "mpnn_highnoise_selrep": dict(eta_z=1.0, eta_x=0.1, canonical=True,
                                  redesign_of="highnoise_global_1.0",
                                  seq_source="mpnn_selective", mpnn_T=0.1,
                                  aa_bias="none"),
    "etaz1.5_a3bank": dict(eta_z=1.5, eta_x=0.1, canonical=None,
                           redesign_of=None, seq_source="model"),
    "B4_mpnn": dict(eta_z=0.1, eta_x=0.1, canonical="B4",
                    redesign_of="B0_default", seq_source="mpnn_full"),
    "mpnn_highnoise": dict(eta_z=1.0, eta_x=0.1, canonical=None,
                           redesign_of="highnoise_global_1.0",
                           seq_source="mpnn_full"),
    "mpnn_etaz1.5": dict(eta_z=1.5, eta_x=0.1, canonical=None,
                         redesign_of="etaz1.5_a3bank",
                         seq_source="mpnn_full"),
}

# `B1_tuned_noise` is a misleading name now; rename it to its physics. Keep the
# old name in `arm_legacy` so an earlier join can still be traced.
RENAME = {"B1_tuned_noise": "etaz1.5_a3bank"}


def main():
    df = pd.read_parquet(DESIG)
    df["arm_legacy"] = df.get("arm_legacy", df["arm"])

    for old, new in RENAME.items():
        if (df.arm == old).any():
            df.loc[df.arm == old, "arm"] = new
            print(f"[a2] renamed arm {old} -> {new} "
                  f"(it is eta_z 1.5, and 'B1' now means eta_z 1.0)")

    for col in ("eta_z", "eta_x", "canonical", "redesign_of", "seq_source"):
        df[col] = df["arm"].map(
            {a: m.get(col) for a, m in ARM_META.items()})

    # Backfill the frozen flags and the labelling column for rows written
    # before those columns existed. metric_kind follows seq_source: an arm that
    # refolds the model's OWN sequence measures all-atom co-designability; an
    # arm that refolds a REPLACEMENT sequence measures fixed-backbone
    # designability. They must never be averaged together.
    kind = {"model": "all_atom_codesignability",
            "mpnn_full": "fixed_backbone_designability"}
    derived = df["seq_source"].map(kind)
    if "metric_kind" in df.columns:
        df["metric_kind"] = df["metric_kind"].where(
            df["metric_kind"].notna(), derived)
    else:
        df["metric_kind"] = derived
    idx = df["scTM_indexed"].where(df["scTM_indexed"].notna(), df["scTM"])
    for col, val in (("U1", idx >= 0.8),
                     ("U2", df["plddt_mean"] >= 70.0)):
        if col in df.columns:
            df[col] = df[col].where(df[col].notna(), val)
        else:
            df[col] = val
        df[col] = df[col].astype(bool)
    mism = int((df["metric_kind"].isna()).sum())
    if mism:
        print(f"[a2] WARNING: {mism} rows have no metric_kind "
              f"(unknown arm): {sorted(df[df.metric_kind.isna()].arm.unique())}")

    # mutation fractions for redesign arms
    if "identity_to_ld1" in df.columns:
        df["mut_frac"] = np.where(df.identity_to_ld1.notna(),
                                  1.0 - df.identity_to_ld1, np.nan)
        # full-redesign mutation fraction per parent, measured not assumed
        full = (df[df.seq_source == "mpnn_full"]
                .groupby("redesign_of").mut_frac.mean())
        df["mut_frac_full_for_parent"] = df["redesign_of"].map(full)
        df["mut_frac_of_full"] = df.mut_frac / df.mut_frac_full_for_parent
        print("\n[a2] full-redesign mutation fraction by parent "
              "(what a 'budget' is a fraction OF):")
        for parent, v in full.items():
            print(f"      {parent:24s} {v:.3f} mutated by full MPNN")
        print("      -> a 20% absolute budget is "
              + ", ".join(f"{0.20 / v:.0%} of full on {p}"
                          for p, v in full.items()))

    df.to_parquet(DESIG)
    print(f"\n[a2] annotated {len(df)} rows -> {DESIG.name}")
    cols = ["arm", "canonical", "eta_z", "redesign_of", "seq_source",
            "metric_kind"]
    print(df.groupby("arm").agg(
        n=("scTM", "size"), eta_z=("eta_z", "first"),
        canonical=("canonical", "first"), parent=("redesign_of", "first"),
        kind=("metric_kind", "first"),
        scTM=("scTM", "mean"), scTM_idx=("scTM_indexed", "mean"),
        mut=("mut_frac", "mean"),
    ).round(3).to_string())
    return df


if __name__ == "__main__":
    main()
