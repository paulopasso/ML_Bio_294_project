#!/usr/bin/env python
"""Agent 7 -- assemble the ONE per-protein panel every candidate joint metric
is computed from, with the Agent-5 <-> Agent-2 join VERIFIED BY KEY, not by
order.

Why this exists. The coordinator's `coord_joint_yield.py` joins Agent 5's
physical/chemical table to Agent 2's refold table **by row order** and says so.
Order joins are how amendment 9f's spurious Rosetta result happened. Every
candidate metric I compare tonight is a function of per-protein quality AND
per-protein chemistry, so if the join is wrong every metric is wrong in the
same direction and the comparison between metrics tells us nothing. So this
script:

  * joins on (parent_arm, seed, index, mpnn_i) parsed out of Agent 5's
    `protein` id and Agent 5's `arm`, against Agent 2's own (arm, seed, index,
    mpnn_i) columns;
  * CROSS-CHECKS the join on `identity_to_ld1`, which both tables carry and
    neither derives from the other -- Agent 5 computes it from the packed
    sequence, Agent 2 from the ProteinMPNN output. A key join that disagrees
    on identity is a wrong join, and the script fails loudly rather than
    writing a panel;
  * reports the order-join vs key-join disagreement count, so the
    coordinator's number can be confirmed or corrected rather than trusted.

Provenance is a first-class column, not a note. `metric_kind` separates
`all_atom_codesignability` (La-Proteina's own sequence) from
`fixed_backbone_designability` (a redesigned sequence on LD1's backbone).
Averaging those is a category error; the panel keeps them apart and every
downstream metric is computed within one kind at a time.

Usage:
    a7_panel.py                 # build results/a7_panel.parquet
    a7_panel.py --check         # join audit only, write nothing
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"

# Agent 5 arm -> (Agent 2 arm, mpnn_i, parent bank arm, provenance)
ARM_MAP = {
    "b0":      ("B0_default",           None, "B0_default",           "model"),
    "high":    ("highnoise_global_1.0", None, "highnoise_global_1.0", "model"),
    "b4_i0":   ("B4_mpnn",              0,    "B0_default",           "mpnn_full"),
    "b4_i1":   ("B4_mpnn",              1,    "B0_default",           "mpnn_full"),
    "comb_i0": ("mpnn_highnoise",       0,    "highnoise_global_1.0", "mpnn_full"),
    "comb_i1": ("mpnn_highnoise",       1,    "highnoise_global_1.0", "mpnn_full"),
}
# Agent 5 `protein` prefix -> seed/index parse. 'low' is the b0 bank.
PROT_RE = re.compile(r"^(?P<stem>.+)_s(?P<seed>\d+)_(?P<idx>\d+)$")

NATURAL = {"crystal", "afdb"}


def parse_protein(p: str):
    m = PROT_RE.match(str(p))
    if not m:
        return None, None, None
    return m.group("stem"), int(m.group("seed")), int(m.group("idx"))


def load_a5() -> pd.DataFrame:
    """Agent 5's per-protein physical + chemical table, FASPR-packed rows."""
    b = pd.read_parquet(RES / "a5_b4.parquet").copy()
    stem, seed, idx = zip(*[parse_protein(p) for p in b.protein])
    b["p_stem"], b["seed"], b["index"] = stem, seed, idx
    # a5_b4 carries one row per (arm, protein, refiner); for the model-sequence
    # arms (b0/high) that is two refiners. Keep 'faspr' so every arm in the
    # panel has had its side chains rebuilt by the SAME packer -- otherwise
    # the redesign arms carry a packer effect the model arms do not, which is
    # exactly the comparator error of amendment 9f.
    # The natural references are NOT repacked -- they are measured as
    # deposited, which is the point of a reference. They carry refiner='none'
    # and are selected separately.
    gen = b[(b.refiner.astype(str) == "faspr")
            & (~b.arm.astype(str).isin(NATURAL))]
    nat = b[b.arm.astype(str).isin(NATURAL)]
    return pd.concat([gen, nat], ignore_index=True)


def load_a2() -> pd.DataFrame:
    a = pd.read_parquet(RES / "a2_designability.parquet").copy()
    a["mpnn_i"] = a.mpnn_i.astype("float")
    return a


def build(check_only: bool = False) -> pd.DataFrame:
    a5 = load_a5()
    a2 = load_a2()
    rows, audit = [], []

    for a5_arm, (a2_arm, mi, parent, prov) in ARM_MAP.items():
        left = a5[a5.arm.astype(str) == a5_arm].sort_values(["seed", "index"])
        right = a2[a2.arm.astype(str) == a2_arm]
        if mi is None:
            right = right[right.mpnn_i.isna()]
        else:
            right = right[right.mpnn_i == float(mi)]
        right = right.sort_values(["seed", "index"])
        if left.empty or right.empty:
            audit.append((a5_arm, a2_arm, len(left), len(right), "EMPTY", np.nan))
            continue

        m = left.merge(
            right[["seed", "index", "scTM", "scTM_indexed", "scRMSD_aligned",
                   "plddt_mean", "ptm", "seconds", "src_key", "metric_kind",
                   "seq_source", "mut_frac", "identity_to_ld1", "eta_z",
                   "eta_x", "redesign_of"]],
            on=["seed", "index"], how="inner", suffixes=("_a5", "_a2"),
            validate="one_to_one",
        )

        # --- the cross-check that makes the join trustworthy -----------------
        if mi is not None:
            d = (m.identity_to_ld1_a5.astype(float)
                 - m.identity_to_ld1_a2.astype(float)).abs()
            worst = float(np.nanmax(d)) if len(d) else np.nan
            if np.isfinite(worst) and worst > 1e-6:
                raise SystemExit(
                    f"JOIN FAILED for {a5_arm}: identity_to_ld1 disagrees by "
                    f"up to {worst:.6f} on {int((d > 1e-6).sum())}/{len(d)} "
                    f"proteins. Agent 5 and Agent 2 compute this independently, "
                    f"so a key join that disagrees is a WRONG join. Not writing "
                    f"a panel.")
        else:
            worst = np.nan

        # --- how much the order join would have differed --------------------
        n_ord_bad = np.nan
        if len(left) == len(right):
            lo = left.sort_values(["seed", "index"]).reset_index(drop=True)
            ro = right.sort_values(["seed", "index"]).reset_index(drop=True)
            n_ord_bad = int(((lo.seed.values != ro.seed.values)
                             | (lo["index"].values != ro["index"].values)).sum())

        audit.append((a5_arm, a2_arm, len(left), len(right), len(m), worst,
                      n_ord_bad))
        m["panel_arm"] = a5_arm
        m["a2_arm"] = a2_arm
        m["parent_arm"] = parent
        m["provenance"] = prov
        m["population"] = "generated"
        rows.append(m)

    # --- natural reference populations: no refold, U4/U5 only ---------------
    for nat in sorted(NATURAL):
        n = a5[a5.arm.astype(str) == nat].copy()
        if n.empty:
            continue
        for c in ("scTM", "scTM_indexed", "scRMSD_aligned", "plddt_mean",
                  "ptm", "mut_frac"):
            n[c] = np.nan
        n["metric_kind"] = "natural_reference"
        n["seq_source"] = "native"
        n["panel_arm"] = nat
        n["a2_arm"] = nat
        n["parent_arm"] = nat
        n["provenance"] = "native"
        n["population"] = "natural"
        n["identity_to_ld1_a5"] = np.nan
        rows.append(n)

    print("JOIN AUDIT (a5 arm, a2 arm, n_left, n_right, n_joined, "
          "max |d identity|, n order-join mismatches)")
    for r in audit:
        print("  " + "  ".join(str(x) for x in r))

    df = pd.concat(rows, ignore_index=True)
    df["identity_to_ld1"] = df.get("identity_to_ld1_a5")
    if check_only:
        return df

    out = RES / "a7_panel.parquet"
    df.to_parquet(out, index=False)
    print(f"\nwrote {out}: {len(df)} rows, arms {sorted(df.panel_arm.unique())}")
    print(df.groupby(["panel_arm", "metric_kind"]).size().to_string())
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    build(check_only=a.check)
