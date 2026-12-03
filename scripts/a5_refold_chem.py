#!/usr/bin/env python
"""Do the patches SURVIVE FOLDING, or do they only exist on the input?

The test that could still defeat the combination arm. Every chemical number in
this project so far -- mine included -- is measured on the backbone the
sequence was designed FOR. That does not establish that a patch exists on the
structure the sequence actually FOLDS INTO. If the identity-free patches that
reach 10.37 on the design backbone collapse toward B0's 3.97 in the ESMFold
prediction, the headline is an artifact of scoring the input rather than the
output, and scTM does not protect against it: scTM is a CA-level global fold
agreement, and a patch is a local side-chain-placement property. A structure
can have scTM 0.97 and still bury the residues we were counting as exposed.

This measures both, paired per protein, and reports the survival fraction.

What it needs. ESMFold's all-atom output, which `a2_refold.fold()` already
computes and returns as `atom_coords` (L,37,3) plus `atom_mask`, and which
`a2_designability.py` currently DISCARDS at line 166 (`pred = refold(seq)`,
then only scalars are kept). Saving it is a few lines in Agent 2's driver:

    preds[f"{arm}_s{seed}_{i}_X"] = pred["atom_coords"]
    preds[f"{arm}_s{seed}_{i}_M"] = pred["atom_mask"]
    preds[f"{arm}_s{seed}_{i}_seq"] = pred["seq"]
    ...
    np.savez_compressed(RES / "a2_pred_structures.npz", **preds)

This agent does NOT run ESMFold (slot `a` is Agent 2's, serial, 15.6 GB).

Two measurement choices, both stated because they change the reading:

* ESMFold's side chains are PREDICTIONS, not packings. To compare like with
  like against the design backbone -- which was FASPR-packed -- the predicted
  backbone is ALSO FASPR-packed, and both versions are reported. The
  identity-free metrics do not care either way, which is the point of them.
* The sequence is identical on both sides by construction, so composition is
  held fixed and any change is placement-and-geometry.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import a5_b4 as B4                                           # noqa: E402
import a5_sap as SAP                                         # noqa: E402
from laprot.constants import AA_INDEX, THREE_TO_ONE          # noqa: E402
from laprot.encoder import _add_paths                        # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc             # noqa: E402

RES = HERE.parent / "results"
ONE = {v: k for k, v in THREE_TO_ONE.items()}
PRED = RES / "a2_pred_structures.npz"


def describe_need():
    print("=" * 78)
    print(f"{PRED} DOES NOT EXIST -- blocked, by design")
    print("=" * 78)
    print("""
This agent cannot run ESMFold (slot `a`, 15.6 GB, Agent 2's alone), and the
predicted coordinates are computed and thrown away rather than saved.

THE FIX, in a2_designability.py around line 166, where `pred = refold(seq)`
already holds everything needed:

    preds[f"{arm}_s{seed}_{i}_X"]   = pred["atom_coords"]   # (L,37,3) Angstrom
    preds[f"{arm}_s{seed}_{i}_M"]   = pred["atom_mask"]     # (L,37) bool
    preds[f"{arm}_s{seed}_{i}_seq"] = pred["seq"]
    # after the loop
    np.savez_compressed(RES / "a2_pred_structures.npz", **preds)

No refold is repeated: this is the output of folds already paid for. Arms
needed, in priority order:
    mpnn_highnoise  (the combination arm -- the one that could be defeated)
    B4_mpnn         (the strongest baseline, same test)
    highnoise_global_1.0, B0_default  (parents, for the survival baseline)

Then: a5_refold_chem.py
""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=str(PRED))
    ap.add_argument("--cut", type=int, default=17)
    ap.add_argument("--out", default=str(RES / "a5_refold_chem.parquet"))
    a = ap.parse_args()
    p = Path(a.pred)
    if not p.exists():
        describe_need()
        return

    geom = np.load(RES / "sidechain_geometry.npy", allow_pickle=True).item()
    sapref = SAP.load_ref()
    design = pd.read_parquet(RES / "a5_b4.parquet")
    d = dict(np.load(p, allow_pickle=True))
    rows, fails = [], []

    stems = sorted({k.rsplit("_", 1)[0] for k in d if k.endswith("_X")})
    for stem in stems:
        X = np.asarray(d[f"{stem}_X"], dtype=float)
        M = (np.asarray(d[f"{stem}_M"]).astype(bool)
             if f"{stem}_M" in d else None)
        seq = str(d[f"{stem}_seq"]) if f"{stem}_seq" in d else None
        if seq is None:
            fails.append((stem, "no sequence stored"))
            continue
        aa = np.array([AA_INDEX[ONE[c]] for c in seq])
        canon = rc.restype_atom37_mask[aa].astype(bool)
        if M is None:
            M = canon
        # ESMFold emits every canonical slot; mask to the canonical set so the
        # SASA denominators match every other arm in the study
        M = M & canon

        # (a) predicted structure exactly as ESMFold produced it
        r = B4.row_for(X, M, aa, f"{stem}__pred", stem, "esmfold",
                       a.cut, geom, sapref)
        if r:
            rows.append(r)
        else:
            fails.append((stem, "metric failure on raw prediction"))

        # (b) predicted BACKBONE, FASPR-packed -- like-for-like with the
        #     design-side numbers, which were also FASPR-packed
        Z, amz, aaz = SAP.faspr_with_seq(X, M, aa, seq, f"rf_{stem}")
        if Z is None:
            fails.append((stem, "FASPR failed on prediction"))
        else:
            r = B4.row_for(Z, amz, aaz, f"{stem}__pred", stem, "faspr",
                           a.cut, geom, sapref)
            if r:
                rows.append(r)

    if not rows:
        print("no rows produced")
        return
    df = pd.DataFrame(rows)
    df["armn"] = df.arm + "/" + df.refiner
    df.to_parquet(a.out, index=False)
    print(f"wrote {a.out}: {len(df)} rows; {len(fails)} failures")
    for f in fails[:15]:
        print("  ", f)

    # ---------------- the comparison that answers the question ------------
    print("\n" + "=" * 90)
    print("PATCH SURVIVAL THROUGH FOLDING: design backbone vs ESMFold "
          "prediction")
    print("=" * 90)
    print("\nSequence is identical on both sides, so composition is fixed and")
    print("any change is placement and geometry. The identity-free metrics")
    print("are the ones to read: they depend only on the backbone, and the")
    print("backbone is exactly what folding changes.")
    cols = ("largest_patch_free", "surf_ratio_free", "largest_patch",
            "surf_ratio", "sap_max", "hb_per_res", "rg")
    # map predicted stems back onto the design-side arms
    pairs = [("mpnn_highnoise", "comb_i0/faspr"),
             ("B4_mpnn", "b4_i0/faspr"),
             ("highnoise_global_1.0", "high/faspr"),
             ("B0_default", "b0/faspr")]
    for pref, darm in pairs:
        pg = df[df.arm.str.startswith(pref) & (df.refiner == "faspr")]
        dg = design[design.armn == darm]
        if pg.empty or dg.empty:
            continue
        print(f"\n  {pref}  (design arm {darm})   "
              f"n_design={len(dg)} n_pred={len(pg)}")
        print(f"    {'metric':20s} {'design':>9s} {'refold':>9s} "
              f"{'retained':>9s}")
        for c in cols:
            dv, pv = dg[c].mean(), pg[c].mean()
            ret = 100 * pv / dv if dv else float("nan")
            print(f"    {c:20s} {dv:9.3f} {pv:9.3f} {ret:8.1f}%")
        b0 = design[design.armn == "b0/faspr"].largest_patch_free.mean()
        dv = dg.largest_patch_free.mean()
        pv = pg.largest_patch_free.mean()
        if dv > b0:
            kept = 100 * (pv - b0) / (dv - b0)
            print(f"    -> of the identity-free patch gain over B0, "
                  f"{kept:.1f}% survives folding")
            print(f"       (B0 {b0:.2f} -> design {dv:.2f} -> refold {pv:.2f})")


if __name__ == "__main__":
    main()
