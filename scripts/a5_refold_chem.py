#!/usr/bin/env python
"""Do the patches SURVIVE FOLDING, or do they only exist on the input?

The test that could still defeat the combination arm. Every chemical number in
this project so far -- mine included -- is measured on the backbone the
sequence was designed FOR. That does not establish that a patch exists on the
structure the sequence actually FOLDS INTO. If the identity-free patches that
reach 10.37 on the design backbone collapse toward B0's 3.97 in the ESMFold
prediction, the headline is an artifact of scoring the input rather than the
output.

scTM does NOT protect against this, which is the whole reason the test is
worth running: scTM is a CA-level global fold agreement, while a patch is a
local side-chain-placement property. A structure can score scTM 0.97 and still
bury the residues we were counting as exposed.

Reads Agent 2's persisted predictions (format theirs, per their spec):
    results/a2_pred_<arm>.npz        with "." in the arm replaced by "_"
    keys "<tag>|atom37" (L,37,3) float32 ANGSTROM, openfold atom37 layout
         "<tag>|mask"   (L,37) bool  -- which slots actually exist
         "<tag>|plddt"  (L,)  float32, 0-100
    tag  f"s{seed}_{index:02d}_m{mpnn_i}"  for redesigned arms (mpnn_*)
         f"s{seed}_{index:02d}"            for own-sequence arms (B0, highnoise)

Agent 2's indexing warnings, all honoured below:
  * the |mask MUST be applied before any SASA or neighbour count -- unset
    slots hold meaningless coordinates and including them inflates burial;
  * N/CA/C are atom37 slots 0/1/2 and always present, which is what the
    virtual-CB construction needs;
  * these are Angstrom. The `ca` field in a3_samples.npz is NANOMETRES and is
    never touched here.
  * join on eta_z + redesign_of, not the arm string: "B1" has been reassigned.

Two measurement choices, both stated because they change the reading:

* ESMFold's side chains are PREDICTIONS, not packings. To compare like with
  like against the design-backbone numbers -- which were FASPR-packed -- the
  predicted backbone is ALSO FASPR-packed, and both are reported. The
  identity-free metrics do not care either way, which is the point of them.
* The sequence is identical on both sides by construction, so composition is
  held fixed and any change is placement and geometry.

This agent does NOT run ESMFold (slot `a`, 15.6 GB, Agent 2's alone).
"""
from __future__ import annotations

import argparse
import re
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
TAG = re.compile(r"^s(\d+)_(\d+)(?:_m(\d+))?$")

# design-side arm in a5_b4.parquet / a5_eta15_mpnn.parquet for each refold arm
DESIGN = {
    "mpnn_highnoise": ("a5_b4.parquet", "comb_i{m}/faspr"),
    "B4_mpnn": ("a5_b4.parquet", "b4_i{m}/faspr"),
    "mpnn_etaz1.5": ("a5_eta15_mpnn.parquet", "mpnn_eta15_i{m}/faspr"),
    "B0_default": ("a5_b4.parquet", "b0/faspr"),
    "highnoise_global_1.0": ("a5_b4.parquet", "high/faspr"),
}


def seq_for(arm, seed, idx, mi, mpnn, banks):
    """The sequence that was folded: MPNN's for redesigned arms, LD1's own
    otherwise. Returns None if it cannot be established -- never guessed.

    Dispatch is by PRESENCE IN THE SEQUENCE TABLE, not by arm name. It used
    to test `arm.startswith("mpnn_")`, which is true of `mpnn_highnoise` and
    `mpnn_etaz1.5` but FALSE of `B4_mpnn` -- the plain-ProteinMPNN control,
    whose name ends with the prefix instead of starting with it. That arm
    therefore fell through to the own-sequence branch, found no bank, and
    every one of its 120 proteins was rejected as "sequence not
    recoverable". The failure was silent at the arm level: the script simply
    produced no rows for it, which is a plausible reason the plain-MPNN
    refold comparison was missing from this project entirely.
    """
    if (mpnn.arm == arm).any():
        q = mpnn[(mpnn.arm == arm) & (mpnn.seed == seed)
                 & (mpnn["index"] == idx) & (mpnn.mpnn_i == mi)]
        return str(q.iloc[0].seq) if len(q) else None
    key = banks.get(arm)
    if key is None:
        return None
    src, fmt = key
    aa = src.get(fmt.format(seed=seed, field="aa"))
    if aa is None or idx >= len(aa):
        return None
    return "".join(THREE_TO_ONE[B4.AA3[int(a)]]
                   for a in np.clip(aa[idx], 0, 20))


def load_banks():
    """Own-sequence arms need their parent bank to recover the sequence."""
    out = {}
    try:
        c = dict(np.load(RES / "correction_samples.npz", allow_pickle=True))
        out["B0_default"] = (c, "baseline{suf}_{field}")
        out["highnoise_global_1.0"] = (c, "noise_global_1.0{suf}_{field}")
    except FileNotFoundError:
        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=None,
                    help="arm names; default every a2_pred_*.npz found")
    ap.add_argument("--cut", type=int, default=17)
    ap.add_argument("--out", default=str(RES / "a5_refold_chem.parquet"))
    a = ap.parse_args()

    files = sorted(RES.glob("a2_pred_*.npz"))
    if not files:
        print("No results/a2_pred_*.npz yet.\n"
              "Agent 2 persists these as a by-product of the scale-up; the arm "
              "this test needs most is mpnn_highnoise (the headline arm).\n"
              "Nothing to do until one lands.")
        return

    geom = np.load(RES / "sidechain_geometry.npy", allow_pickle=True).item()
    sapref = SAP.load_ref()
    mpnn = pd.read_parquet(RES / "a2_mpnn_seqs.parquet")
    banks = load_banks()
    rows, fails = [], []

    for f in files:
        arm_file = f.name[len("a2_pred_"):-len(".npz")]
        d = dict(np.load(f, allow_pickle=True))
        tags = sorted({k.split("|")[0] for k in d if k.endswith("|atom37")})
        # recover the true arm name: the file mangles "." to "_"
        arm = next((x for x in DESIGN if x.replace(".", "_") == arm_file),
                   arm_file)
        if a.arms and arm not in a.arms:
            continue
        print(f"{f.name}: arm={arm}, {len(tags)} proteins", flush=True)

        for t in tags:
            m = TAG.match(t)
            if not m:
                fails.append((arm, t, "unparseable tag"))
                continue
            seed, idx = int(m.group(1)), int(m.group(2))
            mi = int(m.group(3)) if m.group(3) is not None else None
            X = np.asarray(d[f"{t}|atom37"], dtype=float)
            M = np.asarray(d[f"{t}|mask"]).astype(bool)
            seq = seq_for(arm, seed, idx, mi, mpnn, banks)
            if seq is None:
                fails.append((arm, t, "sequence not recoverable"))
                continue
            if len(seq) != len(X):
                fails.append((arm, t, f"length {len(seq)} vs {len(X)}"))
                continue
            aa = np.array([AA_INDEX[ONE[c]] for c in seq])
            # mask to the canonical set so SASA denominators match every other
            # arm in the study, AND honour Agent 2's existence mask
            M = M & rc.restype_atom37_mask[aa].astype(bool)

            base = dict(refold_arm=arm, parent_seed=seed, parent_index=idx,
                        mpnn_i=mi, tag=t,
                        plddt_mean=float(np.mean(d[f"{t}|plddt"]))
                        if f"{t}|plddt" in d else np.nan)
            pr = f"{arm}_s{seed}_{idx}" + (f"_m{mi}" if mi is not None else "")

            # (a) the prediction exactly as ESMFold produced it
            r = B4.row_for(X, M, aa, arm, pr, "esmfold", a.cut, geom, sapref)
            if r:
                rows.append({**r, **base})
            else:
                fails.append((arm, t, "metrics failed on raw prediction"))

            # (b) predicted BACKBONE, FASPR-packed: like-for-like with the
            #     design-side numbers, which were also FASPR-packed
            Z, amz, aaz = SAP.faspr_with_seq(X, M, aa, seq, f"rf_{pr}")
            if Z is None:
                fails.append((arm, t, "FASPR failed on prediction"))
            else:
                r = B4.row_for(Z, amz, aaz, arm, pr, "faspr", a.cut, geom,
                               sapref)
                if r:
                    rows.append({**r, **base})

    if not rows:
        print("no rows produced")
        for x in fails[:20]:
            print("  ", x)
        return
    df = pd.DataFrame(rows)
    df["armn"] = df.arm + "/" + df.refiner
    df.to_parquet(a.out, index=False)
    print(f"\nwrote {a.out}: {len(df)} rows; {len(fails)} failures")
    for x in fails[:20]:
        print("  ", x)
    report(df, a.cut)


def report(df, cut):
    print("\n" + "=" * 92)
    print("PATCH SURVIVAL THROUGH FOLDING: design backbone vs ESMFold "
          "prediction")
    print("=" * 92)
    print("""
The sequence is identical on both sides, so composition is fixed and any
change is placement and geometry. Composition-only metrics therefore CANNOT
move here, which is exactly why this test is informative about the thing
amendment 25 left in doubt.

Read wexp_per_res and wpatch first (weighted, Phe-equivalents): they are the
amendment-25 replacements. largest_patch_free is printed last, for continuity
only -- it selects on the sequence and is inflated by alanine.

scTM does not protect against a local collapse. Agent 2's scRMSD is CA-only at
0.91 A mean, so side-chain placement is unconstrained by anything in their
table: their columns certify FOLDING and never certified the CHEMISTRY. A
structure can score scTM 0.97 and still bury every residue we counted as
exposed.""")

    # Weighted metrics lead, per amendment 25: largest_patch_free selects on
    # the sequence and is inflated by alanine, so it is kept only for
    # continuity with earlier numbers and is NOT the quantity to read.
    cols = ("wexp_per_res", "wsurf_ratio", "wpatch_0p2", "largest_patch_h6",
            "sap_max", "hb_per_res", "rg", "largest_patch_free",
            "surf_ratio_free")
    b4 = pd.read_parquet(RES / "a5_b4.parquet")
    B0REF = "wexp_per_res"          # the primary, weighted and relabel-proof
    b0f = b4[b4.armn == "b0/faspr"][B0REF].mean()

    for arm, g in df[df.refiner == "faspr"].groupby("refold_arm"):
        spec = DESIGN.get(arm)
        if spec is None:
            continue
        path, fmt = spec
        try:
            dsrc = pd.read_parquet(RES / path)
        except FileNotFoundError:
            continue
        for mi, gg in (g.groupby("mpnn_i") if g.mpnn_i.notna().any()
                       else [(None, g)]):
            darm = fmt.format(m=int(mi)) if mi is not None else fmt
            dg = dsrc[dsrc.armn == darm] if "armn" in dsrc else dsrc.iloc[:0]
            if dg.empty:
                continue
            # pair on the proteins that actually have both sides
            keys = set(zip(gg.parent_seed, gg.parent_index))
            dp = dg[[(s, i) in keys for s, i in
                     zip(dg.parent_seed, dg.parent_index)]] \
                if "parent_seed" in dg else dg
            print(f"\n  {arm}" + (f" mpnn_i={int(mi)}" if mi is not None
                                  else "")
                  + f"   design n={len(dp)}  refold n={len(gg)}")
            print(f"    {'metric':20s} {'design':>9s} {'refold':>9s} "
                  f"{'retained':>9s}")
            for c in cols:
                dv, pv = dp[c].mean(), gg[c].mean()
                print(f"    {c:20s} {dv:9.3f} {pv:9.3f} "
                      f"{100 * pv / dv if dv else float('nan'):8.1f}%")
            dv, pv = dp[B0REF].mean(), gg[B0REF].mean()
            if dv > b0f:
                print(f"    -> of the WEIGHTED exposed-hydrophobicity gain "
                      f"over B0, {100 * (pv - b0f) / (dv - b0f):.1f}% survives "
                      f"folding")
                print(f"       (B0 {b0f:.4f} -> design {dv:.4f} -> "
                      f"refold {pv:.4f} Phe-eq/res)")
            # paired, same protein, which is the strongest form here
            if "parent_seed" in dp and len(dp) and len(gg):
                mg = dp[["parent_seed", "parent_index", B0REF]].merge(
                    gg[["parent_seed", "parent_index", B0REF]],
                    on=["parent_seed", "parent_index"],
                    suffixes=("_d", "_r"))
                if len(mg):
                    dl = (mg[f"{B0REF}_r"]
                          - mg[f"{B0REF}_d"]).to_numpy(float)
                    r = np.random.default_rng(0)
                    bs = dl[r.integers(0, len(dl), (4000, len(dl)))].mean(1)
                    lo, hi = np.percentile(bs, [2.5, 97.5])
                    print(f"    paired refold - design, n={len(dl)}: "
                          f"{dl.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
                          + ("" if lo <= 0 <= hi else "  SIGNIFICANT"))

    print("\nESMFold's own side chains vs FASPR on the same prediction "
          "(identity-free metrics should barely move):")
    for arm, g in df.groupby("refold_arm"):
        e = g[g.refiner == "esmfold"]
        p = g[g.refiner == "faspr"]
        if e.empty or p.empty:
            continue
        print(f"  {arm:24s} wexp/res {e.wexp_per_res.mean():.4f} vs "
              f"{p.wexp_per_res.mean():.4f}   "
              f"wpatch {e.wpatch_0p2.mean():6.2f} vs "
              f"{p.wpatch_0p2.mean():6.2f}   "
              f"HYD6 {e.largest_patch_h6.mean():5.2f} vs "
              f"{p.largest_patch_h6.mean():5.2f}")


if __name__ == "__main__":
    main()
