#!/usr/bin/env python
"""Is ProteinMPNN required, or does ANY composition-matched sequence plus
FASPR reach patch_free ~10?

The coordinator's second-most-decisive question tonight. If random sequences
with MPNN's composition match MPNN's chemistry, the combination arm's gain is
"FASPR plus composition" and ProteinMPNN is incidental -- which would make the
result far less interesting.

Three nulls, all on the SAME high-noise parent backbones, all FASPR-packed the
same way, so only the sequence differs:

  shuf_mpnn   MPNN's sequence with its positions randomly permuted. EXACTLY
              MPNN's composition, none of MPNN's placement. This is the
              decisive one: it isolates placement from composition.
  shuf_ld1    LD1's own sequence permuted. LD1 composition, random placement.
  comp_nat    sampled i.i.d. from the natural crystal composition. Neither
              LD1's nor MPNN's composition.

A SECOND PURPOSE, which turned out to matter as much. These nulls calibrate the
no-information point of my own metrics, and one of them is not monotone:
`surf_ratio_free` is hyd[exposed]/hyd[all], so RANDOM placement drives it to
1.0 while natural proteins sit at 0.75 -- hydrophobics are *depleted* at
exposed positions in real proteins. So that metric must be read as DISTANCE
FROM NATURAL, not "higher is better", and an arm above ~0.75 is overshooting
rather than improving. Nothing in the study overshoots, but the null is what
establishes that, and without it a naive reading would rank a random sequence
above a crystal. Reported here and in the write-up.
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
from laprot.constants import AA3, AA_INDEX, THREE_TO_ONE     # noqa: E402
from laprot.encoder import _add_paths                        # noqa: E402
from a5_io import safe_parquet                             # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc             # noqa: E402

RES = HERE.parent / "results"
ONE = {v: k for k, v in THREE_TO_ONE.items()}
NAT_COMP = None


def natural_composition(n=30):
    """Amino-acid frequencies of the deposited crystal reference set."""
    from collections import Counter
    c = Counter()
    for _, _, _, aa in B4.A5.reference_structures("data/crystal", None, n):
        c.update(AA3[int(a)] for a in aa)
    tot = sum(c.values())
    letters = sorted(THREE_TO_ONE[k] for k in c)
    p = np.array([c[ONE[x]] / tot for x in letters])
    return letters, p / p.sum()


def run(n_rep, cut, out):
    geom = np.load(RES / "sidechain_geometry.npy", allow_pickle=True).item()
    sapref = SAP.load_ref()
    bank = dict(np.load(RES / "correction_samples.npz", allow_pickle=True))
    mp = pd.read_parquet(RES / "a2_mpnn_seqs.parquet")
    letters, pnat = natural_composition()
    rows, fails = [], 0

    for seed, suf in {0: "", 1: "_s1", 2: "_s2"}.items():
        Xh = bank[f"noise_global_1.0{suf}_X"].astype(float)
        aah = np.clip(bank[f"noise_global_1.0{suf}_aa"], 0, 20)
        for i in range(len(aah)):
            protein = f"high_s{seed}_{i}"
            aa_p = aah[i]
            L = len(aa_p)
            ld1_seq = "".join(THREE_TO_ONE[AA3[int(a)]] for a in aa_p)
            sel = mp[(mp.arm == "mpnn_highnoise") & (mp.seed == seed)
                     & (mp["index"] == i) & (mp.mpnn_i == 0)]
            if sel.empty:
                continue
            mpnn_seq = str(sel.iloc[0].seq)

            for rep in range(n_rep):
                rng = np.random.default_rng(1000 * seed + 10 * i + rep)
                cands = {
                    "shuf_mpnn": "".join(rng.permutation(list(mpnn_seq))),
                    "shuf_ld1": "".join(rng.permutation(list(ld1_seq))),
                    "comp_nat": "".join(rng.choice(letters, size=L, p=pnat)),
                }
                for nm, seq in cands.items():
                    aa_m = np.array([AA_INDEX[ONE[c]] for c in seq])
                    am_m = rc.restype_atom37_mask[aa_m].astype(bool)
                    Z, amz, aaz = SAP.faspr_with_seq(
                        Xh[i], am_m, aa_m, seq,
                        f"nl_{nm}_{protein}_{rep}")
                    if Z is None:
                        fails += 1
                        continue
                    r = B4.row_for(Z, amz, aaz, nm, protein, "faspr",
                                   cut, geom, sapref)
                    if r:
                        r["rep"] = rep
                        rows.append(r)
        print(f"  seed {seed}: {len(rows)} rows", flush=True)

    df = pd.DataFrame(rows)
    df["armn"] = df.arm + "/" + df.refiner
    safe_parquet(df, out)
    print(f"\nwrote {out}: {len(df)} rows ({fails} FASPR failures)")
    return df


def report(df):
    ref = pd.read_parquet(RES / "a5_b4.parquet")
    cr = ref[ref.armn == "crystal/none"]
    af = ref[ref.armn == "afdb/none"]
    nat = {c: (cr[c].mean() + af[c].mean()) / 2
           for c in ("largest_patch_free", "surf_ratio_free",
                     "largest_patch", "surf_ratio", "hyd_frac", "sap_max")}

    print("\n" + "=" * 94)
    print("IS ProteinMPNN REQUIRED? Composition-matched nulls on the same "
          "high-noise parents")
    print("=" * 94)
    rows = [("comb_i0/faspr", "MPNN (the arm)", ref),
            ("high/faspr", "LD1 parent", ref),
            ("shuf_mpnn/faspr", "MPNN comp, SHUFFLED", df),
            ("shuf_ld1/faspr", "LD1 comp, shuffled", df),
            ("comp_nat/faspr", "natural comp, random", df)]
    print(f"\n{'arm':24s} {'n':>4s} {'hydFrac':>8s} {'patch_FREE':>11s} "
          f"{'surf_r_FREE':>12s} {'patch':>7s} {'surf_r':>7s} {'SAPmax':>7s} "
          f"{'H-bond':>8s}")
    for a, lab, src in rows:
        g = src[src.armn == a]
        if g.empty:
            continue
        print(f"{lab:24s} {len(g):4d} {g.hyd_frac.mean():8.4f} "
              f"{g.largest_patch_free.mean():11.2f} "
              f"{g.surf_ratio_free.mean():12.3f} "
              f"{g.largest_patch.mean():7.2f} {g.surf_ratio.mean():7.3f} "
              f"{g.sap_max.mean():7.3f} {g.hb_per_res.mean():8.4f}")
    print(f"{'crystal':24s} {len(cr):4d} {cr.hyd_frac.mean():8.4f} "
          f"{cr.largest_patch_free.mean():11.2f} "
          f"{cr.surf_ratio_free.mean():12.3f} {cr.largest_patch.mean():7.2f} "
          f"{cr.surf_ratio.mean():7.3f} {cr.sap_max.mean():7.3f} "
          f"{cr.hb_per_res.mean():8.4f}")
    print(f"{'AFDB':24s} {len(af):4d} {af.hyd_frac.mean():8.4f} "
          f"{af.largest_patch_free.mean():11.2f} "
          f"{af.surf_ratio_free.mean():12.3f} {af.largest_patch.mean():7.2f} "
          f"{af.surf_ratio.mean():7.3f} {af.sap_max.mean():7.3f} "
          f"{af.hb_per_res.mean():8.4f}")

    print("\n--- THE ANSWER: MPNN's placement vs its composition ---")
    A = ref[ref.armn == "comb_i0/faspr"]
    S = df[df.armn == "shuf_mpnn/faspr"]
    if not S.empty:
        for col, lab in (("largest_patch_free", "largest patch FREE"),
                         ("largest_patch", "largest patch SASA"),
                         ("sap_max", "SAP_max           "),
                         ("hb_per_res", "H-bonds           ")):
            r = np.random.default_rng(0)
            a_, s_ = A[col].to_numpy(float), S[col].to_numpy(float)
            bs = (a_[r.integers(0, len(a_), (4000, len(a_)))].mean(1)
                  - s_[r.integers(0, len(s_), (4000, len(s_)))].mean(1))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            sig = "" if lo <= 0 <= hi else "  SIGNIFICANT"
            print(f"    {lab} MPNN - shuffled = "
                  f"{a_.mean() - s_.mean():+7.3f} [{lo:+.3f}, {hi:+.3f}]{sig}")
        print(f"\n    composition is identical by construction: "
              f"hyd_frac {A.hyd_frac.mean():.4f} vs {S.hyd_frac.mean():.4f}")

    print("\n--- THE METRIC CALIBRATION, which the null exists to provide ---")
    print(f"    surf_ratio_free under RANDOM placement: "
          f"{df[df.armn == 'shuf_mpnn/faspr'].surf_ratio_free.mean():.3f}")
    print(f"    surf_ratio_free in NATURAL proteins:    {nat['surf_ratio_free']:.3f}")
    print("    Random placement drives surf_ratio_free ABOVE natural, because")
    print("    real proteins DEPLETE hydrophobics at exposed positions while a")
    print("    permutation has no preference at all. So surf_ratio_free is NOT")
    print("    'higher is better' -- it must be read as distance from natural,")
    print("    and a value above ~0.75 is overshooting, not improving.")
    print("\n    Distance from the natural mean (smaller is better):")
    print(f"    {'arm':24s} {'|surf_r_free - nat|':>20s} "
          f"{'|patch_free - nat|':>19s}")
    for a, lab, src in rows:
        g = src[src.armn == a]
        if g.empty:
            continue
        print(f"    {lab:24s} "
              f"{abs(g.surf_ratio_free.mean() - nat['surf_ratio_free']):20.3f} "
              f"{abs(g.largest_patch_free.mean() - nat['largest_patch_free']):19.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--cut", type=int, default=17)
    ap.add_argument("--out", default=str(RES / "a5_null.parquet"))
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    df = pd.read_parquet(out) if (a.report_only and out.exists()) else run(
        a.reps, a.cut, out)
    report(df)


if __name__ == "__main__":
    main()
