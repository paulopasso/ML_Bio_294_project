#!/usr/bin/env python
"""AGENT 4, control 1: is it ProteinMPNN specifically, or would ANY
resequencing of a high-noise backbone do?

The headline arm is "LD1 backbones at high latent noise, resequenced": MPNN
reaches identity-free largest patch 10.37 against crystal's 11.10 at scTM
0.965. That is only interesting if MPNN is doing the work. This script
replaces MPNN's sequence with composition-matched shuffles and re-scores.

Arms, all on the same high-noise parents, all FASPR-packed:

  mpnn        MPNN's own output                        (reference)
  rand_comp   MPNN's output permuted over ALL positions (same AA counts)
  rand_class  MPNN's output permuted WITHIN hydrophobic/polar class
  ld1         LD1's own sequence                       (unredesigned parent)

Pre-registered in AGENT-4-redesign.md section 2 before running. Two of the
predictions are deductions, not guesses:

  * the identity-free patch metric reads the hydrophobic/polar BINARY PATTERN
    and the backbone and nothing else, so `rand_class` MUST score
    bit-identically to `mpnn` on it. The script asserts this, because a
    difference would be a bug.
  * a uniform shuffle makes hydrophobicity independent of burial, so
    surf_ratio_free has expectation exactly 1.0 -- overshooting crystal 0.695
    and AFDB 0.805.

    .venv/bin/python scripts/a4_resequence.py --n 10          # pilot, seed 0
    .venv/bin/python scripts/a4_resequence.py --all           # 30 proteins
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import a5_b4 as A5B4                                          # noqa: E402
import a5_refine as A5                                        # noqa: E402
import a5_sap as SAP                                          # noqa: E402
from a5_b4 import nbr_counts, patches_from, virtual_cb        # noqa: E402
from laprot.constants import AA3, THREE_TO_ONE                # noqa: E402

RES = HERE.parent / "results"
BANK = RES / "correction_samples.npz"
OUT = RES / "a4_resequence.parquet"

# ---- frozen configuration (AGENT-4-redesign.md section 0) ----------------
NBR_CUT = 17            # reproduces Agent 5's exposed_frac 0.577 on B0 n=30
LINK = 8.0              # CB-CB single linkage
HYD1 = set("AVLIMFWPC")  # the project's hydrophobic set, one-letter
KEYS = {0: "noise_global_1.0", 1: "noise_global_1.0_s1",
        2: "noise_global_1.0_s2"}
SEED = 0                # RNG for the shuffles; frozen


def seq_to_aa(seq):
    from openfold.np import residue_constants as rc
    return np.array([rc.restype_order.get(c, 20) for c in seq])


def hyd_mask(seq):
    return np.array([c in HYD1 for c in seq])


def shuffle_uniform(seq, rng):
    """Permute every position: same composition, placement independent of burial."""
    a = np.array(list(seq))
    rng.shuffle(a)
    return "".join(a)


def shuffle_within_class(seq, rng):
    """Permute inside each hydrophobic/polar group.

    Keeps BOTH the amino-acid counts and the per-position class, so the
    hydrophobic/polar binary pattern is untouched by construction.
    """
    a = np.array(list(seq))
    h = hyd_mask(seq)
    for sel in (h, ~h):
        idx = np.flatnonzero(sel)
        if len(idx) > 1:
            vals = a[idx].copy()
            rng.shuffle(vals)
            a[idx] = vals
    return "".join(a)


def free_metrics(X, seq):
    """The identity-free-burial patch metrics. Backbone burial, sequence labels."""
    Xf = np.asarray(X, dtype=np.float64)
    nb, cb = nbr_counts(Xf)
    hyd = hyd_mask(seq)
    exposed = nb <= NBR_CUT
    sel = hyd & exposed
    pf = patches_from(cb, sel, link=LINK)
    ks = {f"pf_ge{k}": int(sum(1 for v in pf if v >= k)) for k in range(3, 11)}
    return dict(
        largest_patch_free=pf[0] if pf else 0,
        n_patches_ge3_free=int(sum(1 for v in pf if v >= 3)),
        n_exposed_hyd_free=int(sel.sum()),
        patch_mean_free=float(np.mean(pf)) if pf else 0.0,
        nbr_exposed_frac=float(exposed.mean()),
        nbr_mean=float(nb.mean()),
        hyd_frac=float(hyd.mean()),
        surf_ratio_free=(float(hyd[exposed].mean() / hyd.mean())
                         if exposed.sum() >= 10 and hyd.mean() > 0 else np.nan),
        **ks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seeds", type=str, default="0")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--nshuf", type=int, default=3,
                    help="independent shuffles per protein, averaged")
    a = ap.parse_args()
    seeds = [0, 1, 2] if a.all else [int(x) for x in a.seeds.split(",")]

    mp = pd.read_parquet(RES / "a2_mpnn_seqs.parquet")
    mp = mp[(mp.arm == "mpnn_highnoise") & (mp.mpnn_i == 0)]
    z = np.load(BANK)
    sapref = SAP.load_ref()
    geom = np.load(RES / "sidechain_geometry.npy", allow_pickle=True).item()
    rows = []

    for seed in seeds:
        key = KEYS[seed]
        X_all, aa_all = z[f"{key}_X"], z[f"{key}_aa"]
        for i in range(min(a.n, len(X_all))):
            tag = f"mpnn_highnoise_s{seed}_{i:02d}"
            r = mp[mp.tag == tag]
            if not len(r):
                print(f"  !! no MPNN sequence for {tag}", flush=True)
                continue
            mseq = r.iloc[0].seq
            lseq = r.iloc[0].native_seq
            X = np.asarray(X_all[i], dtype=np.float64)
            aa0 = np.asarray(aa_all[i]).astype(int)
            am0 = np.zeros((X.shape[0], 37), dtype=bool)
            from laprot.constants import ATOM37_INDEX
            for at in ("N", "CA", "C", "O"):
                am0[:, ATOM37_INDEX[at]] = True

            rng = np.random.default_rng(1000 * seed + i + SEED)
            variants = [("mpnn", mseq, 0), ("ld1", lseq, 0)]
            for k in range(a.nshuf):
                variants.append((f"rand_comp", shuffle_uniform(mseq, rng), k))
                variants.append((f"rand_class", shuffle_within_class(mseq, rng), k))

            for arm, seq, rep in variants:
                base = dict(arm=arm, seed=seed, index=i, tag=tag, rep=rep,
                            L=len(seq), seq=seq,
                            identity_to_mpnn=float(np.mean(
                                [x == y for x, y in zip(seq, mseq)])),
                            identity_to_ld1=float(np.mean(
                                [x == y for x, y in zip(seq, lseq)])))
                base.update(free_metrics(X, seq))
                # pack the sequence onto the backbone; the helper asserts that
                # FASPR built exactly the sequence requested, which is the
                # guard against the B4 artifact (new identity, old side chains)
                Y, My, aay = SAP.faspr_with_seq(X, am0, aa0, seq,
                                                f"a4rs_{tag}_{arm}_{rep}")
                if Y is None:
                    base["packed"] = False
                    rows.append(base)
                    continue
                base["packed"] = True
                got = "".join(THREE_TO_ONE[AA3[int(x)]] for x in aay)
                assert got == seq, f"{tag}/{arm}: packed sequence mismatch"
                base.update(A5B4.gates(Y, My, aay))
                import audit_structural as AUD
                d = AUD.analyse(Y, My, aay, f"a4rs_{tag}_{arm}", geom)
                base.update(hb_per_res=float(d.n_hbond.mean()),
                            sb_per_res=float(d.n_saltbridge.mean()),
                            unsat_per_res=float(d.n_unsat_buried.mean()))
                base.update({k: v for k, v in
                             SAP.summarise(Y, My, aay, sapref,
                                           f"a4rs_{tag}_{arm}", (10.0,)).items()
                             if k.startswith("sap_")})
                # SASA-based metrics on the PACKED coordinates
                from diag_hydrophobic_patches import rsa_of
                names = np.array([AA3[int(x)] for x in aay], dtype=object)
                sasa, rsa = rsa_of(Y, My, aay, names)
                if sasa is not None:
                    hyd3 = np.isin(names, list(A5B4.HYD))
                    expo = rsa > 0.5
                    base.update(
                        mean_rsa=float(rsa.mean()),
                        exposed_hyd_sasa=float(sasa[hyd3 & (rsa >= 0.25)].sum()),
                        surf_ratio=(float(hyd3[expo].mean() / hyd3.mean())
                                    if expo.sum() >= 10 and hyd3.mean() > 0
                                    else np.nan))
                rows.append(base)
            print(f"  {tag} done ({len(rows)} rows)", flush=True)

    df = pd.DataFrame(rows)
    df.to_parquet(OUT, index=False)
    print(f"\nwrote {OUT}, {len(df)} rows\n")
    report(df)


def report(df):
    d = df[df.packed]
    # per-protein mean over shuffle replicates, then over proteins
    per = d.groupby(["arm", "tag"]).mean(numeric_only=True).reset_index()
    cols = ["largest_patch_free", "surf_ratio_free", "hyd_frac",
            "n_exposed_hyd_free", "patch_mean_free", "nbr_exposed_frac",
            "surf_ratio", "mean_rsa", "hb_per_res", "sb_per_res",
            "unsat_per_res", "sap_max_10.0", "clash", "identity_to_mpnn"]
    cols = [c for c in cols if c in per.columns]
    print("REFERENCES (Agent 5, identity-free, n=30): "
          "B0 3.967/0.379  B4 6.833/0.528  high-noise LD1 7.667/0.652  "
          "MPNN-on-high 10.37  crystal 11.100/0.695  AFDB 16.200/0.805")
    print("natural SAP_max range [0.143, 1.433]\n")
    g = per.groupby("arm")[cols].mean().round(4)
    print(g.to_string())
    print(f"\nn proteins per arm: "
          f"{per.groupby('arm').size().to_dict()}")

    # ---- C1a: the deductive check -----------------------------------------
    print("\n--- C1a (DEDUCTIVE): rand_class must be bit-identical to mpnn "
          "on the identity-free metrics ---")
    m = per[per.arm == "mpnn"].set_index("tag")
    c = per[per.arm == "rand_class"].set_index("tag")
    common = m.index.intersection(c.index)
    ok = True
    for col in ("largest_patch_free", "surf_ratio_free", "hyd_frac",
                "n_exposed_hyd_free"):
        if col not in m.columns:
            continue
        dmax = float(np.abs(m.loc[common, col] - c.loc[common, col]).max())
        flag = "IDENTICAL" if dmax < 1e-9 else f"DIFFERS by {dmax:.6g}"
        print(f"  {col:24s} max |mpnn - rand_class| = {dmax:.3e}  {flag}")
        ok &= dmax < 1e-9
    print(f"  => {'CONFIRMED as predicted' if ok else 'VIOLATED -- pipeline bug'}")

    # ---- C1b / C1c --------------------------------------------------------
    print("\n--- C1b/C1c: does a uniform shuffle overshoot NATURE? ---")
    rc_ = per[per.arm == "rand_comp"]
    if len(rc_):
        sr = rc_.surf_ratio_free.mean()
        lp = rc_.largest_patch_free.mean()
        print(f"  rand_comp surf_ratio_free      = {sr:.4f}   "
              f"(predicted ~1.000; crystal 0.695, AFDB 0.805)")
        print(f"  rand_comp largest_patch_free   = {lp:.3f}    "
              f"(predicted > crystal 11.100, probably > mpnn 10.37)")
        mp_lp = per[per.arm == 'mpnn'].largest_patch_free.mean()
        print(f"  mpnn      largest_patch_free   = {mp_lp:.3f}")
        print(f"  => C1b {'CONFIRMED' if sr > 0.9 else 'REFUTED'}; "
              f"C1c vs crystal {'CONFIRMED' if lp > 11.10 else 'REFUTED'}, "
              f"vs mpnn {'CONFIRMED' if lp > mp_lp else 'REFUTED'}")
        print(f"\n  |deviation from crystal 11.10| -- the summary C1c argues for:")
        for arm in ("ld1", "mpnn", "rand_comp", "rand_class"):
            v = per[per.arm == arm].largest_patch_free.mean()
            if np.isfinite(v):
                print(f"    {arm:11s} patch_free {v:7.3f}   "
                      f"|dev| {abs(v - 11.10):6.3f}")


if __name__ == "__main__":
    main()
