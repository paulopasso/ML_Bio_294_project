#!/usr/bin/env python
"""Agent 7 -- IS THE JOINT METRIC'S RANKING AN ARTIFACT OF THE HYDROPHOBIC
ALPHABET? The sharpest available test, and the one amendment 25 demands.

Amendment 25 is a metrology failure and it happened to a metric this project
designed: "a +3.10 gain in the headline metric corresponds to +0.32 strong
hydrophobic residues -- the metric moved, the physical quantity it proxies did
not." The cause is that the identity-free patch count has an identity-free
BURIAL (virtual CB from N/CA/C) but an identity-DEPENDENT SELECTION,
`sel_free = hyd & (nb <= nbr_cut)`. ProteinMPNN loads high-noise backbones
with 14.3% ALA against 9.5% on default and 7.8% in crystals, and ALA counts
for a full residue in a 9-member hand-picked set. Under a strict 6-member set
the project's gain of +3.100 becomes a loss of -0.167.

A metric whose ranking flips on the choice of hydrophobic alphabet is not a
metric. So this script asks, for every arm and every adversary, whether the
frozen metric's RANKING is stable across:

  HYD9   the project's hand-picked set, which includes ALA, PRO and CYS
  HYD6   Agent 6's strict set {VAL, LEU, ILE, MET, PHE, TRP}
  HYD7   HYD6 + TYR, since the measured scale calls TYR hydrophobic (0.760)
         even though the hand-picked set omits it
  W      Agent 5's WEIGHTED, selection-free exposed mass in Phe-equivalents
         (Black & Mould shifted so GLY = 0, rescaled so PHE = 1; ALA = 0.232).
         No residue set and no threshold, so it is alphabet-invariant BY
         CONSTRUCTION -- it is the replacement, not another variant.

Agent 6's honest complication is respected rather than ignored: crystals carry
22.8% ALA in their OWN largest patch, so simply deleting ALA is not obviously
right either. That is the argument for the weighted scale over any binary set,
and it is why the weighted quantity is the one carried forward.

Everything here is computed from BACKBONE COORDINATES AND A SEQUENCE only.
Virtual-CB burial reads N/CA/C, so it is invariant to repacking (Agent 5
verified bit-identical), which means no FASPR, no SASA and no refold is needed
and the whole sweep costs seconds. That is also why the random-permutation
null can be added here for free.

NULLS, matched to Agent 5's: `perm_mpnn` is a random permutation of
ProteinMPNN's OWN output sequence on the same backbone -- composition-matched
to the arm it attacks, which defeats any composition-based check. Agent 5
measures it at patch 16.42, above our method (10.37) and above deposited
crystals (11.10), passing U4 and U5 jointly 81.7% against crystals' 56.7%.
`perm_ld1` does the same to La-Proteina's own sequence.

Usage:
    a7_alphabet.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
RES = HERE.parent / "results"

import a5_b4 as B4                                           # noqa: E402
import a5_sap as SAP                                          # noqa: E402
from laprot.constants import AA3, AA_INDEX, THREE_TO_ONE      # noqa: E402

HYD9 = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "CYS"}
HYD6 = {"VAL", "LEU", "ILE", "MET", "PHE", "TRP"}
HYD7 = HYD6 | {"TYR"}
ALPHABETS = {"HYD9": HYD9, "HYD6": HYD6, "HYD7": HYD7}
W = {k: max(v, 0.0) / 0.5 for k, v in SAP.H.items()}
NBR_CUT, LINK = 17, 8.0
SEED = 20261203


def measure(X, names, nbr_cut=NBR_CUT):
    """Patch statistics under every alphabet plus the weighted replacement."""
    nb, cb = B4.nbr_counts(X)
    exp = nb <= nbr_cut
    out = {"nbr_exposed_frac": float(exp.mean()),
           "ala_frac": float((names == "ALA").mean())}
    for tag, S in ALPHABETS.items():
        hyd = np.isin(names, list(S))
        pf = B4.patches_from(cb, hyd & exp, LINK)
        out[f"patch_{tag}"] = pf[0] if pf else 0
        out[f"nexp_{tag}"] = int((hyd & exp).sum())
        out[f"sr_{tag}"] = (float(hyd[exp].mean() / hyd.mean())
                            if exp.sum() >= 10 and hyd.mean() > 0 else np.nan)
    w = np.array([W.get(n, 0.0) for n in names], float)
    out["wexp_mass"] = float(w[exp].sum())
    out["wexp_per_res"] = float(w[exp].sum() / max(len(names), 1))
    # the enrichment analogue. 1.0 == no discrimination, which is exactly
    # where the random-placement null sits; real proteins sit BELOW 1.
    out["wsurf_ratio"] = (float(w[exp].mean() / w.mean())
                          if exp.sum() >= 10 and w.mean() > 0 else np.nan)
    # weighted contiguity at Agent 5's inclusion floor
    idx = np.flatnonzero(exp & (w >= 0.20))
    best = 0.0
    if len(idx):
        import scipy.sparse as sp
        from scipy.sparse.csgraph import connected_components as cc
        d = np.linalg.norm(cb[idx][:, None] - cb[idx][None], axis=-1)
        n, lab = cc(sp.csr_matrix(d <= LINK), directed=False)
        for c in range(n):
            best = max(best, float(w[idx[lab == c]].sum()))
    out["wpatch_0p2"] = best
    return out


def seq_names(seq):
    one = {v: k for k, v in THREE_TO_ONE.items()}
    return np.array([one.get(c, "GLY") for c in seq], dtype=object)


def main():
    rng = np.random.default_rng(SEED)
    can = dict(np.load(RES / "correction_samples.npz", allow_pickle=True))
    mp = pd.read_parquet(RES / "a2_mpnn_seqs.parquet")
    keys = {"b0": ("baseline", "baseline_s1", "baseline_s2"),
            "high": ("noise_global_1.0", "noise_global_1.0_s1",
                     "noise_global_1.0_s2")}
    rows = []

    # --- the model's own sequences, and permutation nulls of them -----------
    for arm, ks in keys.items():
        for s, k in enumerate(ks):
            X = can[f"{k}_X"].astype(float)
            aa = np.clip(can[f"{k}_aa"], 0, 20)
            for i in range(len(aa)):
                nm = np.array([AA3[int(a)] for a in aa[i]], dtype=object)
                rows.append(dict(arm=arm, seed=s, index=i, src="model",
                                 **measure(X[i], nm)))
                rows.append(dict(arm=f"perm_ld1_{arm}", seed=s, index=i,
                                 src="null",
                                 **measure(X[i], rng.permutation(nm))))

    # --- ProteinMPNN's sequences on the same backbones, and their nulls ----
    for src, arm, par in (("B4_mpnn", "b4", "b0"),
                          ("mpnn_highnoise", "comb", "high")):
        ks = keys[par]
        banks = {s: (can[f"{k}_X"].astype(float),
                     np.clip(can[f"{k}_aa"], 0, 20))
                 for s, k in enumerate(ks)}
        for _, r in mp[mp.arm == src].iterrows():
            s, i, mi = int(r.seed), int(r["index"]), int(r.mpnn_i)
            X = banks[s][0][i]
            nm = seq_names(str(r.seq))
            rows.append(dict(arm=f"{arm}_i{mi}", seed=s, index=i, src="mpnn",
                             **measure(X, nm)))
            rows.append(dict(arm=f"perm_mpnn_{arm}_i{mi}", seed=s, index=i,
                             src="null", **measure(X, rng.permutation(nm))))

    # --- natural references, the calibration anchor ------------------------
    import a5_refine as A5
    for tag, (d, pl) in (("crystal", ("data/crystal", None)),
                         ("afdb", ("data/structures", 80.0))):
        for j, (stem, X, am, aa) in enumerate(
                A5.reference_structures(d, pl, 30)):
            nm = np.array([AA3[int(a)] for a in aa], dtype=object)
            rows.append(dict(arm=tag, seed=0, index=j, src="natural",
                             tag=stem, **measure(X, nm)))
            rows.append(dict(arm=f"perm_{tag}", seed=0, index=j, src="null",
                             tag=stem, **measure(X, rng.permutation(nm))))

    df = pd.DataFrame(rows)
    df.to_parquet(RES / "a7_alphabet.parquet", index=False)
    pd.set_option("display.width", 250)
    cols = ["patch_HYD9", "patch_HYD6", "patch_HYD7", "wpatch_0p2",
            "wexp_mass", "wsurf_ratio", "sr_HYD9", "sr_HYD6", "ala_frac"]
    g = df.groupby("arm")[cols].mean()
    print("=== MEANS BY ARM ===")
    print(g.round(3).to_string())

    print("\n=== THE RANKING TEST: does the order of the four real arms, the "
          "nulls and the naturals survive the alphabet choice? ===")
    order = ["afdb", "crystal", "comb_i0", "comb_i1", "b4_i0", "b4_i1",
             "high", "b0", "perm_mpnn_comb_i0", "perm_mpnn_b4_i0",
             "perm_ld1_b0", "perm_crystal", "perm_afdb"]
    sub = g.loc[[o for o in order if o in g.index]]
    for c in ("patch_HYD9", "patch_HYD6", "patch_HYD7", "wpatch_0p2",
              "wexp_mass", "wsurf_ratio"):
        rk = sub[c].rank(ascending=False).astype(int)
        print(f"  {c:14s} " + "  ".join(
            f"{a}:{rk[a]}" for a in sub.index))

    print("\n=== THE DECISIVE CONTRAST: combination vs B4, per alphabet ===")
    print("    (paired on the same 30 parents; the sign is what matters)")
    for c in ("patch_HYD9", "patch_HYD6", "patch_HYD7", "wpatch_0p2",
              "wexp_mass"):
        a = df[(df.arm == "comb_i0")].sort_values(["seed", "index"])[c].values
        b = df[(df.arm == "b4_i0")].sort_values(["seed", "index"])[c].values
        d = a - b
        bs = np.array([np.mean(rng.choice(d, len(d), True))
                       for _ in range(4000)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"  {c:14s} comb - b4 = {d.mean():+7.3f} "
              f"[{lo:+.3f}, {hi:+.3f}]"
              f"{'   SIGN FLIPS / CI TOUCHES 0' if lo <= 0 <= hi else ''}")

    print("\n=== THE NULL TEST: must the null score BELOW crystals? ===")
    for c in ("patch_HYD9", "patch_HYD6", "patch_HYD7", "wpatch_0p2",
              "wexp_mass", "wsurf_ratio"):
        cr = g.loc["crystal", c]
        for nullarm in ("perm_mpnn_comb_i0", "perm_mpnn_b4_i0",
                        "perm_ld1_b0", "perm_crystal"):
            if nullarm not in g.index:
                continue
            v = g.loc[nullarm, c]
            verdict = "ok" if v < cr else "NULL BEATS CRYSTALS"
            print(f"  {c:14s} {nullarm:20s} {v:8.3f} vs crystal "
                  f"{cr:7.3f}   {verdict}")
    return df


if __name__ == "__main__":
    main()
