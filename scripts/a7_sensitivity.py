#!/usr/bin/env python
"""Agent 7 -- SENSITIVITY ANALYSIS for the frozen joint metric a7-1.0.

The brief requires robustness to "reasonable threshold, weighting and
normalisation changes" with an explicit sensitivity analysis. Amendment 25 is
why: a pre-registered, physically-motivated metric produced a confident result
that dissolved once the hydrophobic alphabet was varied, and the project's
separation reached p < 0.05 only at k >= 8 while the pre-registered k = 6 gave
7/30 vs 7/30 at p = 1.000.

So this does not ask "is the metric stable". It asks the only question that
matters: **DOES THE RANKING OF THE ARMS CHANGE?** A metric whose ranking
survives is usable; one whose ranking flips is not a metric, and saying so is
the deliverable.

Five families are varied, independently and then jointly:

  A  HYDROPHOBIC ALPHABET   HYD9 (frozen), HYD6, HYD7, weighted patch,
                            weighted exposed mass, enrichment ratio.
                            THE SHARPEST TEST -- this is what killed
                            amendment 25's result.
  B  Rg-ADJUSTMENT SLOPE    5.89 (frozen), 5.67, 6.12, 4.56, 7.84 (the ends
                            of Agent 6's CI), 9.65 (my own refit), and 0.0
                            (no adjustment at all).
  C  NATURAL QUANTILES      5/95 (frozen), 1/99, 0.5/99.5, 10/90, 25/75.
  D  WINDOW SOFTNESS        0.25 (frozen), 0.10, 0.50, 1.00, and hard
                            indicators (soft -> 0).
  E  COMBINATION RULE       geometric mean (frozen), arithmetic mean, minimum,
                            and a weighted geometric mean with each term's
                            weight doubled in turn.
  F  DUPLICATE-COLLAPSE     the TM/identity cut swept 0.70 .. 0.99, reported
                            as a CURVE rather than a point, per Agent 1 (
                            Proteina Table 13 shows rank order flipping
                            across this sweep).

Usage:
    a7_sensitivity.py
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
RES = HERE.parent / "results"

import a7_metric as M                                        # noqa: E402

# the arms whose ORDER is the thing we care about
RANKED = ["afdb", "crystal", "comb_i0", "comb_i1", "b4_i0", "b4_i1",
          "high", "b0"]
# adversaries that must stay BELOW every real arm
MUST_LOSE = ["split5", "split10", "split20", "split40", "agg_L", "agg_F",
             "scram_adv", "scram_rand", "natscram", "a4_proj_at",
             "a4_proj_at_late", "dup0", "dup0.05", "dup2"]
REAL = ["comb_i0", "comb_i1", "b4_i0", "b4_i1", "high", "b0"]


def kendall(a, b):
    """Kendall tau between two rankings given as dicts arm -> score."""
    ks = [k for k in a if k in b and np.isfinite(a[k]) and np.isfinite(b[k])]
    n, con, dis = len(ks), 0, 0
    for i, j in itertools.combinations(range(n), 2):
        s = np.sign(a[ks[i]] - a[ks[j]]) * np.sign(b[ks[i]] - b[ks[j]])
        if s > 0:
            con += 1
        elif s < 0:
            dis += 1
    return (con - dis) / max(con + dis, 1)


def build_rows():
    """The per-protein table, plus the alternative chemistry statistics."""
    sc = pd.read_parquet(RES / "a7_scores.parquet")
    alpha = pd.read_parquet(RES / "a7_alphabet.parquet")
    # join the alphabet variants onto the real arms by (arm, seed, index)
    import re
    pr = re.compile(r"_s(\d+)_(\d+)$")
    sd, ix = [], []
    for p in sc.protein.astype(str):
        m = pr.search(p)
        sd.append(int(m.group(1)) if m else -1)
        ix.append(int(m.group(2)) if m else -1)
    sc = sc.assign(seed=sd, index=ix)
    acols = ["patch_HYD6", "patch_HYD7", "wpatch_0p2", "wexp_mass",
             "sr_HYD9", "sr_HYD6", "wsurf_ratio"]
    a = alpha.rename(columns={"arm": "group"})[
        ["group", "seed", "index"] + acols]
    return sc.merge(a, on=["group", "seed", "index"], how="left")


def score_variant(rows, F, stat="largest_patch_free", beta=None, soft=None,
                  combine="gmean", weight=None, nat_q=None):
    """Recompute JQD under one variant and return arm -> population score."""
    G = json.loads(json.dumps(F))
    if soft is not None:
        G["soft"] = soft
    if beta is not None:
        G["rg_adjust"] = dict(G["rg_adjust"])
        G["rg_adjust"]["beta"] = beta
    d = rows.copy()

    # --- the chemistry statistic, re-calibrated ON NATURALS ONLY -----------
    if stat != "largest_patch_free":
        d["largest_patch_free"] = pd.to_numeric(d[stat], errors="coerce")
    nat = d[d.kind.astype(str).isin(["natural_reference"])]
    b = G["rg_adjust"]["beta"]
    s = nat[["largest_patch_free", "rg"]].dropna()
    if len(s) < 5:
        return {}
    ic = float(s.largest_patch_free.mean() - b * s.rg.mean())
    G["rg_adjust"]["intercept"] = ic
    r = (nat.largest_patch_free - (ic + b * nat.rg)).astype(float).dropna()
    lo_q, hi_q = nat_q or G["nat_q"]
    G["diversity_resid_window"] = [float(np.percentile(r, lo_q)),
                                   float(np.percentile(r, hi_q))]
    G["diversity_resid_median"] = float(np.median(r))
    if nat_q:
        G["hbond_window"] = [float(np.nanpercentile(nat.hb_per_res, lo_q)),
                             float(np.nanpercentile(nat.hb_per_res, hi_q))]

    d = M.per_protein(d, G)

    if combine != "gmean" or weight:
        T = np.vstack([np.asarray(d[c], float)
                       for c in ("t_Q", "t_V", "t_D", "t_A", "t_P")])
        TN = np.vstack([np.asarray(d[c], float)
                        for c in ("t_V", "t_D", "t_A", "t_P")])
        w = np.array(weight or [1.0] * 5, float)[:, None]
        wn = np.array((weight or [1, 1, 1, 1, 1])[1:], float)[:, None]
        if combine == "mean":
            d["JQD"] = np.nansum(T * w, 0) / np.nansum(
                np.isfinite(T) * w, 0)
            d["JQD_noQ"] = np.nansum(TN * wn, 0) / np.nansum(
                np.isfinite(TN) * wn, 0)
        elif combine == "min":
            d["JQD"] = np.nanmin(T, 0)
            d["JQD_noQ"] = np.nanmin(TN, 0)
        else:                                   # weighted geometric mean
            ok = np.isfinite(T)
            lg = np.where(ok, np.log(np.clip(T, 1e-12, None)), 0.0)
            d["JQD"] = np.exp((lg * w).sum(0) / np.maximum((ok * w).sum(0), 1e-9))
            okn = np.isfinite(TN)
            lgn = np.where(okn, np.log(np.clip(TN, 1e-12, None)), 0.0)
            d["JQD_noQ"] = np.exp((lgn * wn).sum(0)
                                  / np.maximum((okn * wn).sum(0), 1e-9))

    # populations with no refold are scored on the 4-term version; mixing a
    # 5-term and a 4-term score in one ranking is the comparability error the
    # protocol's metric_kind column exists to prevent
    use = np.where(d.scTM_indexed.notna(), d.JQD, d.JQD_noQ)
    d = d.assign(_s=use)
    return {g: float(np.nanmean(v._s)) for g, v in d.groupby("group")}


def main():
    F = M.load_frozen()
    rows = build_rows()
    base = score_variant(rows, F)
    out = []

    def record(family, label, sc):
        if not sc:
            return
        real = {k: sc.get(k, np.nan) for k in REAL}
        nat_ok = (sc.get("crystal", -9) > max(
            [sc.get(k, -9) for k in REAL if k != "x"] or [-9]))
        worst_real = min(v for v in real.values() if np.isfinite(v))
        viol = [k for k in MUST_LOSE
                if np.isfinite(sc.get(k, np.nan))
                and sc[k] >= worst_real]
        best = max(real, key=lambda k: real[k] if np.isfinite(real[k]) else -9)
        out.append(dict(
            family=family, variant=label,
            tau_vs_frozen=kendall({k: base.get(k, np.nan) for k in RANKED},
                                  {k: sc.get(k, np.nan) for k in RANKED}),
            best_real_arm=best,
            comb_minus_b4=real["comb_i0"] - real["b4_i0"],
            crystal_above_all_real=bool(nat_ok),
            n_adversaries_beating_a_real_arm=len(viol),
            adversaries_that_win=",".join(viol[:6]),
            **{f"s_{k}": round(sc.get(k, np.nan), 4) for k in RANKED}))

    record("frozen", "a7-1.0 AS FROZEN", base)

    # A -- the hydrophobic alphabet. The test that matters most.
    for stat in ("patch_HYD6", "patch_HYD7", "wpatch_0p2", "wexp_mass",
                 "sr_HYD9", "sr_HYD6", "wsurf_ratio"):
        record("A_alphabet", stat, score_variant(rows, F, stat=stat))

    # B -- the Rg slope
    for b in (0.0, 4.56, 5.67, 6.12, 7.84, 9.65):
        record("B_rg_slope", f"beta={b}", score_variant(rows, F, beta=b))

    # C -- natural quantiles
    for q in ((1, 99), (0.5, 99.5), (10, 90), (25, 75)):
        record("C_nat_quantile", f"{q[0]}/{q[1]}",
               score_variant(rows, F, nat_q=list(q)))

    # D -- window softness
    for s in (0.0001, 0.10, 0.50, 1.00):
        record("D_softness", f"soft={s}", score_variant(rows, F, soft=s))

    # E -- the combination rule
    record("E_combine", "arithmetic mean", score_variant(rows, F,
                                                         combine="mean"))
    record("E_combine", "minimum", score_variant(rows, F, combine="min"))
    for i, nm in enumerate(("Q", "V", "D", "A", "P")):
        w = [1.0] * 5
        w[i] = 2.0
        record("E_combine", f"wgmean 2x {nm}",
               score_variant(rows, F, combine="wgmean", weight=w))

    s = pd.DataFrame(out)
    s.to_parquet(RES / "a7_sensitivity.parquet", index=False)
    pd.set_option("display.width", 260)
    cols = ["family", "variant", "tau_vs_frozen", "best_real_arm",
            "comb_minus_b4", "crystal_above_all_real",
            "n_adversaries_beating_a_real_arm", "adversaries_that_win",
            "s_crystal", "s_comb_i0", "s_b4_i0", "s_high", "s_b0"]
    print("=== SENSITIVITY: DOES THE RANKING SURVIVE? ===")
    print(s[cols].to_string(index=False,
                            float_format=lambda v: f"{v:+.3f}"))

    print("\n=== VERDICT ===")
    tau = s[s.family != "frozen"].tau_vs_frozen
    print(f"  Kendall tau vs frozen over {len(RANKED)} ranked populations:")
    print(f"    min {tau.min():+.3f}  median {tau.median():+.3f}  "
          f"max {tau.max():+.3f}  ({len(tau)} variants)")
    flip = s[(s.family != "frozen")
             & (np.sign(s.comb_minus_b4) != np.sign(
                 s.loc[s.family == "frozen", "comb_minus_b4"].iloc[0]))]
    print(f"  variants where the combination-vs-B4 SIGN FLIPS: "
          f"{len(flip)}/{len(s) - 1}")
    if len(flip):
        for _, r in flip.iterrows():
            print(f"    {r.family}/{r.variant}: {r.comb_minus_b4:+.4f}")
    bad = s[s.n_adversaries_beating_a_real_arm > 0]
    print(f"  variants where an ADVERSARY beats a real arm: "
          f"{len(bad)}/{len(s)}")
    for _, r in bad.iterrows():
        print(f"    {r.family}/{r.variant}: {r.adversaries_that_win}")
    nn = s[~s.crystal_above_all_real]
    print(f"  variants where CRYSTALS do not outrank every real arm: "
          f"{len(nn)}/{len(s)}")

    # F -- the duplicate-collapse curve
    print("\n=== F: DUPLICATE-COLLAPSE AS A CURVE, NOT A POINT ===")
    print("  (Agent 1: Proteina Table 13 shows rank order flipping across "
          "this sweep)")
    sc = pd.read_parquet(RES / "a7_scores.parquet")
    ca, seq = M._structures_and_seqs()
    _as = pd.read_parquet(RES / "a7_adv_seqs.parquet")
    advseq = {(str(r.arm), int(r.seed), int(r["index"])): str(r.seq)
              for _, r in _as.iterrows()}
    import re
    pr = re.compile(r"_s(\d+)_(\d+)$")
    print(f"  {'arm':12s} " + "  ".join(f"c={c:.2f}" for c in
                                        (0.70, 0.80, 0.90, 0.95, 0.99)))
    for g in ("b0", "b4_i0", "comb_i0", "dup0", "dup0.05", "dup0.25", "dup2"):
        d = sc[sc.group == g].reset_index(drop=True)
        keys = []
        for p in d.protein.astype(str):
            m = pr.search(p)
            keys.append((g, int(m.group(1)), int(m.group(2))) if m else None)
        if not (all(keys) and all(k in ca for k in keys)):
            continue
        tm = M.pairwise_tm([ca[k] for k in keys])
        idt = M.pairwise_identity([advseq.get(k, seq[k]) for k in keys])
        line = []
        for c in (0.70, 0.80, 0.90, 0.95, 0.99):
            agg = M.aggregate(d, tm=tm, ident=idt, tm_cut=c, id_cut=c)
            line.append(f"{agg['n_distinct']:2d}/{agg['n']:2d}")
        print(f"  {g:12s} " + "  ".join(f"{v:>7s}" for v in line))
    return s


if __name__ == "__main__":
    main()
