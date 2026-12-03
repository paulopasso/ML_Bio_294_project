#!/usr/bin/env python
"""Does the knob's CHEMISTRY GAIN survive conditioning on folding?  B0 vs B1.

WHY THIS IS A SEPARATE QUESTION. My exoneration (section 3.24) showed that the
design->refold *inflation* in exposed apolar area goes non-significant in both
arms once you keep only proteins that pass U1 and U2. That is a statement about
an ARTIFACT vanishing. It says nothing about whether the knob's advantage in
surface chemistry -- the project's entire thesis -- also vanishes. Those are
different claims and they can come apart: the artifact could be gone while the
gain persists, or both could be gone, or the gain could be an artifact of the
92.0% / 53.0% difference in who survives.

THE THREE POPULATIONS, and why all three are reported.

  (1) ALL REFOLDED.  Every protein with a prediction. This is the population
      the thesis would like to talk about, and it is the one that is biased:
      B0 keeps 92.0% of its arm and B1 keeps 53.0%, so a comparison here is
      contaminated by the two arms being filtered at different intensities.

  (2) USABLE ONLY (U1 and U2).  Only proteins that actually fold. This answers
      the coordinator's question literally -- "among proteins that actually
      fold" -- but it compares B1's top ~half against nearly all of B0. If
      surviving selection improves surface chemistry, this FAVOURS B1 for a
      reason that has nothing to do with the knob.

  (3) MATCHED SELECTION INTENSITY.  Each arm cut to its OWN top 53% by folding
      quality. Now both arms have been filtered to the same depth, so the
      selection advantage is removed by construction. This is the comparison I
      would defend. If the gain is real it should be visible here.

THE ANCHOR CANCELS IN THE ARM-VS-ARM CONTRAST, and this matters. The natural
anchor enters each arm's "deviation from natural" identically, so in the
difference (B1 - B0) it cancels exactly. The anchor's own uncertainty therefore
inflates the interval on "is this arm natural-like" but not on "is B1 better
than B0". Both are reported, and the second is the one that decides the thesis.

PER-SEED IS THE STANDING FORMAT (amendment 59d). A per-protein bootstrap cannot
see a seed-level component, and in this project seed noise has repeatedly been
2-3x the between-arm effect. Every headline number here therefore carries BOTH
a per-protein interval and a PAIRED SEED CLUSTER BOOTSTRAP, which resamples
seed labels (shared by the two arms) and then proteins within them. Where the
two intervals disagree, the seed interval is the honest one.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
NB = 4000
L_TARGET = 128.0
STAT = "apolar_pr"          # per-residue exposed apolar (C+S) area
B0, B1 = "B0_default", "highnoise_global_1.0"


def load():
    df = pd.read_parquet(RES / "a5_canonical.parquet")
    df = df[df.run == "allseeds"].copy()
    a2 = pd.read_parquet(RES / "a2_designability.parquet")
    a2 = a2[["arm", "seed", "index", "scTM_indexed", "plddt_mean",
             "U1", "U2"]].rename(columns={"index": "idx"})
    a2 = a2.drop_duplicates(["arm", "seed", "idx"])
    df = df.merge(a2, on=["arm", "seed", "idx"], how="left")
    df["usable"] = (df.scTM_indexed >= 0.8) & (df.plddt_mean >= 70)
    # quality rank WITHIN arm: the selection coordinate
    df["qrank"] = np.nan
    for arm, g in df.groupby("arm"):
        q = g[g.side == "refold"].drop_duplicates(["seed", "idx"])
        if q.empty:
            continue
        # rank on scTM first, pLDDT as the tiebreak; high = better
        key = q.scTM_indexed.rank(pct=True) * 2 + q.plddt_mean.rank(pct=True)
        rk = key.rank(pct=True)
        mp = {(s, i): v for s, i, v in zip(q.seed, q.idx, rk)}
        sel = df.arm == arm
        df.loc[sel, "qrank"] = [mp.get((s, i), np.nan) for s, i
                                in zip(df.loc[sel, "seed"], df.loc[sel, "idx"])]
    return df


def anchor_fit():
    a = pd.read_parquet(RES / "a4_anchor270.parquet")
    x = np.log(a.L.values.astype(float))
    y = np.log(a["per_res_C+S"].values.astype(float))
    s, i = np.polyfit(x, y, 1)
    return x, y, float(np.exp(i + s * np.log(L_TARGET)))


def dev_vs_natural(v, x, y, rng):
    """Deviation from the length-matched natural anchor, arm and anchor
    bootstrapped JOINTLY (crystals are experimental, so the anchor is
    resampled for its sampling error, not re-predicted)."""
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    na = len(x)
    bs = np.empty(NB)
    for b in range(NB):
        ia = rng.integers(0, na, na)
        s2, i2 = np.polyfit(x[ia], y[ia], 1)
        bs[b] = (v[rng.integers(0, len(v), len(v))].mean()
                 - np.exp(i2 + s2 * np.log(L_TARGET)))
    return float(np.mean(bs)), *np.percentile(bs, [2.5, 97.5])


def seed_cluster_diff(ga, gb, rng, nb=NB):
    """PAIRED seed cluster bootstrap of mean(B1) - mean(B0).

    Seed labels are shared by the two arms (same generation seed, different
    draws), so resampling the LABEL and taking both arms' proteins at that
    label removes the shared seed-level component instead of pretending it is
    not there. Seeds present in only one arm are dropped so the pairing is
    real."""
    sa = {s: g[STAT].to_numpy(float) for s, g in ga.groupby("seed")}
    sb = {s: g[STAT].to_numpy(float) for s, g in gb.groupby("seed")}
    sa = {s: v[~np.isnan(v)] for s, v in sa.items() if len(v[~np.isnan(v)])}
    sb = {s: v[~np.isnan(v)] for s, v in sb.items() if len(v[~np.isnan(v)])}
    common = sorted(set(sa) & set(sb))
    if len(common) < 3:
        return np.nan, np.nan, np.nan, common
    out = np.empty(nb)
    for b in range(nb):
        pick = [common[k] for k in rng.integers(0, len(common), len(common))]
        A = np.concatenate([sa[s][rng.integers(0, len(sa[s]), len(sa[s]))]
                            for s in pick])
        B = np.concatenate([sb[s][rng.integers(0, len(sb[s]), len(sb[s]))]
                            for s in pick])
        out[b] = B.mean() - A.mean()
    return float(np.mean(out)), *np.percentile(out, [2.5, 97.5]), common


def protein_diff(ga, gb, rng):
    a = ga[STAT].to_numpy(float); a = a[~np.isnan(a)]
    b = gb[STAT].to_numpy(float); b = b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return (np.nan,) * 3
    bs = (b[rng.integers(0, len(b), (NB, len(b)))].mean(1)
          - a[rng.integers(0, len(a), (NB, len(a)))].mean(1))
    return float(np.mean(bs)), *np.percentile(bs, [2.5, 97.5])


def verdict(lo, hi):
    if np.isnan(lo):
        return "n/a"
    return "SIG" if not (lo <= 0 <= hi) else "ns "


def pop_masks(df):
    """The four populations, as index sets on the folded rows.

    The last two matter because rank-matching and quality-matching answer
    DIFFERENT questions and neither alone is enough. Cutting each arm to its
    own top 53% equalises how hard each arm was filtered, but B0's top half is
    absolutely better folded than B1's, so a quality effect could still drive
    the contrast. Restricting both arms to the band of folding quality they
    actually share equalises absolute quality instead, at the cost of throwing
    away B0's best proteins. If the gain is real it should appear under both.
    """
    f = df[df.side == "refold"]
    q53 = 1.0 - 0.53
    return {
        "all refolded": f.index,
        "usable only (U1&U2)": f.index[f.usable.fillna(False)],
        "matched top 53% by quality": f.index[f.qrank >= q53],
    }


def quality_matched(df, rng):
    """1-to-1 nearest-neighbour matching of B1 proteins to B0 proteins on
    FOLDING QUALITY, without replacement, with a caliper.

    Rank-matching each arm to its own top 53% equalises how hard the two arms
    were filtered, but not absolute quality: B0's top half folds better than
    B1's. This equalises absolute quality instead. Matching on (scTM, pLDDT)
    standardised over the pooled usable set, greedily in ascending distance,
    caliper 0.5 sd, no reuse. My first attempt defined common support as the
    overlap of the two arms' min-max ranges, which collapsed to three proteins
    on a thin sample -- min and max are the two least stable statistics
    available, and I should not have reached for them.

    Returns matched pairs, so the contrast is PAIRED on quality.
    """
    f = df[df.side == "refold"]
    u = f[f.usable.fillna(False) & f.arm.isin([B0, B1])]
    u = u.dropna(subset=["scTM_indexed", "plddt_mean", STAT])
    if u.empty:
        return None
    mu = u[["scTM_indexed", "plddt_mean"]].mean()
    sd = u[["scTM_indexed", "plddt_mean"]].std(ddof=1).replace(0, 1)
    def z(g):
        return ((g[["scTM_indexed", "plddt_mean"]] - mu) / sd).to_numpy(float)
    A, Bv = u[u.arm == B0], u[u.arm == B1]
    if len(A) < 3 or len(Bv) < 3:
        return None
    za, zb = z(A), z(Bv)
    D = np.linalg.norm(zb[:, None, :] - za[None, :, :], axis=-1)
    order = np.dstack(np.unravel_index(np.argsort(D.ravel()), D.shape))[0]
    ub, ua, pairs = set(), set(), []
    for ib, ia in order:
        if D[ib, ia] > 0.5:
            break
        if ib in ub or ia in ua:
            continue
        ub.add(ib); ua.add(ia)
        pairs.append((ia, ib))
    if len(pairs) < 3:
        return None
    ai = [p[0] for p in pairs]; bi = [p[1] for p in pairs]
    ra, rb = A.iloc[ai], Bv.iloc[bi]
    d = rb[STAT].to_numpy(float) - ra[STAT].to_numpy(float)
    bs = d[rng.integers(0, len(d), (NB, len(d)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(n=len(pairs), ra=ra, rb=rb, d=d, mean=float(d.mean()),
                lo=float(lo), hi=float(hi),
                bal=(float(ra.scTM_indexed.mean()), float(rb.scTM_indexed.mean()),
                     float(ra.plddt_mean.mean()), float(rb.plddt_mean.mean())),
                maxdist=float(max(D[ib, ia] for ia, ib in pairs)))


def main():
    rng = np.random.default_rng(0)
    df = load()
    x, y, anch = anchor_fit()
    f = df[df.side == "refold"]

    print("=" * 100)
    print("DOES THE CHEMISTRY GAIN SURVIVE CONDITIONING ON FOLDING?  "
          "FOLDED STRUCTURES, FULL n")
    print("=" * 100)
    print(f"\nstatistic: {STAT} = per-residue exposed apolar (C+S) area, "
          f"hpatch atom SASA")
    print(f"natural anchor: log-log fit on {len(x)} crystals at "
          f"L={L_TARGET:.0f}  ->  {anch:.3f} A^2/residue")

    # ---- (c) the conditioning asymmetry, stated first because it governs ----
    print(f"\n{'=' * 100}\n(c) THE CONDITIONING ASYMMETRY -- stated before any "
          f"comparison, because it governs all of them\n{'=' * 100}")
    print(f"\n  {'arm':24s} {'refolded':>9s} {'usable':>7s} {'rate':>7s} "
          f"{'what survival means'}")
    for arm in (B0, B1):
        g = f[f.arm == arm]
        if g.empty:
            continue
        u = g.usable.fillna(False)
        note = ("nearly all of the arm" if u.mean() > 0.85
                else ("the top ~half of the arm" if u.mean() < 0.65 else ""))
        print(f"  {arm:24s} {len(g):9d} {int(u.sum()):7d} "
              f"{100 * u.mean():6.1f}%   {note}")
    print("\n  The two arms are NOT filtered at the same intensity. Comparing")
    print("  usable-to-usable compares B1's best half against essentially all")
    print("  of B0. Population (3) exists to remove exactly that.")

    # ---- (a) anchored position of each arm, in all three populations ----
    print(f"\n{'=' * 100}\n(a) ANCHORED COMPARISON, FOLDED COORDINATES\n"
          f"{'=' * 100}")
    masks = pop_masks(df)
    for pop, ix in masks.items():
        sub = df.loc[ix]
        print(f"\n  --- population: {pop} ---")
        print(f"  {'arm':24s} {'n':>3s} {'per-res apolar':>14s} "
              f"{'deviation from natural':>30s}")
        for arm in (B0, B1):
            g = sub[sub.arm == arm]
            v = g[STAT].to_numpy(float); v = v[~np.isnan(v)]
            if len(v) < 2:
                continue
            m, lo, hi = dev_vs_natural(v, x, y, rng)
            tag = ("BELOW natural" if hi < 0 else
                   ("ABOVE natural" if lo > 0 else "indistinguishable"))
            print(f"  {arm:24s} {len(v):3d} {v.mean():14.3f} "
                  f"{m:+9.3f} [{lo:+.3f}, {hi:+.3f}]  {tag}")

    # ---- the contrast that decides it ----
    print(f"\n{'=' * 100}\nTHE COMPARISON THAT MATTERS: B1 - B0 on folded "
          f"structures\n{'=' * 100}")
    print("\n  The natural anchor cancels exactly in this difference, so these")
    print("  intervals are free of the anchor's sampling error. A POSITIVE")
    print("  value means B1 carries MORE exposed apolar area than B0; the")
    print("  thesis needs B1 to sit CLOSER to natural, and since both arms sit")
    print("  BELOW the natural anchor, closer means POSITIVE.\n")
    print(f"  {'population':30s} {'nB0':>4s} {'nB1':>4s} "
          f"{'per-protein bootstrap':>28s}  {'paired seed bootstrap':>28s}")
    for pop, ix in masks.items():
        sub = df.loc[ix]
        ga, gb = sub[sub.arm == B0], sub[sub.arm == B1]
        if ga.empty or gb.empty:
            continue
        m1, l1, h1 = protein_diff(ga, gb, rng)
        m2, l2, h2, common = seed_cluster_diff(ga, gb, rng)
        print(f"  {pop:30s} {len(ga):4d} {len(gb):4d} "
              f"{m1:+8.3f} [{l1:+.3f},{h1:+.3f}] {verdict(l1, h1)}  "
              f"{m2:+8.3f} [{l2:+.3f},{h2:+.3f}] {verdict(l2, h2)}"
              + (f"   seeds {len(common)}" if common else ""))

    # ---- (b) per seed, standing format ----
    print(f"\n{'=' * 100}\n(b) PER SEED -- standing format, not on request "
          f"(amendment 59d)\n{'=' * 100}")
    for pop, ix in masks.items():
        sub = df.loc[ix]
        print(f"\n  --- {pop} ---")
        print(f"  {'seed':>5s} | {'B0: n':>6s} {'mean':>8s} | "
              f"{'B1: n':>6s} {'mean':>8s} | {'B1-B0':>8s}  sign")
        seeds = sorted(set(sub[sub.arm.isin([B0, B1])].seed))
        signs = []
        for s in seeds:
            a = sub[(sub.arm == B0) & (sub.seed == s)][STAT].to_numpy(float)
            b = sub[(sub.arm == B1) & (sub.seed == s)][STAT].to_numpy(float)
            a, b = a[~np.isnan(a)], b[~np.isnan(b)]
            sa = f"{a.mean():8.3f}" if len(a) else f"{'-':>8s}"
            sb = f"{b.mean():8.3f}" if len(b) else f"{'-':>8s}"
            if len(a) and len(b):
                d = b.mean() - a.mean()
                signs.append(d)
                sd, mk = f"{d:+8.3f}", ("+" if d > 0 else "-")
            else:
                sd, mk = f"{'-':>8s}", " "
            print(f"  {s:5d} | {len(a):6d} {sa} | {len(b):6d} {sb} | "
                  f"{sd}  {mk}")
        if signs:
            pos = sum(1 for d in signs if d > 0)
            sp = np.std(signs, ddof=1) if len(signs) > 1 else np.nan
            print(f"  {'':5s}   per-seed differences: {pos}/{len(signs)} "
                  f"positive, sd across seeds {sp:.3f}, "
                  f"mean {np.mean(signs):+.3f}")
            print(f"  {'':5s}   spread of the per-seed B0 means: "
                  f"{np.nanstd([sub[(sub.arm == B0) & (sub.seed == s)][STAT].mean() for s in seeds], ddof=1):.3f}"
                  f"   B1 means: "
                  f"{np.nanstd([sub[(sub.arm == B1) & (sub.seed == s)][STAT].mean() for s in seeds], ddof=1):.3f}")

    # ---- quality-matched pairs: the other way to handle conditioning ----
    print(f"\n{'=' * 100}\nQUALITY-MATCHED PAIRS: equalising absolute folding "
          f"quality, not selection depth\n{'=' * 100}")
    qm = quality_matched(df, rng)
    if qm is None:
        print("\n  too few usable proteins in one arm to match")
    else:
        sa, sb, pa, pb = qm["bal"]
        print(f"\n  {qm['n']} matched pairs, caliper 0.5 sd "
              f"(largest distance used {qm['maxdist']:.3f} sd)")
        print(f"  balance after matching:  scTM  B0 {sa:.3f} / B1 {sb:.3f}"
              f"      pLDDT  B0 {pa:.1f} / B1 {pb:.1f}")
        print(f"  paired B1-B0 in {STAT}: {qm['mean']:+.3f} "
              f"[{qm['lo']:+.3f}, {qm['hi']:+.3f}]  "
              f"{verdict(qm['lo'], qm['hi'])}")
        print("\n  This is the contrast with absolute folding quality held")
        print("  level. If the gain is an artifact of B1's survivors simply")
        print("  being better-folded proteins, it should be absent here.")

    # ---- MY OWN ADMISSIBILITY RULE, APPLIED TO MY OWN POSITIVE RESULT ----
    print(f"\n{'=' * 100}\nADMISSIBILITY: does the gain move TOWARD natural, "
          f"or PAST it toward the permuted null?\n{'=' * 100}")
    print("\n  Amendment 24: on every exposed-hydrophobic metric a randomly")
    print("  permuted sequence scores HIGHER than a crystal, so 'more' is not")
    print("  'better' and a metric that overshoots the natural value is moving")
    print("  toward a non-folding object. This rule killed the headline once.")
    print("  It has to be applied to a positive result too, or it is not a")
    print("  rule. Reference is CRYSTAL, not AFDB: AFDB sits between crystal")
    print("  and null on every one of these, which is itself the inflation.\n")
    b4 = pd.read_parquet(RES / "a5_b4.parquet")
    nul = pd.read_parquet(RES / "a5_null.parquet")
    cry = b4[b4.arm == "crystal"]
    nn = nul[nul.arm.isin(["shuf_mpnn", "shuf_ld1"])]
    f2 = df[df.side == "refold"]
    uu = f2[f2.usable.fillna(False)]
    mets = ["apolar_pr", "hpatch_sc_frac", "wsurf_ratio", "wexp_per_res",
            "largest_patch_h6", "sap_max"]
    print(f"  {'metric':20s} {'B0':>8s} {'B1':>8s} {'natural':>8s} "
          f"{'null':>8s}   {'verdict'}")
    for m in mets:
        if m not in uu:
            continue
        v0 = uu[uu.arm == B0][m].mean()
        v1 = uu[uu.arm == B1][m].mean()
        nat = (anch if m == "apolar_pr"
               else (cry[m].mean() if m in cry else np.nan))
        nu = nn[m].mean() if m in nn else np.nan
        if np.isnan(nat):
            print(f"  {m:20s} {v0:8.3f} {v1:8.3f} {'-':>8s} {'-':>8s}   "
                  f"no natural reference")
            continue
        # DIRECTION IS ASSERTED, NOT INFERRED. Every one of these metrics
        # measures exposed hydrophobic surface, and amendment 24 established
        # that the permuted null scores ABOVE natural on all of them. My first
        # version inferred the direction from the null value, which is NaN for
        # apolar_pr (the nulls were scored before that column existed) -- and a
        # NaN comparison silently took the wrong branch and reported my
        # strongest metric as inadmissible. Asserting the direction removes a
        # whole class of that error.
        gap = (nu - nat) if not np.isnan(nu) else np.nan
        over = v1 - nat                      # >0 means past natural
        frac = (v1 - v0) / (nat - v0) if nat != v0 else np.nan
        if over <= 0:
            verd = (f"toward natural, stops short "
                    f"({100 * frac:.0f}% of the gap closed)")
        elif not np.isnan(gap) and over < 0.10 * gap:
            verd = (f"lands ON natural (overshoot {over:+.3f} = "
                    f"{100 * over / gap:.0f}% of the natural-to-null gap)")
        else:
            verd = (f"OVERSHOOTS natural toward the null by {over:+.3f}"
                    + (f" = {100 * over / gap:.0f}% of the gap"
                       if not np.isnan(gap) else "")
                    + " -- inadmissible as a gain")
        nus = f"{nu:8.3f}" if not np.isnan(nu) else f"{'-':>8s}"
        print(f"  {m:20s} {v0:8.3f} {v1:8.3f} {nat:8.3f} {nus}   {verd}")
    print("\n  U5 (SAP_max in [0.143, 1.433]) pass rate, usable-only:")
    for arm in (B0, B1):
        g = uu[uu.arm == arm]
        if g.empty or "sap_max" not in g:
            continue
        ok = g.sap_max.between(0.143, 1.433)
        print(f"    {arm:24s} {int(ok.sum()):3d}/{len(g):3d} = "
              f"{100 * ok.mean():5.1f}%")

    # ---- generated vs folded, for continuity with the frozen numbers ----
    print(f"\n{'=' * 100}\nFOR CONTINUITY: the same arms as GENERATED, "
          f"unconditioned\n{'=' * 100}")
    print(f"  {'arm':24s} {'side':10s} {'n':>3s} {'mean':>8s} "
          f"{'deviation from natural':>30s}")
    for arm in (B0, B1):
        for side, nm in (("design", "GENERATED"), ("refold", "FOLDED")):
            v = df[(df.arm == arm) & (df.side == side)][STAT].to_numpy(float)
            v = v[~np.isnan(v)]
            if len(v) < 2:
                continue
            m, lo, hi = dev_vs_natural(v, x, y, rng)
            tag = ("BELOW natural" if hi < 0 else
                   ("ABOVE natural" if lo > 0 else "indistinguishable"))
            print(f"  {arm:24s} {nm:10s} {len(v):3d} {v.mean():8.3f} "
                  f"{m:+9.3f} [{lo:+.3f}, {hi:+.3f}]  {tag}")
    print("=" * 100)


if __name__ == "__main__":
    main()
