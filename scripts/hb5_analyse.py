"""Stage 2 analysis: gain vs alignment, under both budgets, with the kappa
interaction that Amendment 1 pre-registered.

Primary metric: hit_strict (reached the target rotamer bin AND kept identity),
the same conjunction the existing runs lead with.

Uncertainty is a CASE-level bootstrap resampled by sample (`tag`), because
residues from one decoded sample are correlated. Multiplicity across the five
alpha values is Holm-corrected on the primary contrast.
"""
import json
import sys

import numpy as np
import pandas as pd

RNG = np.random.default_rng(5)
OUT = {}
ALPHAS = ["a0", "a0.25", "a0.5", "a0.75", "a1"]


def boot_by_tag(df, value="hit_strict", n=4000):
    """Cluster bootstrap: resample decoded samples (tags), not rows."""
    tags = df.tag.unique()
    g = {t: df[df.tag == t][value].to_numpy(float) for t in tags}
    out = np.empty(n)
    for b in range(n):
        pick = RNG.choice(tags, len(tags), replace=True)
        out[b] = np.concatenate([g[t] for t in pick]).mean()
    return out


def boot_diff(df, arm_a, arm_b, value="hit_strict", n=4000):
    """Paired cluster bootstrap of (arm_a - arm_b) at matched cases."""
    tags = df.tag.unique()
    ga, gb = {}, {}
    for t in tags:
        d = df[df.tag == t]
        ga[t] = d[d.arm == arm_a][value].to_numpy(float)
        gb[t] = d[d.arm == arm_b][value].to_numpy(float)
    out = np.empty(n)
    for b in range(n):
        pick = RNG.choice(tags, len(tags), replace=True)
        a = np.concatenate([ga[t] for t in pick])
        c = np.concatenate([gb[t] for t in pick])
        out[b] = a.mean() - c.mean()
    return out


def holm(pvals):
    idx = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(idx):
        run = max(run, (m - r) * pvals[i])
        adj[i] = min(run, 1.0)
    return adj


def main():
    df = pd.read_parquet("results/hb/hb4_alpha.parquet")
    meta = json.load(open("results/hb/hb4_meta.json"))
    ncase = df.groupby(["tag", "resi"]).ngroups
    print(f"{len(df)} decodes, {ncase} cases, {df.tag.nunique()} samples, "
          f"{meta['n_failures']} failures")
    print(f"residue types: {df.aa3.nunique()}, "
          f"transitions: {sorted(df.transition.unique())}")
    OUT["n_decodes"], OUT["n_cases"] = int(len(df)), int(ncase)
    OUT["n_samples"] = int(df.tag.nunique())
    OUT["n_failures"] = meta["n_failures"]

    d = df[df.sarm == "direction"]

    # ---- correctness guard ------------------------------------------------
    # By construction the source rotamer differs from the target, so the
    # UNEDITED decode (dose 0) must essentially never score a hit. A nonzero
    # baseline means the decoder is being handed broken geometry -- which is
    # exactly how the units bug in the first run showed itself (0.32, the
    # rotamer prior). Report it instead of trusting it.
    base = float(d[d.dose == 0].hit_strict.mean())
    base_id = float(d[d.dose == 0].identity_ok.mean())
    print(f"\nGUARD  dose-0 hit_strict = {base:.4f} (must be ~0), "
          f"identity = {base_id:.4f} (must be ~1)")
    OUT["guard_dose0_hit"] = round(base, 4)
    OUT["guard_dose0_identity"] = round(base_id, 4)
    if base > 0.02:
        print("  *** dose-0 baseline is NOT zero: the decode path is broken "
              "and every number below is suspect ***")

    # ---------------------------------------- full dose-response, both budgets
    print("\n=== (1) FULL dose-response, hit_strict, both budgets ===")
    for conv, g in d.groupby("conv"):
        piv = g.pivot_table(index="dose", columns="arm", values="hit_strict")
        piv = piv[[c for c in ALPHAS if c in piv.columns]]
        print(f"\n  budget = {conv}")
        print(piv.round(4).to_string())
        OUT[f"dose_response_{conv}"] = piv.round(4).to_dict()

    # ------------------------------------- peak-free summary: mean over doses>0
    print("\n=== (2) dose-averaged hit rate (no peak selection) ===")
    rows = []
    for conv, g in d[d.dose > 0].groupby("conv"):
        for arm in ALPHAS:
            s = g[g.arm == arm]
            if not len(s):
                continue
            bs = boot_by_tag(s)
            rows.append(dict(conv=conv, arm=arm, n=len(s),
                             hit=s.hit_strict.mean(),
                             lo=np.percentile(bs, 2.5),
                             hi=np.percentile(bs, 97.5)))
    summ = pd.DataFrame(rows)
    print(summ.round(4).to_string(index=False))
    OUT["dose_avg"] = summ.round(4).to_dict("records")

    # ------------------------- (3) THE DISCRIMINATING TEST: a0 - a1 per budget
    print("\n=== (3) P3/P4: alpha=0 minus alpha=1, under each budget ===")
    print("    P3 expects a0 > a1 under rawnorm.")
    print("    P4 expects that advantage to shrink or reverse under canonnorm.")
    pv, recs = [], []
    for conv, g in d[d.dose > 0].groupby("conv"):
        bs = boot_diff(g, "a0", "a1")
        p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
        recs.append(dict(conv=conv, delta=bs.mean(),
                         lo=np.percentile(bs, 2.5),
                         hi=np.percentile(bs, 97.5), p=p))
        pv.append(p)
    rec = pd.DataFrame(recs)
    rec["p_holm"] = holm(np.array(pv))
    print(rec.round(4).to_string(index=False))
    OUT["P3P4_a0_minus_a1"] = rec.round(5).to_dict("records")

    # ---------------- (4) the kappa interaction pre-registered in Amendment 1
    print("\n=== (4) revised P3: does the a0-a1 gap grow with kappa? ===")
    med = d.kappa.median()
    q = np.quantile(d.kappa, [0, .5, .8, 1.0])
    d = d.copy()
    d["kbin"] = pd.cut(d.kappa, bins=np.unique(q), include_lowest=True,
                       labels=["well-cond", "mid", "ill-cond"][:len(np.unique(q)) - 1])
    print(f"    kappa median {med:.2f}; bin edges {np.unique(q).round(2)}")
    recs, pv = [], []
    for (conv, kb_), g in d[d.dose > 0].groupby(["conv", "kbin"],
                                                observed=True):
        if g.tag.nunique() < 4:
            continue
        bs = boot_diff(g, "a0", "a1")
        p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
        recs.append(dict(conv=conv, kbin=str(kb_), n_cases=g.groupby(
            ["tag", "resi"]).ngroups, a0=g[g.arm == "a0"].hit_strict.mean(),
            a1=g[g.arm == "a1"].hit_strict.mean(), delta=bs.mean(),
            lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=p))
        pv.append(p)
    ki = pd.DataFrame(recs)
    if len(ki):
        ki["p_holm"] = holm(np.array(pv))
        print(ki.round(4).to_string(index=False))
    OUT["kappa_interaction"] = ki.round(5).to_dict("records")

    # ------------------------------------------------------------ (5) controls
    print("\n=== (5) nulls and controls (dose-averaged, rawnorm) ===")
    r = df[(df.conv == "rawnorm") & (df.dose > 0)]
    ctl = (r.groupby(["arm", "sarm"])
             .agg(n=("hit_strict", "size"), hit=("hit_strict", "mean"),
                  hit_loose=("hit_dec", "mean"),
                  identity=("identity_ok", "mean"),
                  clash=("clashes", "mean"))
             .reset_index())
    ctl = ctl[ctl.arm.isin(["a0", "a1"])]
    print(ctl.round(4).to_string(index=False))
    OUT["controls"] = ctl.round(4).to_dict("records")

    # ------------------------------ (6) off-target: identity and clash by arm
    print("\n=== (6) cost of the edit, by arm (rawnorm, dose-averaged) ===")
    cost = (d[(d.conv == "rawnorm") & (d.dose > 0)]
            .groupby("arm").agg(identity=("identity_ok", "mean"),
                                clash=("clashes", "mean"),
                                cacb=("cacb", "mean"),
                                raw_step=("raw_step", "mean")).reset_index())
    print(cost.round(4).to_string(index=False))
    OUT["cost_by_arm"] = cost.round(4).to_dict("records")

    # ------------------- (7) per-type breakdown, flagged as small-cell
    print("\n=== (7) by residue type (rawnorm, dose-averaged) -- small cells ===")
    bt = (d[(d.conv == "rawnorm") & (d.dose > 0) & (d.arm.isin(["a0", "a1"]))]
          .pivot_table(index="aa3", columns="arm", values="hit_strict",
                       aggfunc=["mean", "size"]))
    print(bt.round(3).to_string())

    with open("results/hb/hb5_analysis.json", "w") as f:
        json.dump(OUT, f, indent=2, default=str)
    print("\nwrote results/hb/hb5_analysis.json")


if __name__ == "__main__":
    main()
