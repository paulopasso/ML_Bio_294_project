"""Phase A: wide confirmation of DLS, lengths 64-300.

The damping-selection procedure was FROZEN in PREREG-dls-downstream.md §2
before this run's output was read: lambda is chosen on the validation half of
samples (split by sample tag) and evaluated on the held-out half. It is NOT
re-selected here, and no dose is selected retrospectively.

Primary endpoint: hit_strict, dose-averaged over doses > 0.
Minimum meaningful effect: +0.02 absolute over J^T.
Inference: paired cluster bootstrap resampling SAMPLES (not residues).
"""
import json
import sys

import numpy as np
import pandas as pd

RNG = np.random.default_rng(13)
OUT = {}
MIN_EFFECT = 0.02


def paired_boot(df, arm_a, arm_b, value="hit_strict", n=4000, rng=None):
    """Cluster bootstrap over samples of mean(arm_a) - mean(arm_b)."""
    rng = rng or RNG
    tags = df.tag.unique()
    ga, gb = {}, {}
    for t in tags:
        d = df[df.tag == t]
        ga[t] = d[d.arm == arm_a][value].to_numpy(float)
        gb[t] = d[d.arm == arm_b][value].to_numpy(float)
    out = np.empty(n)
    for b in range(n):
        p = rng.choice(tags, len(tags), replace=True)
        out[b] = (np.concatenate([ga[t] for t in p]).mean()
                  - np.concatenate([gb[t] for t in p]).mean())
    return out


def holm(p):
    p = np.asarray(p, float)
    idx = np.argsort(p)
    m, adj, run = len(p), np.empty(len(p)), 0.0
    for r, i in enumerate(idx):
        run = max(run, (m - r) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def report(bs, label):
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    print(f"    {label}: {bs.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  "
          f"p={p:.4g}")
    return dict(delta=round(float(bs.mean()), 4), lo=round(float(lo), 4),
                hi=round(float(hi), 4), p=float(f"{p:.4g}"))


def main():
    df = pd.read_parquet("results/hb/hb6_dls_wide.parquet")
    df["L"] = df.tag.str.split("_").str[0].str[1:].astype(int)
    ncase = df.groupby(["tag", "resi"]).ngroups

    print("=== Phase A: wide confirmation ===")
    print(f"{len(df)} decodes, {ncase} cases, "
          f"{df.tag.nunique()} INDEPENDENT SAMPLES "
          f"(the unit of inference), lengths {sorted(df.L.unique())}")
    print("samples per length:",
          df.groupby("L").tag.nunique().to_dict())
    print("cases per half:",
          df.groupby("half").apply(lambda g: g.groupby(['tag','resi']).ngroups,
                                   include_groups=False).to_dict())
    print("samples per half:", df.groupby("half").tag.nunique().to_dict())

    base = float(df[df.dose == 0].hit_strict.mean())
    print(f"\nGUARD  dose-0 hit_strict = {base:.4f} (must be ~0); "
          f"identity = {df[df.dose == 0].identity_ok.mean():.4f} (must be ~1)")
    assert base <= 0.02, "dose-0 baseline nonzero: decode path broken"
    OUT.update(n_decodes=int(len(df)), n_cases=int(ncase),
               n_samples=int(df.tag.nunique()),
               lengths=sorted(int(x) for x in df.L.unique()),
               guard_dose0=round(base, 4))

    lam_arms = [c for c in df.arm.unique()
                if c.startswith("dls") and "rev" not in c]
    d = df[df.dose > 0]

    # --- frozen selection: validation half only --------------------------
    val = d[d.half == "valid"]
    sel = (val[val.arm.isin(lam_arms)].groupby("arm")
           .hit_strict.mean().sort_values(ascending=False))
    lam = sel.index[0]
    print(f"\n(1) lambda on VALIDATION half only (frozen procedure): {lam}")
    print(sel.round(4).to_string())
    OUT["lambda_star"] = lam
    OUT["validation_curve"] = sel.round(4).to_dict()

    te = d[d.half == "test"]
    print(f"\n(2) HELD-OUT half: {te.tag.nunique()} samples, "
          f"{te.groupby(['tag','resi']).ngroups} cases")
    rates = te.groupby("arm").agg(hit=("hit_strict", "mean"),
                                  identity=("identity_ok", "mean"),
                                  clash=("clashes", "mean"),
                                  n=("hit_strict", "size"))
    print(rates.round(4).to_string())
    OUT["heldout_rates"] = rates.round(4).to_dict("index")

    # --- A-H1 primary + A-H2 ---------------------------------------------
    print("\n(3) A-H1 (primary): DLS vs J^T on held-out samples")
    pv, recs = [], {}
    for ref in ("a0", "a1"):
        r = report(paired_boot(te, lam, ref), f"{lam} - {ref}  (hit_strict)")
        recs[f"hit_{lam}_vs_{ref}"] = r
        pv.append(r["p"])
    print("    A-H2: identity preservation")
    for ref in ("a0", "a1"):
        r = report(paired_boot(te, lam, ref, value="identity_ok"),
                   f"{lam} - {ref}  (identity)")
        recs[f"identity_{lam}_vs_{ref}"] = r
        pv.append(r["p"])
    adj = holm(pv)
    for k, a in zip(recs, adj):
        recs[k]["p_holm"] = round(float(a), 4)
    OUT["primary"] = recs

    d0 = recs[f"hit_{lam}_vs_a0"]
    verdict = ("CONFIRMED" if d0["lo"] > MIN_EFFECT else
               "DIRECTIONAL but below the +0.02 minimum effect"
               if d0["delta"] > 0 and d0["lo"] > 0 else "NOT CONFIRMED")
    print(f"\n    >>> A-H1 verdict vs the pre-registered +{MIN_EFFECT} "
          f"minimum effect: {verdict}")
    OUT["A_H1_verdict"] = verdict

    # --- robustness: is it a few samples? --------------------------------
    print("\n(4) robustness: per-sample deltas (is the effect broad?)")
    per = []
    for t, g in te.groupby("tag"):
        a = g[g.arm == lam].hit_strict.mean()
        b = g[g.arm == "a0"].hit_strict.mean()
        per.append(dict(tag=t, L=int(g.L.iloc[0]),
                        n=g.groupby(['tag', 'resi']).ngroups,
                        delta=a - b))
    per = pd.DataFrame(per).sort_values("delta")
    print(f"    {len(per)} test samples; "
          f"{(per.delta > 0).sum()}/{len(per)} favour DLS; "
          f"median {per.delta.median():+.4f}")
    print(per.round(4).to_string(index=False))
    OUT["per_sample"] = per.round(4).to_dict("records")
    OUT["frac_samples_favouring"] = round(float((per.delta > 0).mean()), 3)

    drop = per.iloc[-1].tag
    te2 = te[te.tag != drop]
    print(f"\n    with the single most favourable sample ({drop}) removed:")
    r = report(paired_boot(te2, lam, "a0"), f"{lam} - a0")
    OUT["leave_best_out"] = r

    # --- stratifications --------------------------------------------------
    print("\n(5) stratified deltas (DLS - J^T, hit_strict)")
    te = te.copy()
    kq = np.quantile(te.kappa, [0, 1/3, 2/3, 1.0])
    te["kbin"] = pd.cut(te.kappa, np.unique(kq), include_lowest=True,
                        labels=["low-k", "mid-k", "high-k"])
    strat = {}
    for col in ("L", "kbin", "aa3", "transition"):
        print(f"\n  by {col}:")
        rows = []
        for v, g in te.groupby(col, observed=True):
            if g.tag.nunique() < 3:
                continue
            bs = paired_boot(g, lam, "a0", n=1500)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rows.append(dict(**{col: v}, samples=g.tag.nunique(),
                             cases=g.groupby(['tag', 'resi']).ngroups,
                             dls=g[g.arm == lam].hit_strict.mean(),
                             jT=g[g.arm == "a0"].hit_strict.mean(),
                             delta=bs.mean(), lo=lo, hi=hi))
        t = pd.DataFrame(rows)
        if len(t):
            print(t.round(4).to_string(index=False))
            strat[col] = t.round(4).to_dict("records")
    OUT["stratified"] = strat

    # --- dose-response + Pareto ------------------------------------------
    print("\n(6) full dose-response, held-out half (no dose selection)")
    piv = (df[(df.half == "test") & (df.arm.isin([lam, "a0", "a1"]))]
           .pivot_table(index="dose", columns="arm", values="hit_strict"))
    print(piv.round(4).to_string())
    OUT["dose_response"] = piv.round(4).to_dict()

    print("\n(7) Pareto frontier: hit_strict vs identity, per arm x dose")
    par = (df[df.dose > 0].groupby(["arm", "dose"])
           .agg(hit=("hit_strict", "mean"),
                identity=("identity_ok", "mean")).reset_index())
    par = par[par.arm.isin([lam, "a0", "a1"])]
    for arm, g in par.groupby("arm"):
        pts = "  ".join(f"({r.identity:.3f},{r.hit:.3f})"
                        for r in g.itertuples())
        print(f"    {arm:>8s} (identity, hit): {pts}")
    OUT["pareto"] = par.round(4).to_dict("records")
    # dominance check: any (arm,dose) of DLS beating every J^T point on both?
    dl = par[par.arm == lam]
    jt = par[par.arm == "a0"]
    dom = [(float(r.dose), float(r.hit), float(r.identity))
           for r in dl.itertuples()
           if ((r.hit >= jt.hit) & (r.identity >= jt.identity)).any()]
    OUT["dls_points_dominating_some_jT_point"] = len(dom)
    print(f"    DLS operating points dominating at least one J^T point on "
          f"BOTH axes: {len(dom)}/{len(dl)}")

    json.dump(OUT, open("results/hb/hb8_wide_analysis.json", "w"),
              indent=2, default=str)
    print("\nwrote results/hb/hb8_wide_analysis.json")


if __name__ == "__main__":
    main()
