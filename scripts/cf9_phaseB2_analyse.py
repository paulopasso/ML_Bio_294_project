"""Phase B analysis, corrected. Supersedes cf6_phaseB_analyse.py.

Two bugs in cf6 are fixed here:
  * the B-H2 verdict was INVERTED -- it required the CI upper bound to fall
    below the minimum effect, so a gain of +0.0277 with CI [-0.0343, +0.1121]
    and p=0.518 was declared "DELIVERED". It now requires the CI LOWER bound
    to exceed the minimum effect.
  * index misalignment after idxmax produced NaN gains for most weights.

And one section is new, because the invalid first run forced the question:
section (5) tests whether surf_ratio is an adequate proxy at all, by asking
how far past natural it can be driven while every structural-validity metric
stays at or better than the starting structure.
"""
import json

import numpy as np
import pandas as pd

RNG = np.random.default_rng(97)
OUT = {}
MIN_GAIN = 0.045
NAT_EXP, NAT_AFDB = 0.590, 0.649
ARMS = ["P0", "P1", "P2", "R", "T", "C0", "C1", "C2", "C3"]


def paired(a, b, n=4000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 2:
        return np.full(n, np.nan)
    return np.array([a[p].mean() - b[p].mean()
                     for p in (RNG.integers(0, len(a), len(a))
                               for _ in range(n))])


def rep(bs, label):
    if not np.isfinite(bs).any():
        print(f"    {label}: insufficient data")
        return dict(delta=None)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    print(f"    {label}: {bs.mean():+.4f} 95% CI [{lo:+.4f}, {hi:+.4f}] "
          f"p={p:.4g}")
    return dict(delta=round(float(bs.mean()), 4), lo=round(float(lo), 4),
                hi=round(float(hi), 4), p=float(f"{p:.4g}"))


def holm(p):
    p = np.asarray(p, float)
    idx = np.argsort(p)
    m, adj, run = len(p), np.empty(len(p)), 0.0
    for r, i in enumerate(idx):
        run = max(run, (m - r) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def pick(t, arm, base_sr):
    """Best initialisation per protein, which is how a local search is used.

    Selection is on the SEARCH objective (obj_score), never on an evaluation
    metric, so this is not selection on the outcome. Arms without obj_score
    have a single run.
    """
    g = t[t.arm == arm]
    if "obj_score" in g and g.obj_score.notna().any():
        g = g.loc[g.groupby("prot").obj_score.idxmax()]
    return g.set_index("prot").sort_index().reindex(base_sr.index)


def main():
    t = pd.read_parquet("results/cf/cf8_phaseB2.parquet")
    meta = json.load(open("results/cf/cf8_meta.json"))
    nprot = t.prot.nunique()
    print("=== Phase B (corrected): is the chemistry physically achievable? ===")
    print(f"{nprot} independent proteins | {len(t)} structures | "
          f"{meta['evals']} objective evaluations | "
          f"{meta['rejected']} moves rejected by the validity gate | "
          f"{meta['seconds']:.0f} s CPU")
    print("Fixed: sequence, ALL backbone heavy atoms, length, topology, "
          "targets, evaluation code.")
    print("Validity is a HARD whole-structure rejection constraint, not a "
          "weighted penalty.\n")

    p0 = t[t.arm == "P0"].set_index("prot").sort_index()
    base_sr, base_hb = p0.surf_ratio, p0.hb_total

    # ---- guards ---------------------------------------------------------
    print(f"GUARD  P0 side-chain RMSD to itself = {p0.rmsd_sc.max():.2e}")
    assert p0.rmsd_sc.max() < 1e-9
    fixed = t[t.arm.isin(["P2", "R", "T", "C0", "C1", "C2", "C3"])]
    print(f"GUARD  backbone RMSD across all fixed-backbone arms = "
          f"{fixed.rmsd_bb.abs().max():.2e} A")
    assert fixed.rmsd_bb.abs().max() < 1e-9, "a fixed-backbone arm moved it"
    print(f"GUARD  P1 (latent) backbone RMSD = "
          f"{t[t.arm == 'P1'].rmsd_bb.mean():.4f} A -- P1 is NOT a "
          f"fixed-backbone method")
    # the constraint itself
    c0 = pick(t, "C0", base_sr)
    viol_c = int((c0.clash > p0.clash + 1e-9).sum())
    viol_h = int((c0.hb_total < base_hb - 1e-9).sum())
    print(f"GUARD  C0 constraint satisfaction: {viol_c} clash violations, "
          f"{viol_h} H-bond violations out of {nprot} "
          f"(both must be 0)")
    assert viol_c == 0 and viol_h == 0, "the C0 validity gate leaked"
    OUT["guards"] = dict(c0_clash_violations=viol_c, c0_hb_violations=viol_h)

    # ---- headline -------------------------------------------------------
    print("\n(1) what each arm achieves")
    rows = []
    for arm in ARMS:
        g = pick(t, arm, base_sr)
        if g.surf_ratio.isna().all():
            continue
        rows.append(dict(
            arm=arm, surf_ratio=g.surf_ratio.mean(),
            gain=(g.surf_ratio - base_sr).mean(),
            over_nat=(g.surf_ratio - NAT_AFDB).mean(),
            hb_pct=((g.hb_total - base_hb) / base_hb * 100).mean(),
            clash=g.clash.mean(), cn_bad=g.cn_bad.mean(),
            unsat=g.unsat.mean(), rmsd_sc=g.rmsd_sc.mean(),
            rmsd_bb=g.rmsd_bb.mean(), exp_hyd=g.exp_hyd_sasa.mean(),
            patch=g.largest_patch.mean()))
    tab = pd.DataFrame(rows)
    print(tab.round(4).to_string(index=False))
    OUT["headline"] = tab.round(4).to_dict("records")
    print(f"\n    natural references: experimental {NAT_EXP}, "
          f"AFDB {NAT_AFDB}. P0 sits at {base_sr.mean():.4f}.")
    print(f"    'over_nat' is surf_ratio minus the AFDB natural value: "
          f"positive means PAST natural.")

    # ---- B-H2, with the corrected logic --------------------------------
    print("\n(2) B-H2: does ordinary repacking deliver this objective?")
    p2 = pick(t, "P2", base_sr)
    r = rep(paired(p2.surf_ratio, base_sr), "P2 - P0 surf_ratio gain ")
    OUT["B_H2"] = r
    # CORRECTED: the gain must be DEMONSTRATED, i.e. CI lower bound above the
    # minimum effect. An estimate whose CI spans zero delivers nothing.
    delivered = r["delta"] is not None and r["lo"] > MIN_GAIN
    v = ("DELIVERED by plain repacking" if delivered else
         f"NOT delivered: the CI lower bound ({r['lo']:+.4f}) does not clear "
         f"the +{MIN_GAIN} minimum effect")
    print(f"    >>> B-H2: {v}")
    OUT["B_H2_verdict"] = v

    # ---- B-H1 -----------------------------------------------------------
    print("\n(3) B-H1 (primary): can physical space match the chemistry,")
    print("    under strict validity and WITHOUT overshooting natural?")
    p1 = pick(t, "P1", base_sr)
    tt = pick(t, "T", base_sr)
    recs = {}
    recs["T_vs_P0_gain"] = rep(paired(tt.surf_ratio, base_sr),
                               "T - P0 surf_ratio gain  ")
    recs["T_vs_P1_gain"] = rep(paired(tt.surf_ratio, p1.surf_ratio),
                               "T - P1 surf_ratio       ")
    recs["T_vs_P1_hb"] = rep(
        paired((tt.hb_total - base_hb) / base_hb * 100,
               (p1.hb_total - base_hb) / base_hb * 100),
        "T - P1 H-bond %         ")
    recs["T_vs_P1_clash"] = rep(paired(tt.clash, p1.clash),
                                "T - P1 clash            ")
    recs["T_vs_P1_cnbad"] = rep(paired(tt.cn_bad, p1.cn_bad),
                                "T - P1 cn_bad           ")
    for k, adj in zip(recs, holm([recs[k]["p"] for k in recs
                                  if recs[k].get("p") is not None])):
        recs[k]["p_holm"] = round(float(adj), 4)
    OUT["B_H1"] = recs

    gain = recs["T_vs_P0_gain"]
    reach = gain["delta"] is not None and gain["lo"] > 0 \
        and gain["delta"] >= MIN_GAIN
    print(f"\n    T reaches the pre-registered +{MIN_GAIN} gain with a CI "
          f"excluding zero: {'YES' if reach else 'NO'}")

    # ---- matched achieved gain / Pareto --------------------------------
    print("\n(4) Pareto frontier: chemistry gain vs collateral damage")
    print("    (every fixed-backbone arm; P1 shown for reference)")
    fr = []
    for arm in ARMS:
        if arm == "P0":
            continue
        g = pick(t, arm, base_sr)
        if g.surf_ratio.isna().all():
            continue
        fr.append((arm, (g.surf_ratio - base_sr).mean(),
                   ((g.hb_total - base_hb) / base_hb * 100).mean(),
                   (g.clash - p0.clash).mean(),
                   (g.surf_ratio - NAT_AFDB).mean()))
    for arm, g_, h_, c_, o_ in sorted(fr, key=lambda x: x[1]):
        tagl = " <-- PAST NATURAL" if o_ > 0.05 else ""
        print(f"    {arm:>3s}: gain {g_:+.4f}  H-bond {h_:+5.2f}%  "
              f"dclash {c_:+.4f}  vs natural {o_:+.4f}{tagl}")
    OUT["pareto"] = [dict(arm=a_, gain=round(float(g_), 4),
                          hb_pct=round(float(h_), 2),
                          dclash=round(float(c_), 4),
                          over_natural=round(float(o_), 4))
                     for a_, g_, h_, c_, o_ in fr]

    p1g = (p1.surf_ratio - base_sr).mean()
    p1h = ((p1.hb_total - base_hb) / base_hb * 100).mean()
    better = [x for x in fr if x[1] >= p1g and x[2] >= p1h]
    print(f"\n    J^T: gain {p1g:+.4f}, H-bond {p1h:+.2f}%")
    print(f"    fixed-backbone arms dominating J^T on BOTH axes: "
          f"{[x[0] for x in better]}")
    OUT["dominating_jt"] = [x[0] for x in better]

    # ---- IS THE OBJECTIVE ADEQUATE? ------------------------------------
    print("\n(5) is surf_ratio an adequate proxy? (forced by the invalid run)")
    print("    How far past natural can it be driven while NO structural")
    print("    validity metric is worse than the starting structure?")
    for arm in ("T", "C0", "C1", "C2", "C3"):
        g = pick(t, arm, base_sr)
        if g.surf_ratio.isna().all():
            continue
        clean = int(((g.clash <= p0.clash + 1e-9)
                     & (g.hb_total >= base_hb - 1e-9)
                     & (g.cn_bad <= p0.cn_bad + 1e-9)).sum())
        print(f"    {arm:>3s}: surf_ratio {g.surf_ratio.mean():.4f} "
              f"({g.surf_ratio.mean() / NAT_AFDB:.2f}x natural), "
              f"{clean}/{nprot} proteins with NO validity metric worsened, "
              f"exp.hyd.SASA {g.exp_hyd_sasa.mean():.0f} "
              f"(P0 {p0.exp_hyd_sasa.mean():.0f})")
        OUT.setdefault("adequacy", {})[arm] = dict(
            surf_ratio=round(float(g.surf_ratio.mean()), 4),
            x_natural=round(float(g.surf_ratio.mean() / NAT_AFDB), 3),
            n_clean=clean,
            exp_hyd=round(float(g.exp_hyd_sasa.mean()), 1))
    c0sr = pick(t, "C0", base_sr).surf_ratio.mean()
    gameable = c0sr > NAT_AFDB + 0.1
    print(f"\n    >>> surf_ratio can be driven to {c0sr:.3f} "
          f"({c0sr / NAT_AFDB:.2f}x natural) under STRICT validity: "
          f"{'GAMEABLE' if gameable else 'robust'}")
    OUT["objective_gameable"] = bool(gameable)

    # ---- activity / DLS trap -------------------------------------------
    print("\n(6) the DLS trap check: is any arm 'safe' only by being inactive?")
    p1d = p1.rmsd_sc.mean()
    for arm in ("P2", "R", "T", "C0", "C3"):
        g = pick(t, arm, base_sr)
        if g.rmsd_sc.isna().all():
            continue
        dd = g.rmsd_sc.mean()
        print(f"    {arm:>3s} side-chain RMSD {dd:.4f} A "
              f"({dd / p1d:.2f} x J^T) -> "
              f"{'INACTIVE' if dd < 0.1 * p1d else 'active'}")
        OUT.setdefault("activity", {})[arm] = dict(
            rmsd_sc=round(float(dd), 4), rel=round(float(dd / p1d), 3))

    # ---- breadth --------------------------------------------------------
    print("\n(7) per-protein gains (is it broad?)")
    for arm in ("T", "C0"):
        g = pick(t, arm, base_sr)
        per = g.surf_ratio - base_sr
        print(f"    {arm}: " + " ".join(f"p{i}:{v:+.3f}"
                                        for i, v in per.items()))
        print(f"        {(per > 0).sum()}/{len(per)} improve, "
              f"median {per.median():+.4f}")
        OUT.setdefault("per_protein", {})[arm] = {
            int(k): round(float(v), 4) for k, v in per.items()}

    # ---- full population quality ---------------------------------------
    print("\n(8) structural quality, every structure, no filtering")
    q = t.groupby("arm")[["clash", "cn_bad", "unsat", "salt", "hb_total",
                          "hb_bb-bb", "hb_sc-sc", "exp_hyd_sasa",
                          "largest_patch"]].mean().reindex(
        [a for a in ARMS if a in set(t.arm)])
    print(q.round(4).to_string())
    OUT["quality"] = q.round(4).to_dict("index")

    verdict = ("B-H1 SUPPORTED: natural-level chemistry is reachable in "
               "physical space under strict validity"
               if reach else
               "B-H1 NOT SUPPORTED in this search space")
    print(f"\n>>> {verdict}")
    if OUT.get("objective_gameable"):
        print(">>> AND surf_ratio is NOT an adequate proxy: it can be driven "
              "far past\n    natural at no cost to any validity metric. "
              "This is Outcome E evidence,\n    independent of B-H1.")
    OUT["B_H1_verdict"] = verdict

    json.dump(OUT, open("results/cf/cf9_phaseB2_analysis.json", "w"),
              indent=2, default=str)
    print("\nwrote results/cf/cf9_phaseB2_analysis.json")


if __name__ == "__main__":
    main()
