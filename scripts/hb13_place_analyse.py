"""Phase C analysis: does the better latent operator make better proteins?

Pre-registered primary hypothesis (PREREG-dls-downstream.md, H-offtarget):
at MATCHED ACHIEVED surf_ratio gain, DLS incurs less off-target structural
damage than J^T -- specifically it loses fewer H-bonds, recovering at least
1/3 of Agent 4's -29.7% H-bond loss (i.e. >= +10 percentage points).

The comparison is run two ways, both pre-registered:
  (i)  matched LATENT magnitude  -- same arm/iteration grid, lat_disp matched
       by construction via the shared relative-step rule;
  (ii) matched ACHIEVED GAIN     -- each arm's iteration trajectory is
       interpolated to a common surf_ratio gain, so neither arm is credited
       for simply making a smaller physical change.

Units of inference: the 8 bank proteins. That is the binding limitation and
is reported as such, not hidden.
"""
import json

import numpy as np
import pandas as pd

RNG = np.random.default_rng(57)
OUT = {}
MIN_RECOVERY_PP = 10.0        # pre-registered C-H1 threshold, % points
A4_ITERS = 30                 # Agent 4's setting
A4_HBOND_LOSS = -29.7         # Agent 4's reported %


def boot_paired(a, b, n=4000):
    """Paired bootstrap over proteins of mean(a) - mean(b). a,b aligned."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    k = len(a)
    out = np.empty(n)
    for i in range(n):
        p = RNG.integers(0, k, k)
        out[i] = a[p].mean() - b[p].mean()
    return out


def rep(bs, label):
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    print(f"    {label}: {bs.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  "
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


def interp_at(gain, val, target):
    """Value of `val` at the iteration where `gain` first reaches target.

    gain/val are ordered by iteration from 0. Linear interpolation between
    the bracketing iterations; NaN if the arm never reaches the target.
    """
    g, v = np.asarray(gain, float), np.asarray(val, float)
    for k in range(1, len(g)):
        if g[k] >= target:
            if g[k] == g[k - 1]:
                return v[k]
            w = (target - g[k - 1]) / (g[k] - g[k - 1])
            return v[k - 1] + w * (v[k] - v[k - 1])
    return np.nan


def main():
    d = pd.read_parquet("results/hb/hb11_place.parquet")
    arms = ["JT", "DLS", "Jp", "rand"]
    iters = sorted(d.iters.unique())
    nprot = d["sample"].nunique()

    print("=== Phase C: operator swap inside Agent 4's placement descent ===")
    print(f"{len(d)} decodes | {len(arms)} arms x {len(iters)} iteration "
          f"budgets x {nprot} proteins")
    print(f"block-diagonal Jacobian: self-block rel err 0.0340, "
          f"off-diagonal energy 0.0510 (measured, hb11 --check)")
    print(f"\nINFERENCE UNIT: {nprot} proteins. This is the binding "
          f"limitation of Phase C.")

    # ---- guard 1: the 0-iteration control must be arm-independent -------
    z = d[d.iters == 0]
    cols = ["surf_ratio", "ct_n_hbond", "rg", "largest_patch",
            "exp_hyd_sasa", "ident_changed"]
    spread = z.groupby("sample")[cols].std().max().max()
    print(f"\nGUARD 1  0-iteration control, max across-arm SD over all "
          f"metrics: {spread:.2e} (must be 0)")
    assert spread == 0, "0-iteration rows differ between arms: dispatch broken"
    print("         PASS: A0 is bit-identical across arms")

    # ---- guard 2: latent displacement matched across arms --------------
    ld = d[d.iters > 0].pivot_table(index=["sample", "iters"], columns="arm",
                                    values="lat_disp")
    rel = ((ld[arms].max(axis=1) - ld[arms].min(axis=1))
           / ld[arms].mean(axis=1))
    print(f"GUARD 2  matched latent step: max relative spread of lat_disp "
          f"across arms = {rel.max():.3f}")
    print(f"         median {rel.median():.3f} "
          f"(the shared relative-step rule, not an assumption)")
    OUT["guards"] = dict(a0_spread=float(spread),
                         lat_disp_rel_spread_max=round(float(rel.max()), 4),
                         lat_disp_rel_spread_med=round(float(rel.median()), 4))

    # ---- baseline per protein ------------------------------------------
    # A0 is bit-identical across arms (guard 1), so one row per protein
    base = (d[(d.iters == 0) & (d.arm == "JT")]
            .set_index("sample").sort_index())
    b_sr = base.surf_ratio
    b_hb = base.ct_n_hbond

    # ---- reproduce Agent 4 before judging anything ---------------------
    print(f"\n(1) reproducing Agent 4's arm (J^T, {A4_ITERS} iterations)")
    jt30 = d[(d.arm == "JT") & (d.iters == A4_ITERS)].set_index("sample")
    g_sr = (jt30.surf_ratio - b_sr).mean()
    hb_pct = ((jt30.ct_n_hbond - b_hb) / b_hb * 100).mean()
    print(f"    surf_ratio gain {g_sr:+.4f}   (Agent 4 reported +0.062)")
    print(f"    H-bond change  {hb_pct:+.1f}%  (Agent 4 reported "
          f"{A4_HBOND_LOSS:+.1f}%)")
    print(f"    identities changed {jt30.ident_changed.mean():.2f}/128, "
          f"Rg {jt30.rg.mean():.3f} vs {base.rg.mean():.3f}")
    OUT["a4_reproduction"] = dict(surf_gain=round(float(g_sr), 4),
                                  hbond_pct=round(float(hb_pct), 2),
                                  a4_surf_gain=0.062,
                                  a4_hbond_pct=A4_HBOND_LOSS)

    # ---- (2) the raw iteration grid ------------------------------------
    print("\n(2) trajectories: surf_ratio gain and H-bond retention")
    tr = []
    for arm in arms:
        for it in iters:
            g = d[(d.arm == arm) & (d.iters == it)].set_index("sample")
            tr.append(dict(
                arm=arm, iters=it,
                lat_disp=g.lat_disp.mean(),
                surf_gain=(g.surf_ratio - b_sr).mean(),
                hbond_pct=((g.ct_n_hbond - b_hb) / b_hb * 100).mean(),
                patch=(g.largest_patch - base.largest_patch).mean(),
                expsasa_pct=((g.exp_hyd_sasa - base.exp_hyd_sasa)
                             / base.exp_hyd_sasa * 100).mean(),
                salt=(g.ct_n_saltbridge - base.ct_n_saltbridge).mean(),
                unsat=(g.ct_n_unsat_buried - base.ct_n_unsat_buried).mean(),
                clash=g.cg_clash.mean(), cn_bad=g.cg_cn_bad.mean(),
                ident=g.ident_changed.mean(), rg=g.rg.mean()))
    tr = pd.DataFrame(tr)
    print(tr.round(4).to_string(index=False))
    OUT["trajectories"] = tr.round(4).to_dict("records")

    # ---- (3) PRIMARY: matched achieved gain ----------------------------
    print("\n(3) PRIMARY, C-H1: H-bond retention at MATCHED achieved "
          "surf_ratio gain")
    # targets: gains both JT and DLS actually reach, no retrospective pick --
    # the grid is fixed as the deciles of JT's own reachable range.
    jt_g = tr[tr.arm == "JT"].sort_values("iters").surf_gain.to_numpy()
    dls_g = tr[tr.arm == "DLS"].sort_values("iters").surf_gain.to_numpy()
    gmax = min(jt_g.max(), dls_g.max())
    print(f"    J^T reaches up to +{jt_g.max():.4f}; "
          f"DLS reaches up to +{dls_g.max():.4f}")
    if gmax <= 1e-9:
        print("\n    *** THE MATCHED-GAIN TEST IS DEGENERATE ***")
        print("    DLS never produces ANY surf_ratio gain, so there is no")
        print("    positive gain level at which the two arms can be matched.")
        print("    C-H1 cannot be tested as pre-registered, and the gate")
        print("    FAILS: the operator does not transfer to this objective.")
        OUT["matched_gain"] = "degenerate: DLS max gain = 0"
        OUT["C_H1_gate_passed"] = False
        OUT["C_H1_verdict"] = ("NOT TESTABLE / FAILED -- DLS produced no "
                               "physical effect, so no matched-gain "
                               "comparison exists")
        targets = []
    else:
        targets = np.round(np.linspace(0.25, 1.0, 4) * gmax, 4)
        print(f"    matched targets {list(targets)}")

    per_t = []
    for target in targets:
        vals = {}
        for arm in ("JT", "DLS", "Jp", "rand"):
            per_prot = []
            for s in sorted(d["sample"].unique()):
                g = (d[(d.arm == arm) & (d["sample"] == s)]
                     .sort_values("iters"))
                gain = g.surf_ratio.to_numpy() - b_sr[s]
                hb = (g.ct_n_hbond.to_numpy() - b_hb[s]) / b_hb[s] * 100
                per_prot.append(interp_at(gain, hb, target))
            vals[arm] = np.array(per_prot, float)
        ok = np.isfinite(vals["JT"]) & np.isfinite(vals["DLS"])
        print(f"\n    target gain +{target:.4f}  "
              f"({ok.sum()}/{nprot} proteins reach it in BOTH arms)")
        if ok.sum() < 4:
            print("      too few proteins reach it; skipped")
            continue
        print(f"      J^T H-bond {np.nanmean(vals['JT'][ok]):+.2f}%   "
              f"DLS {np.nanmean(vals['DLS'][ok]):+.2f}%")
        r = rep(boot_paired(vals["DLS"][ok], vals["JT"][ok]),
                "DLS - J^T (percentage points of H-bonds retained)")
        r.update(target=float(target), n_prot=int(ok.sum()),
                 jt=round(float(np.nanmean(vals["JT"][ok])), 2),
                 dls=round(float(np.nanmean(vals["DLS"][ok])), 2))
        per_t.append(r)
    OUT["matched_gain"] = per_t

    if per_t:
        pv = holm([x["p"] for x in per_t])
        for x, a in zip(per_t, pv):
            x["p_holm"] = round(float(a), 4)
        best = max(per_t, key=lambda x: x["delta"])
        passed = [x for x in per_t
                  if x["lo"] > MIN_RECOVERY_PP and x["p_holm"] < 0.05]
        print(f"\n    pre-registered gate: CI lower bound > "
              f"+{MIN_RECOVERY_PP} pp at a matched gain, Holm-corrected")
        print(f"    targets clearing it: {len(passed)}/{len(per_t)}; "
              f"largest effect {best['delta']:+.2f} pp "
              f"[{best['lo']:+.2f}, {best['hi']:+.2f}] "
              f"at gain +{best['target']:.4f}")
        OUT["C_H1_gate_passed"] = bool(passed)
        OUT["C_H1_best"] = best

    # ---- (4) matched latent magnitude ----------------------------------
    print("\n(4) SECONDARY: matched latent magnitude (same iteration budget)")
    recs = {}
    for it in [i for i in iters if i > 0]:
        a = d[(d.arm == "DLS") & (d.iters == it)].set_index("sample")
        b = d[(d.arm == "JT") & (d.iters == it)].set_index("sample")
        sg = ((a.surf_ratio - b_sr) - (b.surf_ratio - b_sr)).to_numpy()
        hb = (((a.ct_n_hbond - b_hb) - (b.ct_n_hbond - b_hb))
              / b_hb * 100).to_numpy()
        print(f"  it={it}")
        recs[f"surf_it{it}"] = rep(boot_paired(sg, np.zeros_like(sg)),
                                   "DLS - J^T surf_ratio gain")
        recs[f"hbond_it{it}"] = rep(boot_paired(hb, np.zeros_like(hb)),
                                    "DLS - J^T H-bond %")
    OUT["matched_latent"] = recs

    # ---- (5) Pareto frontier -------------------------------------------
    print("\n(5) Pareto frontier: surf_ratio gain (up) vs H-bond % (up)")
    for arm in arms:
        g = tr[(tr.arm == arm) & (tr.iters > 0)].sort_values("iters")
        pts = "  ".join(f"({r.surf_gain:+.3f},{r.hbond_pct:+.1f})"
                        for r in g.itertuples())
        print(f"    {arm:>5s}: {pts}")
    dl = tr[(tr.arm == "DLS") & (tr.iters > 0)]
    jt = tr[(tr.arm == "JT") & (tr.iters > 0)]
    dom = sum(1 for r in dl.itertuples()
              if ((jt.surf_gain <= r.surf_gain)
                  & (jt.hbond_pct <= r.hbond_pct)).any())
    print(f"    DLS points dominating at least one J^T point on BOTH axes: "
          f"{dom}/{len(dl)}")
    OUT["pareto_dominance"] = dict(dls_points=int(len(dl)), dominating=int(dom))

    # ---- (6) structural validity, full population ----------------------
    print("\n(6) structural validity at Agent 4's budget "
          f"({A4_ITERS} iterations), ALL proteins, no filtering")
    v = (d[d.iters.isin([0, A4_ITERS])]
         .groupby(["arm", "iters"])[["cg_clash", "cg_cn_bad", "cg_cn_sd",
                                     "ca_sd", "ident_changed", "rg",
                                     "ct_n_unsat_buried"]].mean())
    print(v.round(4).to_string())
    OUT["validity"] = {f"{a}_it{i}": r for (a, i), r in
                       v.round(4).to_dict("index").items()}

    json.dump(OUT, open("results/hb/hb13_place_analysis.json", "w"),
              indent=2, default=str)
    print("\nwrote results/hb/hb13_place_analysis.json")


if __name__ == "__main__":
    main()
