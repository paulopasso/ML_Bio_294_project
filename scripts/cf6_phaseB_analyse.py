"""Phase B analysis: is the chemistry physically achievable, and at what cost?

B-H1: a surf_ratio gain comparable to J^T's +0.062 is attainable by side-chain
      conformational change alone, with substantially less collateral damage.
      Supported if some arm reaches >= +0.045 while losing less than half as
      many H-bonds as J^T AT MATCHED ACHIEVED GAIN.
B-H2: ordinary repacking alone does not deliver this objective.

Pre-declared failure mode, carried over from DLS: an arm that preserves
structure because it barely moves is a FAILURE, not a success. Every arm's
physical displacement is reported next to its chemistry gain, and any arm below
10% of J^T's displacement is labelled inactive regardless of its damage
numbers.
"""
import json
import sys

import numpy as np
import pandas as pd

RNG = np.random.default_rng(83)
OUT = {}
MIN_GAIN = 0.045
NAT_EXP, NAT_AFDB = 0.590, 0.649      # EXPLORATORY-overidealisation.md


def paired(a, b, n=4000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    out = np.array([(a[p].mean() - b[p].mean())
                    for p in (RNG.integers(0, len(a), len(a))
                              for _ in range(n))])
    return out


def rep(bs, label):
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


def main():
    t = pd.read_parquet("results/cf/cf5_phaseB.parquet")
    meta = json.load(open("results/cf/cf5_meta.json"))
    nprot = t.prot.nunique()
    print("=== Phase B: is the surface chemistry physically achievable? ===")
    print(f"{nprot} independent proteins | {len(t)} structures | "
          f"{meta['objective_evals']} objective evaluations | "
          f"{meta['seconds']:.0f} s CPU")
    print(f"Fixed: sequence, ALL backbone heavy atoms, length, topology, "
          f"targets, objective.")
    print(f"Search space: discrete chi1/chi2 rotamer wells -- a FLOOR for the "
          f"physical-space family.\n")

    p0 = t[t.arm == "P0"].set_index("prot").sort_index()
    base_sr = p0.surf_ratio
    base_hb = p0.hb_total

    # ---- guard: P0 backbone identity and arm distinctness ---------------
    print(f"GUARD  P0 side-chain RMSD to itself = {p0.rmsd_sc.max():.2e} "
          f"(must be 0)")
    assert p0.rmsd_sc.max() < 1e-9
    fixed_arms = [a for a in ("P2", "P3", "P4", "P5") if a in set(t.arm)]
    bbmax = t[t.arm.isin(fixed_arms)].rmsd_bb.abs().max()
    print(f"GUARD  backbone RMSD across all fixed-backbone arms = "
          f"{bbmax:.2e} A (must be 0 by construction)")
    assert bbmax < 1e-9, "a fixed-backbone arm moved the backbone"
    print(f"GUARD  P1 (latent) backbone RMSD = "
          f"{t[t.arm == 'P1'].rmsd_bb.mean():.4f} A -- it is NOT a "
          f"fixed-backbone method, and that asymmetry is reported\n")

    # ---- the headline table ---------------------------------------------
    print("(1) what each arm achieves (means over proteins; for P3/P5 the "
          "best\n    initialisation at each weight, which is how a local "
          "search is used)")
    rows = []
    for arm in ("P0", "P1", "P2", "P4", "P3", "P5"):
        g = t[t.arm == arm]
        if not len(g):
            continue
        if arm in ("P3", "P5"):
            for w, gw in g.groupby("weight"):
                sel = gw.loc[gw.groupby("prot").obj_score.idxmax()]
                rows.append(_row(f"{arm}(w={w:g})", sel, base_sr, base_hb))
        else:
            rows.append(_row(arm, g.set_index("prot").sort_index(),
                             base_sr, base_hb))
    tab = pd.DataFrame(rows)
    print(tab.round(4).to_string(index=False))
    OUT["headline"] = tab.round(4).to_dict("records")

    print(f"\n    natural references: experimental {NAT_EXP}, "
          f"AFDB {NAT_AFDB}; P0 sits at {base_sr.mean():.4f}")
    print(f"    so the objective's direction is UPWARD, and J^T's +0.062 "
          f"lands at {base_sr.mean() + 0.0621:.4f},")
    print(f"    i.e. still below the experimental value -- not overshooting "
          f"it.")

    # ---- B-H2: does plain repacking do it? ------------------------------
    print("\n(2) B-H2: does ordinary repacking deliver this objective?")
    p2 = t[t.arm == "P2"].set_index("prot").sort_index()
    r = rep(paired(p2.surf_ratio, base_sr), "P2 - P0 surf_ratio gain      ")
    OUT["B_H2"] = r
    v = ("NOT delivered by repacking (as predicted)" if r["hi"] < MIN_GAIN
         else "DELIVERED by plain repacking -- the latent programme was "
              "solving an already-solved problem")
    print(f"    >>> B-H2: {v}")
    OUT["B_H2_verdict"] = v

    # ---- B-H1: best physical arm vs J^T ---------------------------------
    print("\n(3) B-H1 (primary): can physical space match the chemistry?")
    best = None
    for arm in ("P3", "P5"):
        g = t[t.arm == arm]
        for w, gw in g.groupby("weight"):
            sel = gw.loc[gw.groupby("prot").obj_score.idxmax()]
            sel = sel.set_index("prot").sort_index()
            gain = (sel.surf_ratio - base_sr).mean()
            if best is None or gain > best[2]:
                best = (arm, w, gain, sel)
    arm, w, gain, sel = best
    print(f"    strongest physical arm: {arm} at w={w:g}, "
          f"surf_ratio gain {gain:+.4f}")
    recs, pv = {}, []
    recs["gain_vs_P0"] = rep(paired(sel.surf_ratio, base_sr),
                             f"{arm}(w={w:g}) - P0 surf_ratio   ")
    p1 = t[t.arm == "P1"].set_index("prot").sort_index()
    recs["gain_vs_P1"] = rep(paired(sel.surf_ratio, p1.surf_ratio),
                             f"{arm}(w={w:g}) - P1 surf_ratio   ")
    recs["hb_vs_P1"] = rep(paired(
        (sel.hb_total - base_hb) / base_hb * 100,
        (p1.hb_total.to_numpy() - base_hb) / base_hb * 100),
        f"{arm}(w={w:g}) - P1 H-bond %     ")
    pv = [recs[k]["p"] for k in recs]
    for k, adj in zip(recs, holm(pv)):
        recs[k]["p_holm"] = round(float(adj), 4)
    OUT["B_H1"] = recs

    reach = recs["gain_vs_P0"]["lo"] > 0 and gain >= MIN_GAIN
    print(f"\n    reached the pre-registered +{MIN_GAIN} gain: "
          f"{'YES' if reach else 'NO'} ({gain:+.4f})")

    # ---- matched achieved gain -----------------------------------------
    print("\n(4) the comparison that matters: damage at MATCHED achieved gain")
    print("    interpolating each arm's own weight trajectory to J^T's gain")
    p1g = (p1.surf_ratio - base_sr).mean()
    curve = []
    for a2 in ("P3", "P5"):
        for w2, gw in t[t.arm == a2].groupby("weight"):
            s2 = gw.loc[gw.groupby("prot").obj_score.idxmax()]
            s2 = s2.set_index("prot").sort_index()
            curve.append(((s2.surf_ratio - base_sr).mean(),
                          ((s2.hb_total - base_hb) / base_hb * 100).mean(),
                          f"{a2}(w={w2:g})"))
    curve.sort()
    print(f"    J^T:  gain {p1g:+.4f}  H-bonds "
          f"{((p1.hb_total - base_hb) / base_hb * 100).mean():+.2f}%")
    for g_, h_, n_ in curve:
        print(f"    {n_:<12s} gain {g_:+.4f}  H-bonds {h_:+.2f}%")
    OUT["pareto"] = [dict(arm=n_, gain=round(float(g_), 4),
                          hbond_pct=round(float(h_), 2))
                     for g_, h_, n_ in curve]

    reach_pts = [c for c in curve if c[0] >= p1g]
    if reach_pts:
        g_, h_, n_ = min(reach_pts, key=lambda c: c[0])
        p1h = ((p1.hb_total - base_hb) / base_hb * 100).mean()
        print(f"\n    {n_} matches or exceeds J^T's gain ({g_:+.4f} vs "
              f"{p1g:+.4f}) at {h_:+.2f}% H-bonds vs J^T's {p1h:+.2f}%")
        halved = abs(h_) < abs(p1h) / 2
        print(f"    less than half the H-bond loss: "
              f"{'YES' if halved else 'NO'}")
        OUT["matched_gain"] = dict(arm=n_, gain=round(float(g_), 4),
                                   hbond_pct=round(float(h_), 2),
                                   jt_hbond_pct=round(float(p1h), 2),
                                   halved=bool(halved))
    else:
        print(f"\n    NO physical arm reaches J^T's gain of {p1g:+.4f}. "
              f"The matched-gain comparison is one-sided:")
        print(f"    physical space is being compared at a LOWER gain, which "
              f"favours it on damage.")
        OUT["matched_gain"] = None
        halved = False

    # ---- the inactivity guard -------------------------------------------
    print("\n(5) the DLS trap check: is any arm 'safe' only because it is "
          "inactive?")
    p1d = p1.rmsd_sc.mean()
    for arm in ("P2", "P3", "P4", "P5"):
        g = t[t.arm == arm]
        dd = g.rmsd_sc.mean()
        flag = "INACTIVE" if dd < 0.1 * p1d else "active"
        print(f"    {arm:<4s} side-chain RMSD {dd:.4f} A "
              f"({dd / p1d:.2f} x J^T's {p1d:.4f}) -> {flag}")
        OUT.setdefault("activity", {})[arm] = dict(
            rmsd_sc=round(float(dd), 4), rel=round(float(dd / p1d), 3),
            inactive=bool(dd < 0.1 * p1d))

    # ---- structural quality, full population ---------------------------
    print("\n(6) structural quality, every structure, no filtering")
    q = (t.groupby("arm")[["clash", "cn_bad", "unsat", "salt",
                           "exp_hyd_sasa", "largest_patch", "hb_bb-bb",
                           "hb_sc-sc"]].mean())
    print(q.round(4).to_string())
    OUT["quality"] = q.round(4).to_dict("index")

    # ---- per-protein, is it broad? --------------------------------------
    print("\n(7) per-protein gains for the strongest physical arm "
          "(is it broad?)")
    per = (sel.surf_ratio - base_sr)
    print("    " + "  ".join(f"p{i}:{v:+.3f}" for i, v in per.items()))
    print(f"    {(per > 0).sum()}/{len(per)} proteins improve; "
          f"median {per.median():+.4f}")
    OUT["per_protein"] = {int(k): round(float(v), 4) for k, v in per.items()}

    verdict = ("B-H1 SUPPORTED" if reach and halved else
               "B-H1 PARTIAL: gain reached but damage not halved"
               if reach else
               "B-H1 NOT SUPPORTED: the gain is not reachable in this "
               "physical search space")
    print(f"\n>>> {verdict}")
    OUT["B_H1_verdict"] = verdict

    json.dump(OUT, open("results/cf/cf6_phaseB_analysis.json", "w"),
              indent=2, default=str)
    print("\nwrote results/cf/cf6_phaseB_analysis.json")


def _row(name, g, base_sr, base_hb):
    return dict(arm=name,
                surf_ratio=g.surf_ratio.mean(),
                gain=(g.surf_ratio - base_sr).mean(),
                hb_pct=((g.hb_total - base_hb) / base_hb * 100).mean(),
                hb_bb=g["hb_bb-bb"].mean(), hb_scsc=g["hb_sc-sc"].mean(),
                legacy_pct=((g.legacy_hb - base_hb) / base_hb * 100).mean(),
                clash=g.clash.mean(), cn_bad=g.cn_bad.mean(),
                unsat=g.unsat.mean(), rmsd_sc=g.rmsd_sc.mean(),
                rmsd_bb=g.rmsd_bb.mean(),
                exp_hyd=g.exp_hyd_sasa.mean())


if __name__ == "__main__":
    main()
