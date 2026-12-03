#!/usr/bin/env python
"""AGENT 6 / independent check of the Rg-vs-patch confound.

Agent 5 reports rho(Rg, largest patch) = +0.711 across 60 natural proteins at
5.67 patch residues per unit Rg, and concludes that backbone noise inflates the
patch metric through geometry alone while latent noise does not. If so, every
bb* arm's patch number is partly an expansion artifact.

Verified here on 180 naturals (my own patch implementation and my own Rg),
with three things Agent 5's single correlation cannot separate:

  C1 RAW Rg is strongly confounded with chain LENGTH, and largest patch also
     grows with length. A correlation with raw Rg would be mostly a length
     effect wearing a compactness label. Rg/L^0.38 is the shape-only measure;
     report both and partial out L.
  C2 Rg is only a PROXY for the actual mechanism, which is that expansion
     raises RSA and so enlarges the exposed set that patches are drawn from.
     Mean RSA is closer to the mechanism; report the adjustment under both and
     say which carries the effect.
  C3 adjusting for the number of exposed HYDROPHOBIC residues would adjust
     away the finding itself (the deficit IS a count deficit), so that is
     reported as a bound, not as an adjustment.

    .venv/bin/python scripts/a6_rg_confound.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import a6_lib as L  # noqa: E402

RES = Path("results")


def pear(a, b):
    return float(np.corrcoef(np.asarray(a, float), np.asarray(b, float))[0, 1])


def spear(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def partial(a, b, c):
    ra = a - np.polyval(np.polyfit(c, a, 1), c)
    rb = b - np.polyval(np.polyfit(c, b, 1), c)
    return pear(ra, rb)


def main() -> None:
    rep = pd.read_parquet(RES / "a6_reproduce.parquet")
    gv = pd.read_parquet(RES / "a6_gate_validation.parquet")
    # a6_reproduce calls the experimental arm "experimental", a6_gate_validation
    # calls it "crystal"; without this the merge silently keeps AFDB only.
    gv = gv.copy()
    gv["arm"] = gv.arm.replace({"crystal": "experimental"})
    d = rep.merge(gv[["arm", "tag", "rg_norm", "mean_rsa", "L"]],
                  on=["arm", "tag"], suffixes=("", "_g"))
    assert len(d) == len(rep), f"merge lost rows: {len(d)} of {len(rep)}"
    d["rg_raw"] = d.rg_norm * d.L ** 0.38
    nat = d[d.arm != "generated"]
    gen = d[d.arm == "generated"]
    print(f"{len(nat)} naturals, {len(gen)} generated\n")

    print("=== C1: which 'Rg' is the correlation actually about? ===")
    print(f"{'covariate':22s} {'Pearson':>9s} {'Spearman':>9s} "
          f"{'partial | L':>12s}")
    for nm, col in (("raw Rg (A)", "rg_raw"), ("Rg / L^0.38", "rg_norm"),
                    ("chain length L", "L"), ("mean RSA", "mean_rsa")):
        print(f"  {nm:20s} {pear(nat[col], nat.largest_rsa):9.3f} "
              f"{spear(nat[col], nat.largest_rsa):9.3f} "
              f"{partial(nat[col].to_numpy(float), nat.largest_rsa.to_numpy(float), nat.L.to_numpy(float)):12.3f}")
    print(f"\n  Pearson(L, raw Rg) = {pear(nat.L, nat.rg_raw):.3f}   "
          f"Pearson(L, Rg/L^0.38) = {pear(nat.L, nat.rg_norm):.3f}")
    print("  -> a correlation quoted against RAW Rg is mostly length.")

    # Agent 5's exact setup: 60 naturals (30 crystal + 30 afdb), their own data
    try:
        a5 = pd.read_parquet(RES / "a5_proteins.parquet")
        a5n = a5[(a5.source.isin(["crystal", "afdb"])) & (a5.refiner == "none")]
        print(f"\n  Agent 5's own 60 naturals, their columns: "
              f"rho(rg, largest_patch) = {spear(a5n.rg, a5n.largest_patch):.3f}"
              f"  Pearson {pear(a5n.rg, a5n.largest_patch):.3f}  (reported 0.711)")
        sl = np.polyfit(a5n.rg, a5n.largest_patch, 1)[0]
        print(f"  slope on their data = {sl:.2f} patch residues per unit "
              f"Rg/L^0.38 (reported 5.67)")
    except Exception as e:
        print("  a5_proteins unavailable:", e)

    print("\n=== the natural trend, on 180 proteins, Rg/L^0.38 ===")
    x = nat.rg_norm.to_numpy(float); y = nat.largest_rsa.to_numpy(float)
    b1, b0 = np.polyfit(x, y, 1)
    rg_ = np.random.default_rng(3)
    bs = np.array([np.polyfit(x[i], y[i], 1)[0]
                   for i in rg_.integers(0, len(x), (4000, len(x)))])
    print(f"  largest_patch = {b0:.2f} + {b1:.2f} * Rg/L^0.38    slope CI "
          f"[{np.percentile(bs,2.5):.2f}, {np.percentile(bs,97.5):.2f}]"
          f"   R^2 = {pear(x, y)**2:.3f}")

    print("\n=== adjusted deficit: each arm's residual from the natural trend ===")
    print("    (how far below the natural patch size an arm sits AT ITS OWN Rg)")
    a5 = pd.read_parquet(RES / "a5_proteins.parquet")
    arms = a5[a5.refiner == "none"].copy()
    arms["pred_rg"] = b0 + b1 * arms.rg
    # mean-RSA trend, the mechanism-closer covariate
    c1, c0 = np.polyfit(nat.mean_rsa.to_numpy(float), y, 1)
    arms["pred_rsa"] = c0 + c1 * arms.mean_rsa
    print(f"  mean-RSA trend: largest_patch = {c0:.2f} + {c1:.2f} * mean_rsa"
          f"   Pearson {pear(nat.mean_rsa, y):.3f}")
    print(f"\n  {'arm':30s} {'n':>3s} {'Rg':>6s} {'mRSA':>6s} {'patch':>6s} "
          f"{'resid|Rg':>20s} {'resid|RSA':>10s}")
    rows = []
    for a, g in arms.groupby("source"):
        r = (g.largest_patch - g.pred_rg).to_numpy(float)
        m, lo, hi = L.boot_mean(r, seed=8)
        r2 = (g.largest_patch - g.pred_rsa).to_numpy(float)
        print(f"  {a:30s} {len(g):3d} {g.rg.mean():6.3f} "
              f"{g.mean_rsa.mean():6.3f} {g.largest_patch.mean():6.2f} "
              f"{m:+7.2f} [{lo:+.2f}, {hi:+.2f}] {r2.mean():+10.2f}")
        rows.append(dict(arm=a, n=len(g), rg=g.rg.mean(),
                         mean_rsa=g.mean_rsa.mean(),
                         patch=g.largest_patch.mean(), resid_rg=m,
                         lo=lo, hi=hi, resid_rsa=float(r2.mean())))
    pd.DataFrame(rows).to_parquet(RES / "a6_rg_confound.parquet", index=False)

    print("\n=== THE DECISIVE TEST: does backbone noise buy patches only by")
    print("    expanding, while latent noise buys them at constant Rg? ===")
    base = arms[arms.source == "a3_bb0.1_lat0.1_L128"]
    if not len(base):
        base = arms[arms.source == "low"]
    for nm in ("a3_bb0.1_lat0.5_L128", "a3_bb0.1_lat1_L128",
               "a3_bb0.5_lat0.1_L128", "a3_bb0.5_lat1_bbscore1_L64", "high"):
        g = arms[arms.source == nm]
        if not len(g):
            continue
        d_rg = g.rg.mean() - base.rg.mean()
        d_patch = g.largest_patch.mean() - base.largest_patch.mean()
        expl = b1 * d_rg
        knob = ("latent only" if nm.startswith("a3_bb0.1") else
                "BACKBONE noise" if nm.startswith("a3_bb0.5") else "latent only")
        share = 100 * expl / d_patch if abs(d_patch) > 1e-9 else np.nan
        print(f"  {nm:30s} [{knob:14s}] dRg {d_rg:+.3f}  dpatch "
              f"{d_patch:+.2f}  explained by Rg {expl:+.2f} ({share:5.0f}%)  "
              f"residual {d_patch - expl:+.2f}")
    print("\n  C3 bound: adjusting instead for the number of exposed")
    print("  HYDROPHOBIC residues would remove the finding by construction,")
    print("  because the deficit IS a count deficit. Reported, not applied:")
    for a in ("crystal", "afdb", "low", "high"):
        g = arms[arms.source == a]
        if len(g):
            print(f"    {a:10s} largest_patch / n_exposed_hyd = "
                  f"{(g.largest_patch / g.n_exposed_hyd.replace(0, np.nan)).mean():.4f}")


if __name__ == "__main__":
    main()
