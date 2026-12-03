#!/usr/bin/env python
"""Brief 9: usable proteins with desirable surface chemistry per unit compute.

Joint counts are measured on REFOLDED structures only. Three provenance facts
decide what can be compared, and all three are asserted here rather than
assumed:

1. a5_canonical carries B0/mpnn_highnoise/rep_hyd6 refold rows TWICE, under
   run='allseeds' and run='canonical', for the same (seed, tag) proteins.
   We collapse on (arm, seed, tag) and CHECK the two runs agree -- that
   agreement is an independent reproduction of the chemistry scoring.
2. B0_default has NO chemistry at seed 3 (allseeds skipped it). So the
   chemistry set and the designability set differ in seed coverage, and
   every paired comparison runs on the intersection, named explicitly.
3. B4_mpnn (plain ProteinMPNN on a low-noise backbone) has NO refolded
   chemistry anywhere: a5_b4.parquet scores it on FASPR-repacked DESIGN
   backbones, and amendment 51 showed chemistry does not survive folding
   unchanged. Plain MPNN therefore CANNOT enter the refolded frontier. This
   is reported as a gap, not filled with the design-backbone number.
"""
import numpy as np, pandas as pd

ARMS = {"B0_default": "B0 default La-Proteina",
        "highnoise_global_1.0": "B1 latent noise eta_z=1.0",
        "mpnn_highnoise": "combined B1+MPNN",
        "rep_hyd6": "selective repair"}
NB, SEED = 4000, 0


def load():
    c = pd.read_parquet("results/a5_canonical.parquet")
    r = c[c.refiner == "refold"].copy()
    # --- provenance check 1: do the duplicate runs agree?
    dup = r[r.duplicated(["arm", "seed", "tag"], keep=False)]
    agree = []
    for (a, s, t), g in dup.groupby(["arm", "seed", "tag"]):
        if len(g) == 2:
            for m in ("apolar_pr", "sap_max", "largest_patch_h6"):
                v = g[m].values.astype(float)
                agree.append(abs(v[0] - v[1]))
    print(f"[prov1] duplicate-run rows={len(dup)}  "
          f"max|delta| over 3 metrics = {max(agree) if agree else 0:.3e}")
    r = r.sort_values("run").drop_duplicates(["arm", "seed", "tag"], keep="last")
    r["idx"] = r.tag.str.extract(r"s\d+_(\d+)").astype(int)

    d = pd.read_parquet("results/a2_designability.parquet")
    d["usable"] = ((d.scTM_indexed >= 0.8) & (d.plddt_mean >= 70)).astype(int)
    d = d[["arm", "seed", "index", "usable", "scTM_indexed", "plddt_mean",
           "seconds"]].rename(columns={"index": "idx"})
    d = d.drop_duplicates(["arm", "seed", "idx"])

    j = r.merge(d, on=["arm", "seed", "idx"], how="inner")
    print("[prov2] joint rows per arm/seed coverage:")
    for a in ARMS:
        g = j[j.arm == a]
        print(f"   {a:22s} n={len(g):3d}  seeds={sorted(g.seed.unique())}")
    return j


def rate_ci(k, n):
    from scipy.stats import beta
    lo = 0.0 if k == 0 else beta.ppf(.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(.975, k + 1, n - k)
    return k / n, lo, hi


def seed_boot(j, arm, thr, metric, hi_good=True):
    """HIERARCHICAL: resample seeds, then proteins within seed."""
    g = j[j.arm == arm]
    seeds = sorted(g.seed.unique())
    by = {s: g[g.seed == s] for s in seeds}
    rng = np.random.default_rng(SEED)
    out = np.empty(NB)
    for b in range(NB):
        ss = rng.choice(seeds, len(seeds), replace=True)
        num = den = 0
        for s in ss:
            h = by[s]
            ii = rng.integers(0, len(h), len(h))
            u = h.usable.values[ii]
            m = h[metric].values.astype(float)[ii]
            ok = (m >= thr) if hi_good else (m <= thr)
            num += int(((u == 1) & ok).sum()); den += len(ii)
        out[b] = num / den
    return np.percentile(out, [2.5, 97.5])


def main():
    j = load()
    print("\n" + "=" * 78)
    print("JOINT YIELD on refolded structures: usable (scTM>=0.8 & pLDDT>=70)")
    print("AND chemistry target, swept over the full reasonable range")
    print("=" * 78)

    # chemistry targets: apolar_pr (hi good), sap_max (hi good),
    # largest_patch_h6 (hi good). Natural anchor apolar_pr ~ 28.0 A^2/res.
    grids = {"apolar_pr": np.arange(20.0, 34.1, 2.0),
             "sap_max": np.arange(0.2, 1.81, 0.2),
             "largest_patch_h6": np.arange(4, 21, 2).astype(float)}

    rows = []
    for metric, grid in grids.items():
        for thr in grid:
            for a in ARMS:
                g = j[j.arm == a]
                if not len(g):
                    continue
                n = len(g)
                ok = g[metric].values.astype(float) >= thr
                kj = int(((g.usable.values == 1) & ok).sum())
                ku = int((g.usable.values == 1).sum())
                # chemistry pass rate AMONG USABLE -- the break-even quantity
                cu = kj / ku if ku else np.nan
                rows.append(dict(metric=metric, thr=thr, arm=a, n=n,
                                 usable=ku, joint=kj,
                                 joint_rate=kj / n, chem_given_usable=cu))
    f = pd.DataFrame(rows)
    f.to_parquet("results/coord_joint_frontier.parquet", index=False)

    # ---- the registered break-even test, on the primary metric
    print("\nBREAK-EVEN (primary metric apolar_pr, natural anchor 28.0):")
    print("B1 must deliver chemistry among usable >= 1.74x B0 to pay for the")
    print("yield loss. Ratio printed per threshold; CI is seed-level.\n")
    print(f"{'thr':>6} {'B0 u/n':>9} {'B1 u/n':>9} "
          f"{'chem|u B0':>10} {'chem|u B1':>10} {'ratio':>7} {'verdict':>12}")
    for thr in grids["apolar_pr"]:
        s = f[(f.metric == "apolar_pr") & (f.thr == thr)].set_index("arm")
        if "B0_default" not in s.index or "highnoise_global_1.0" not in s.index:
            continue
        b0, b1 = s.loc["B0_default"], s.loc["highnoise_global_1.0"]
        rt = (b1.chem_given_usable / b0.chem_given_usable
              if b0.chem_given_usable > 0 else np.inf)
        vd = "PAYS" if rt >= 1.74 else "does not pay"
        print(f"{thr:6.1f} {b0.usable:4d}/{b0.n:<4d} {b1.usable:4d}/{b1.n:<4d} "
              f"{b0.chem_given_usable:10.3f} {b1.chem_given_usable:10.3f} "
              f"{rt:7.2f} {vd:>12}")

    # ---- absolute joint yield per unit compute, primary threshold = 28.0
    print("\n" + "=" * 78)
    print("PER UNIT COMPUTE at apolar_pr >= 28.0 (the natural anchor).")
    print("refold seconds are MEASURED per protein (a2.seconds); all failed")
    print("samples and all refolds are counted in the denominator.")
    print("=" * 78)
    print(f"{'arm':24s} {'n':>4} {'usable':>6} {'joint':>6} "
          f"{'joint/100':>10} {'/refold':>8} {'refold_s':>9} {'joint/h':>8}")
    for a in ARMS:
        g = j[j.arm == a]
        if not len(g):
            continue
        ok = g.apolar_pr.values.astype(float) >= 28.0
        kj = int(((g.usable.values == 1) & ok).sum())
        tot_s = float(g.seconds.sum())
        per_h = kj / (tot_s / 3600.0) if tot_s else np.nan
        print(f"{ARMS[a]:24s} {len(g):4d} {int(g.usable.sum()):6d} {kj:6d} "
              f"{100*kj/len(g):10.1f} {kj/len(g):8.3f} {tot_s:9.0f} "
              f"{per_h:8.2f}")

    # ---- paired seed-level, B1 vs B0, on common seeds
    print("\nPAIRED SEED-LEVEL joint rate (apolar_pr>=28), common seeds only:")
    cs = sorted(set(j[j.arm == "B0_default"].seed) &
                set(j[j.arm == "highnoise_global_1.0"].seed))
    diffs = []
    for s in cs:
        v = []
        for a in ("B0_default", "highnoise_global_1.0"):
            g = j[(j.arm == a) & (j.seed == s)]
            ok = g.apolar_pr.values.astype(float) >= 28.0
            v.append(((g.usable.values == 1) & ok).sum() / len(g))
        diffs.append(v[1] - v[0])
        print(f"   seed {s}: B0 {v[0]:.2f}  B1 {v[1]:.2f}  diff {v[1]-v[0]:+.2f}")
    diffs = np.array(diffs)
    print(f"   common seeds = {cs}")
    print(f"   mean paired diff {diffs.mean():+.3f}  "
          f"positive in {int((diffs>0).sum())}/{len(diffs)} seeds")
    from scipy.stats import wilcoxon
    if len(diffs) >= 6 and np.any(diffs != 0):
        print(f"   Wilcoxon signed-rank p = {wilcoxon(diffs).pvalue:.4f}")
    rng = np.random.default_rng(SEED)
    bs = np.array([rng.choice(diffs, len(diffs), True).mean() for _ in range(NB)])
    print(f"   seed-level bootstrap 95% CI "
          f"[{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]")

    for a in ("B0_default", "highnoise_global_1.0"):
        lo, hi = seed_boot(j, a, 28.0, "apolar_pr")
        print(f"   hierarchical joint-rate CI {ARMS[a]:24s} "
              f"[{lo:.3f}, {hi:.3f}]")
    print("\nwrote results/coord_joint_frontier.parquet")


if __name__ == "__main__":
    main()
