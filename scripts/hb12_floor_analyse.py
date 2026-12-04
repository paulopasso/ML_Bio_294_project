"""Phase B analysis: is conditioning CAUSALLY responsible for the J^T/J^+ gap?

B-H1: flooring the singular values reduces kappa AND shrinks the J^T - J^+ gap
       toward the +0.038 measured at low kappa in FINDINGS §3.
B-H2: the confound -- if the gap change tracks the map's ACCURACY rather than
       kappa, the two are inseparable and the causal reading fails.

hb9 already established the accuracy side: flooring moves median kappa
5.03 -> 2.00 while held-out R^2 moves only 0.6598 -> 0.6452. This script tests
the decoded endpoint.

The decisive stratification is by the residue's ORIGINAL kappa: flooring can
only act where there were small singular values to raise, so the gap should
collapse in the originally ill-conditioned frames and barely move in the
well-conditioned ones. That differential is what distinguishes a causal
conditioning mechanism from a global side effect of perturbing the map.
"""
import json

import numpy as np
import pandas as pd

RNG = np.random.default_rng(41)
OUT = {}


def boot_gap(df, floor, n=4000):
    """Cluster bootstrap over samples of (J^T - J^+) at one floor."""
    g = df[df.floor == floor]
    tags = g.tag.unique()
    a = {t: g[(g.tag == t) & (g.op == "JT")].hit_strict.to_numpy(float)
         for t in tags}
    b = {t: g[(g.tag == t) & (g.op == "Jp")].hit_strict.to_numpy(float)
         for t in tags}
    out = np.empty(n)
    for i in range(n):
        p = RNG.choice(tags, len(tags), replace=True)
        out[i] = (np.concatenate([a[t] for t in p]).mean()
                  - np.concatenate([b[t] for t in p]).mean())
    return out


def boot_gap_diff(df, f_hi, f_lo, n=4000):
    """Did the GAP itself change between two floors? Paired over samples."""
    tags = df.tag.unique()
    store = {}
    for t in tags:
        d = df[df.tag == t]
        row = []
        for f in (f_hi, f_lo):
            x = d[(d.floor == f) & (d.op == "JT")].hit_strict.to_numpy(float)
            y = d[(d.floor == f) & (d.op == "Jp")].hit_strict.to_numpy(float)
            row.append((x, y))
        store[t] = row
    out = np.empty(n)
    for i in range(n):
        p = RNG.choice(tags, len(tags), replace=True)
        gaps = []
        for f_i in (0, 1):
            x = np.concatenate([store[t][f_i][0] for t in p])
            y = np.concatenate([store[t][f_i][1] for t in p])
            gaps.append(x.mean() - y.mean())
        out[i] = gaps[0] - gaps[1]       # gap at f_hi minus gap at f_lo
    return out


def main():
    df = pd.read_parquet("results/hb/hb10_floor.parquet")
    meta = json.load(open("results/hb/hb10_meta.json"))
    ncase = df.groupby(["tag", "resi"]).ngroups
    print("=== Phase B: causal test of the conditioning account ===")
    print(f"{len(df)} decodes, {ncase} cases, {df.tag.nunique()} samples, "
          f"{meta['n_failures']} failures")

    base = float(df[df.dose == 0].hit_strict.mean())
    print(f"GUARD  dose-0 hit_strict = {base:.4f} (must be ~0)")
    assert base <= 0.02
    OUT.update(n_decodes=int(len(df)), n_cases=int(ncase),
               n_samples=int(df.tag.nunique()), guard_dose0=round(base, 4))

    d = df[df.dose > 0].copy()
    floors = sorted(d.floor.unique())

    # ---- (1) kappa achieved, and the gap, at each floor -----------------
    print("\n(1) the manipulation and its effect on the decoded gap")
    rows = []
    for f in floors:
        g = d[d.floor == f]
        bs = boot_gap(d, f)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append(dict(
            floor=f, kappa_med=g.kappa_floored.median(),
            JT=g[g.op == "JT"].hit_strict.mean(),
            Jp=g[g.op == "Jp"].hit_strict.mean(),
            gap=bs.mean(), lo=lo, hi=hi))
    t = pd.DataFrame(rows)
    print(t.round(4).to_string(index=False))
    OUT["by_floor"] = t.round(4).to_dict("records")

    g0 = t[t.floor == 0.0].iloc[0]
    g5 = t[t.floor == 0.5].iloc[0]
    print(f"\n    gap at the original map (floor 0.0): {g0.gap:+.4f}")
    print(f"    gap at the strongest floor (0.5, kappa=2): {g5.gap:+.4f}")
    bs = boot_gap_diff(d, 0.0, 0.5)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    print(f"    CHANGE in the gap: {bs.mean():+.4f} "
          f"95% CI [{lo:+.4f}, {hi:+.4f}] p={p:.4g}")
    frac = 1 - g5.gap / g0.gap if g0.gap else np.nan
    print(f"    fraction of the gap removed by flooring alone: {frac:.1%}")
    OUT["gap_change_0_to_0.5"] = dict(delta=round(float(bs.mean()), 4),
                                      lo=round(float(lo), 4),
                                      hi=round(float(hi), 4),
                                      p=float(f"{p:.4g}"),
                                      frac_removed=round(float(frac), 4))

    # ---- (2) THE differential test, by original kappa -------------------
    print("\n(2) the differential test: flooring should act ONLY where there")
    print("    were small singular values to raise.")
    med = d.kappa_orig.median()
    d["kbin"] = np.where(d.kappa_orig <= med, "well-cond(orig)",
                         "ill-cond(orig)")
    rows = []
    for kb_, g in d.groupby("kbin"):
        for f in floors:
            bs = boot_gap(g, f)
            rows.append(dict(kbin=kb_, floor=f,
                             kappa_med=g[g.floor == f].kappa_floored.median(),
                             gap=bs.mean(),
                             lo=np.percentile(bs, 2.5),
                             hi=np.percentile(bs, 97.5)))
    kt = pd.DataFrame(rows)
    print(f"    original kappa median = {med:.2f}")
    print(kt.round(4).to_string(index=False))
    OUT["by_floor_and_origkappa"] = kt.round(4).to_dict("records")

    print("\n    change in the gap from floor 0.0 to 0.5, within each stratum:")
    diffs = {}
    for kb_, g in d.groupby("kbin"):
        bs = boot_gap_diff(g, 0.0, 0.5)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"      {kb_:>18s}: {bs.mean():+.4f} "
              f"95% CI [{lo:+.4f}, {hi:+.4f}]")
        diffs[kb_] = dict(delta=round(float(bs.mean()), 4),
                          lo=round(float(lo), 4), hi=round(float(hi), 4))
    OUT["gap_change_by_origkappa"] = diffs

    # ---- (3) does flooring hurt J^T? (it should not) --------------------
    print("\n(3) flooring's effect on each operator separately")
    sep = (d.groupby(["floor", "op"]).hit_strict.mean().unstack()
           .assign(ratio=lambda x: x.JT / x.Jp))
    print(sep.round(4).to_string())
    OUT["per_operator"] = sep.round(4).to_dict("index")
    print("    (the prediction: J^T roughly flat, J^+ rising -- flooring")
    print("     repairs the operator that small singular values were hurting)")

    # ---- (4) dose-response, for completeness ---------------------------
    print("\n(4) dose-response by floor and operator")
    piv = df.pivot_table(index="dose", columns=["op", "floor"],
                         values="hit_strict")
    print(piv.round(3).to_string())
    OUT["dose_response"] = {str(k): v for k, v in piv.round(4).to_dict().items()}

    # ---- verdict --------------------------------------------------------
    ill = diffs.get("ill-cond(orig)", {})
    well = diffs.get("well-cond(orig)", {})
    causal = (ill.get("lo", 0) > 0 and
              abs(ill.get("delta", 0)) > abs(well.get("delta", 0)))
    v = ("B-H1 SUPPORTED: flooring shrinks the gap, and does so "
         "differentially in the originally ill-conditioned frames"
         if causal else
         "B-H1 NOT SUPPORTED on the decoded endpoint")
    print(f"\n>>> {v}")
    OUT["B_H1_verdict"] = v

    json.dump(OUT, open("results/hb/hb12_floor_analysis.json", "w"),
              indent=2, default=str)
    print("\nwrote results/hb/hb12_floor_analysis.json")


if __name__ == "__main__":
    main()
