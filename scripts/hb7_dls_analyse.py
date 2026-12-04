"""Stage 2b analysis: P8/P9. lambda is chosen on the validation half of samples
and only then evaluated on the held-out half.

Order matters here and is enforced by the code: the test half is not touched
until `lam_star` is fixed from validation alone.
"""
import json
import sys

import numpy as np
import pandas as pd

RNG = np.random.default_rng(7)
OUT = {}


def boot_diff(df, arm_a, arm_b, value="hit_strict", n=4000):
    tags = df.tag.unique()
    ga = {t: df[(df.tag == t) & (df.arm == arm_a)][value].to_numpy(float)
          for t in tags}
    gb = {t: df[(df.tag == t) & (df.arm == arm_b)][value].to_numpy(float)
          for t in tags}
    out = np.empty(n)
    for b in range(n):
        p = RNG.choice(tags, len(tags), replace=True)
        out[b] = (np.concatenate([ga[t] for t in p]).mean()
                  - np.concatenate([gb[t] for t in p]).mean())
    return out


def main():
    df = pd.read_parquet("results/hb/hb6_dls.parquet")
    meta = json.load(open("results/hb/hb6_meta.json"))
    print(f"{len(df)} decodes, "
          f"{df.groupby(['tag', 'resi']).ngroups} cases, "
          f"{df.tag.nunique()} samples, {meta['n_failures']} failures")
    print("halves:", {k: int(v) for k, v in
                      df.groupby('half').tag.nunique().items()}, "samples")
    OUT["n_decodes"] = int(len(df))
    OUT["n_cases"] = int(df.groupby(["tag", "resi"]).ngroups)
    OUT["n_failures"] = meta["n_failures"]

    lam_arms = [c for c in df.arm.unique() if c.startswith("dls")
                and "rev" not in c]

    # same correctness guard as hb5: the unedited decode must not score a hit
    base = float(df[df.dose == 0].hit_strict.mean())
    print(f"GUARD  dose-0 hit_strict = {base:.4f} (must be ~0)")
    OUT["guard_dose0_hit"] = round(base, 4)
    if base > 0.02:
        print("  *** dose-0 baseline is NOT zero: decode path broken ***")

    d = df[df.dose > 0]

    # ---------------- step 1: select lambda on VALIDATION samples only -------
    val = d[d.half == "valid"]
    sel = (val[val.arm.isin(lam_arms)].groupby("arm")
           .hit_strict.mean().sort_values(ascending=False))
    print("\n=== (1) lambda selection, VALIDATION half only ===")
    print(sel.round(4).to_string())
    lam_star = sel.index[0]
    print(f"    selected: {lam_star}")
    OUT["validation_hit_by_lambda"] = sel.round(4).to_dict()
    OUT["lambda_star"] = lam_star
    print("    (validation also, for reference: "
          f"a0 {val[val.arm == 'a0'].hit_strict.mean():.4f}, "
          f"a1 {val[val.arm == 'a1'].hit_strict.mean():.4f})")

    # ---------------- step 2: evaluate on the HELD-OUT half ------------------
    te = d[d.half == "test"]
    print("\n=== (2) P8 on the HELD-OUT half: DLS vs both endpoints ===")
    rows = []
    for ref in ("a0", "a1"):
        bs = boot_diff(te, lam_star, ref)
        rows.append(dict(contrast=f"{lam_star} - {ref}", delta=bs.mean(),
                         lo=np.percentile(bs, 2.5),
                         hi=np.percentile(bs, 97.5),
                         p=2 * min((bs <= 0).mean(), (bs >= 0).mean())))
    res = pd.DataFrame(rows)
    print(f"    held-out hit rates: {lam_star} "
          f"{te[te.arm == lam_star].hit_strict.mean():.4f}, "
          f"a0 {te[te.arm == 'a0'].hit_strict.mean():.4f}, "
          f"a1 {te[te.arm == 'a1'].hit_strict.mean():.4f}")
    print(res.round(4).to_string(index=False))
    OUT["P8_heldout"] = res.round(5).to_dict("records")
    OUT["P8_heldout_rates"] = {
        a: round(float(te[te.arm == a].hit_strict.mean()), 4)
        for a in [lam_star, "a0", "a1"]}

    # full lambda curve on held-out, for the record (not for selection)
    print("\n    full held-out lambda curve (reported, not used to select):")
    cur = (te[te.arm.isin(lam_arms + ['a0', 'a1'])].groupby("arm")
           .agg(hit=("hit_strict", "mean"), n=("hit_strict", "size"),
                identity=("identity_ok", "mean"),
                clash=("clashes", "mean")).reset_index())
    print(cur.round(4).to_string(index=False))
    OUT["heldout_curve"] = cur.round(4).to_dict("records")

    # ---------------- step 3: P9, the kappa interaction ---------------------
    print("\n=== (3) P9: is the DLS gain concentrated in high-kappa frames? ===")
    med = float(d.kappa.median())
    te = te.copy()
    te["kbin"] = np.where(te.kappa <= med, "well-cond", "ill-cond")
    rows = []
    for kbin, g in te.groupby("kbin"):
        for ref in ("a0", "a1"):
            bs = boot_diff(g, lam_star, ref)
            rows.append(dict(kbin=kbin, contrast=f"{lam_star} - {ref}",
                             n_cases=g.groupby(["tag", "resi"]).ngroups,
                             delta=bs.mean(), lo=np.percentile(bs, 2.5),
                             hi=np.percentile(bs, 97.5)))
    k = pd.DataFrame(rows)
    print(f"    kappa median {med:.2f}")
    print(k.round(4).to_string(index=False))
    OUT["P9_kappa"] = k.round(5).to_dict("records")

    # ---------------- step 4: controls -------------------------------------
    print("\n=== (4) controls, held-out half, dose-averaged ===")
    c = (d[d.half == "test"].groupby("arm")
         .agg(hit=("hit_strict", "mean"), identity=("identity_ok", "mean"),
              clash=("clashes", "mean"), n=("hit_strict", "size"))
         .reset_index())
    print(c[c.arm.isin([lam_star, "a0", "a1", "dls0.1_rev", "random"])]
          .round(4).to_string(index=False))
    OUT["controls"] = c.round(4).to_dict("records")

    # dose-response of the selected arm vs endpoints
    print("\n=== (5) dose-response, held-out half ===")
    piv = (d[(d.half == "test") & (d.arm.isin([lam_star, "a0", "a1"]))]
           .pivot_table(index="dose", columns="arm", values="hit_strict"))
    print(piv.round(4).to_string())
    OUT["dose_response_heldout"] = piv.round(4).to_dict()

    json.dump(OUT, open("results/hb/hb7_dls_analysis.json", "w"), indent=2,
              default=str)
    print("\nwrote results/hb/hb7_dls_analysis.json")


if __name__ == "__main__":
    main()
