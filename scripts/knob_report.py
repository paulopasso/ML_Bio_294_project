#!/usr/bin/env python
"""Report the knob experiments from their measurement files.

Measurement is slow (an AE encode and a batched decode per residue) and
reporting is instant, so they are separate steps. This is the authoritative
reporter: it writes the CSV artifacts the README cites, and it is the thing to
re-run after changing a threshold, adding a stratification, or arguing about
which contrast is the fair one -- none of which should cost another two hours
of decoding.

It also merges measurement files, because the generated and real halves of the
chi1 experiment are run as separate processes (they share no state, and the
real half does not need the sample bank to exist).

Every rate is reported with its matched null and a z against it. A bare hit
rate is not evidence: chi1 has three states, so ~0.33 is free, and any large
latent perturbation changes the decoded side chain somehow.

    python scripts/knob_report.py
    python scripts/knob_report.py --chi1 'results/knob_chi1*.parquet'
"""
from __future__ import annotations

import argparse
import glob
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from laprot import knob

pd.set_option("display.width", 200)


def load_many(pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(pattern))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    print(f"  loaded {len(df):,} rows from {len(files)} file(s): "
          + ", ".join(Path(f).name for f in files))
    return df


def mcnemar(a_hit, b_hit):
    """Exact paired test for two arms measured on the SAME units.

    The direction and random arms are applied to the same residue-transitions,
    so they are paired and an unpaired two-proportion z throws the pairing
    away. Returns (b, c, p): b = units where direction hit and random missed,
    c = the reverse.
    """
    from scipy.stats import binomtest
    a = np.asarray(a_hit, bool)
    b_ = np.asarray(b_hit, bool)
    b = int((a & ~b_).sum())
    c = int((~a & b_).sum())
    if b + c == 0:
        return b, c, 1.0
    return b, c, float(binomtest(b, b + c, 0.5).pvalue)


def cluster_boot(values, clusters, n_boot=4000, alpha=0.05, seed=0,
                 hierarchical=True):
    """Bootstrap CI that resamples CLUSTERS, not rows.

    Residues inside one protein share a fold, a composition and a global
    frame, so resampling rows treats correlated observations as independent
    and returns an interval that is too narrow. `hierarchical` additionally
    resamples rows within each drawn cluster, which is the conservative
    choice and the one worth quoting.
    """
    v = np.asarray(values, float)
    cl = np.asarray(clusters)
    ok = ~np.isnan(v)
    v, cl = v[ok], cl[ok]
    if len(v) < 2:
        return (np.nan, np.nan)
    groups = [v[cl == g] for g in pd.unique(cl)]
    rng = np.random.default_rng(seed)
    K = len(groups)
    means = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, K, K)
        if hierarchical:
            rows = np.concatenate([
                rng.choice(groups[j], size=len(groups[j]), replace=True)
                for j in pick])
        else:
            rows = np.concatenate([groups[j] for j in pick])
        means[i] = rows.mean()
    return tuple(np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def design_effect(values, clusters):
    """(ICC, design effect, effective n) for a clustered binary outcome.

    deff > 1 means the pooled n overstates the information available. It is
    the number that says whether a clustered interval is needed at all.
    """
    v = np.asarray(values, float)
    cl = np.asarray(clusters)
    ok = ~np.isnan(v)
    v, cl = v[ok], cl[ok]
    n, K = len(v), len(pd.unique(cl))
    if K < 2 or n <= K:
        return np.nan, np.nan, n
    sizes = np.array([(cl == g).sum() for g in pd.unique(cl)], float)
    gm = np.array([v[cl == g].mean() for g in pd.unique(cl)])
    grand = v.mean()
    msb = (sizes * (gm - grand) ** 2).sum() / (K - 1)
    msw = sum(((v[cl == g] - gm[i]) ** 2).sum()
              for i, g in enumerate(pd.unique(cl))) / (n - K)
    m = sizes.mean()
    icc = (msb - msw) / (msb + (m - 1) * msw) if (msb + (m - 1) * msw) > 0 else 0.0
    # A negative ICC means clusters are more alike than chance, which carries
    # no penalty -- but it would drive deff below 1 and make the "effective n"
    # exceed the real n, which is nonsense. Clamp at 1: clustering can cost
    # information, never manufacture it.
    deff = max(1.0 + (m - 1) * icc, 1.0)
    return float(icc), float(deff), float(n / deff)


def cmh_equivalence(df, strata, group, outcome="hit", alpha=0.10):
    """Mantel-Haenszel risk difference between two groups, stratified.

    Why this and not a paired test over per-cell RATES: when most cells
    saturate at 1.000 the per-cell differences are exactly zero, a signed-rank
    test discards them, and the test ends up running on a handful of ranks
    where it cannot reach significance at any effect size. Stratifying keeps
    the within-cell n.

    Returns (rd, se, lo, hi, margin) where `margin` is the smallest
    equivalence bound supported at this alpha -- the honest way to report a
    null, since "no difference detected" is not "no difference".
    """
    gs = sorted(df[group].unique())
    if len(gs) != 2:
        return (np.nan,) * 5
    num, var, wsum = 0.0, 0.0, 0.0
    for _k, g in df.groupby(strata):
        a = g[g[group] == gs[0]][outcome].to_numpy(float)
        b = g[g[group] == gs[1]][outcome].to_numpy(float)
        n1, n2 = len(a), len(b)
        if n1 < 1 or n2 < 1:
            continue
        w = n1 * n2 / (n1 + n2)
        p1, p2 = a.mean(), b.mean()
        num += w * (p1 - p2)
        wsum += w
        var += w ** 2 * (p1 * (1 - p1) / max(n1, 1) + p2 * (1 - p2) / max(n2, 1))
    if wsum == 0:
        return (np.nan,) * 5
    rd = num / wsum
    se = np.sqrt(var) / wsum
    from scipy.stats import norm
    zc = norm.ppf(1 - alpha / 2)
    return rd, se, rd - zc * se, rd + zc * se, abs(rd) + zc * se


def rule_of_three(k, n, conf=0.95):
    """Upper bound on a rate when k events were observed out of n.

    Zero observed events is not a rate of zero: with 0/1496 the 95% upper
    bound is about 0.2%. Reporting "exactly 0.000" claims more than the data.
    """
    from scipy.stats import beta
    if n == 0:
        return np.nan
    return float(beta.ppf(conf, k + 1, n - k)) if k < n else 1.0


def bh(pvals):
    """Benjamini-Hochberg q-values, for the per-cell tables only."""
    p = np.asarray(pvals, float)
    ok = ~np.isnan(p)
    q = np.full(len(p), np.nan)
    pp = p[ok]
    order = np.argsort(pp)
    m = len(pp)
    adj = np.empty(m)
    run = 1.0
    for rank in range(m - 1, -1, -1):
        run = min(run, pp[order[rank]] * m / (rank + 1))
        adj[order[rank]] = run
    q[ok] = adj
    return q


def contrast(df, keys, rate="hit") -> pd.DataFrame:
    """direction vs random at matched dose, with a bootstrap CI and a z."""
    out = []
    for k, g in df.groupby(keys):
        a, b = g[g.arm == "direction"][rate], g[g.arm == "random"][rate]
        if not len(a) or not len(b):
            continue
        lo, hi = knob.boot_ci(a.to_numpy(float))
        row = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        row.update(n=len(a), direction=a.mean(), lo=lo, hi=hi,
                   random=b.mean(),
                   z=knob.two_prop_z(a.sum(), len(a), b.sum(), len(b)))
        # The two arms are measured on the SAME residue-transitions, so the
        # comparison is paired and the unpaired z above discards the pairing.
        # McNemar is the correct test; it is reported alongside, not instead,
        # so the two can be compared.
        unit = ["population", "sample", "resi", "transition"]
        unit = [c for c in unit if c in g.columns]
        if unit:
            pa = g[g.arm == "direction"].set_index(unit)[rate]
            pb = g[g.arm == "random"].set_index(unit)[rate]
            j = pa.align(pb, join="inner")
            if len(j[0]):
                nb, nc, pv = mcnemar(j[0], j[1])
                row.update(mcn_b=nb, mcn_c=nc, mcn_p=pv)
        if "sample" in g.columns:
            clo, chi = cluster_boot(a.to_numpy(float),
                                    g[g.arm == "direction"]["sample"])
            icc, deff, neff = design_effect(a.to_numpy(float),
                                            g[g.arm == "direction"]["sample"])
            row.update(cl_lo=clo, cl_hi=chi, icc=icc, deff=deff, n_eff=neff)
        out.append(row)
    return pd.DataFrame(out)


def dose_selected(df, rate="hit") -> pd.DataFrame:
    """Each arm at its OWN best dose -- the honest null for a selected dose.

    Quoting the direction arm at the dose that suits it while quoting the null
    at that same dose is not a fair comparison: the direction arm has been
    allowed a choice the null has not. Three statistics, increasingly strict:

      fixed        both arms at the direction arm's operating dose
      own best     each arm at the single dose that maximises it
      per unit     each arm at the best dose for each residue-transition

    The third is the most pessimistic framing available and is included
    because it can only help a reader trust the first two. Measured, the gap
    survives all three -- the per-unit version WIDENS it, because the
    direction arm reaches nearly every residue at some dose while the null's
    per-residue maximum stays low.
    """
    unit = [c for c in ("population", "sample", "resi", "transition")
            if c in df.columns]
    rows = []
    for pop, g in (df.groupby("population") if "population" in df
                   else [("all", df)]):
        d = g[g.arm == "direction"]
        r = g[g.arm == "random"]
        if not len(d) or not len(r):
            continue
        by_dose_d = d.groupby("dose")[rate].mean()
        by_dose_r = r.groupby("dose")[rate].mean()
        best_d, best_r = by_dose_d.idxmax(), by_dose_r.idxmax()
        row = dict(population=pop, n=int((d.dose == best_d).sum()),
                   dose_dir=best_d, dose_rnd=best_r,
                   fixed_dir=by_dose_d[best_d], fixed_rnd=by_dose_r[best_d],
                   own_dir=by_dose_d[best_d], own_rnd=by_dose_r[best_r])
        row["fixed_gap"] = row["fixed_dir"] - row["fixed_rnd"]
        row["own_gap"] = row["own_dir"] - row["own_rnd"]
        if unit:
            pu_d = d.groupby(unit)[rate].max()
            pu_r = r.groupby(unit)[rate].max()
            row.update(unit_dir=pu_d.mean(), unit_rnd=pu_r.mean(),
                       unit_gap=pu_d.mean() - pu_r.mean())
        rows.append(row)
    return pd.DataFrame(rows)


def report_chi1(pattern: str, out: Path) -> None:
    print("\n" + "=" * 72)
    print("CHI1 STEERING")
    print("=" * 72)
    df = load_many(pattern)
    if df.empty:
        print("  no measurements found")
        return
    if "hit" not in df:
        df["hit"] = df.new_state == df.target

    sel = dose_selected(df)
    if not sel.empty:
        print("\n--- the null at its own best dose, not at the direction "
              "arm's ---")
        print(sel.round(4).to_string(index=False))
        print("  Doses are matched by EUCLIDEAN norm, which is the "
              "conservative choice: a fitted direction carries about 0.89x "
              "the Mahalanobis length of a random one per unit step, so the "
              "null is if anything over-dosed. Dose 6 is not a curve peak -- "
              "it is the median distance from source to target class mean in "
              "source-spread units (5.98), i.e. the a-priori 'arrive at the "
              "target centroid' dose.")
    df["clash"] = df.clashes > 0

    n_res = df.groupby(["population", "sample", "resi"]).ngroups
    print(f"  {n_res:,} residues, "
          f"{df.groupby(['population','sample']).ngroups:,} proteins, "
          f"{df.groupby(['population','sample','resi','transition']).ngroups:,} "
          f"residue-transitions")
    print("  per population: " + ", ".join(
        f"{p}={g.groupby(['sample','resi','transition']).ngroups}"
        for p, g in df.groupby("population")))

    summ = (df.groupby(["population", "frame", "latent", "arm", "dose"])
              .agg(n=("hit", "size"), hit=("hit", "mean"),
                   identity=("identity_ok", "mean"), clash=("clash", "mean"),
                   adj=("adj_clashes", "mean"), cacb=("cacb", "mean"),
                   min_nb=("min_nb", "mean"), bb_shift=("bb_shift", "mean"))
              .reset_index())
    summ.to_csv(out / "knob_chi1_summary.csv", index=False)
    print("\n--- dose response ---")
    print(summ.round(4).to_string(index=False))

    c = contrast(df, ["population", "frame", "latent", "dose"])
    c.to_csv(out / "knob_chi1_contrast.csv", index=False)
    print("\n--- direction vs matched-norm random ---")
    print(c.round(4).to_string(index=False))

    print("\n--- GEN vs REAL at the operating dose (canonical, dose 6) ---")
    d6 = df[(df.dose == 6) & (df.frame == "canon") & (df.arm == "direction")]
    if len(d6):
        for p, g in d6.groupby("population"):
            lo, hi = knob.boot_ci(g.hit.to_numpy(float))
            print(f"  {p:5s} {g.hit.mean():.4f} [{lo:.4f}, {hi:.4f}] (n={len(g)})")
        if d6.population.nunique() == 2:
            a = d6[d6.population == "gen"].hit
            b = d6[d6.population == "real"].hit
            print(f"  gen vs real: z = "
                  f"{knob.two_prop_z(a.sum(), len(a), b.sum(), len(b)):+.3f} "
                  f"(a null here is the claim: generated latents are no harder)")
        # composition-matched: LD1's residue-type mix differs from native, so
        # the pooled comparison mixes a population effect with a type-mix one
        # A paired test over per-cell RATES is the wrong instrument here, and
        # the earlier version of this report used one. When most cells
        # saturate at 1.000 their differences are exactly zero, a signed-rank
        # test DISCARDS zero differences, and it ends up running on a handful
        # of ranks where the minimum attainable p can exceed 0.05 -- the test
        # then cannot reject at any effect size, and its large p-value is an
        # artefact of saturation rather than evidence of equivalence.
        # Stratified Mantel-Haenszel keeps the within-cell n, and the honest
        # summary of a null is an equivalence BOUND, not "indistinguishable".
        cells = d6.groupby(["aa3", "transition", "population"]).hit.mean().unstack()
        if {"gen", "real"}.issubset(cells.columns):
            both = cells.dropna()
            tied = int((both["gen"] == both["real"]).sum())
            print(f"  {len(both)} shared (type, transition) cells, of which "
                  f"{tied} are exactly tied -- which is why a signed-rank test "
                  f"over cell rates would have almost no power here")
        d6s = d6[d6.aa3.notna()].copy()
        d6s["cell"] = d6s.aa3.astype(str) + ":" + d6s.transition.astype(str)
        rd, se, lo, hi, margin = cmh_equivalence(d6s, "cell", "population")
        if not np.isnan(rd):
            print(f"  Mantel-Haenszel stratified difference "
                  f"(gen - real) = {rd:+.4f} (SE {se:.4f}), "
                  f"90% CI [{lo:+.4f}, {hi:+.4f}]")
            print(f"  => equivalent to within {margin * 100:.1f} percentage "
                  f"points; differences smaller than that are NOT ruled out")

    print("\n--- does the frame matter? (direction arm) ---")
    fr = (df[df.arm == "direction"].groupby(["population", "frame", "latent", "dose"])
            .hit.agg(["size", "mean"]).reset_index())
    print(fr[fr.dose.isin([4.0, 6.0])].round(4).to_string(index=False))

    print("\n--- LD1's own z vs the AE's re-encoding of the same structure ---")
    g = df[(df.population == "gen") & (df.frame == "raw")
           & (df.arm == "direction")]
    if len(g):
        print(g.groupby(["latent", "dose"]).hit.agg(["size", "mean"])
               .round(4).to_string())
        # This comparison used to be printed as evidence that the canonical
        # result is not secretly about the AE's reading of the structure. That
        # inference is invalid and the retraction belongs here rather than in
        # a commit message. In the raw frame BOTH arms sit at the random null,
        # so the test is run on a direction-vs-random signal of ~0.04 and was
        # being used to license a canonical result whose signal is ~0.95 -- a
        # twentyfold larger effect it has no power to speak to.
        # Worse, the canonical arm cannot carry LD1's latent at all:
        # Knob.canonical_view re-encodes the decoded structure, so z_ld1 is
        # never an argument and zeroing it changes the edited latent by
        # exactly 0. The canonical chi1 result is about LD1-generated
        # STRUCTURES via an AE re-encode, not about LD1's latents.
        raw_sig = (g[g.latent == "ld1"].hit.mean()
                   - df[(df.population == "gen") & (df.frame == "raw")
                        & (df.arm == "random")].hit.mean())
        can = df[(df.population == "gen") & (df.frame == "canon")]
        can_sig = (can[can.arm == "direction"].hit.mean()
                   - can[can.arm == "random"].hit.mean())
        print(f"  raw-frame signal (direction - random): {raw_sig:+.4f}")
        print(f"  canonical-frame signal:                {can_sig:+.4f}")
        print("  These two arms answer DIFFERENT questions. The raw arm edits "
              "LD1's own latent; the canonical arm edits an AE re-encode of "
              "the decoded structure, in which LD1's latent is not read at "
              "all. A null in the raw arm therefore says nothing about the "
              "canonical result, and the canonical result must NOT be "
              "described as steering LD1's latents.")

    print("\n--- length dependence (generated, canonical) ---")
    gl = df[(df.population == "gen") & (df.frame == "canon")]
    if len(gl):
        t = (gl[gl.dose == 6].groupby(["L", "arm"])
               .agg(n=("hit", "size"), hit=("hit", "mean"),
                    identity=("identity_ok", "mean"), clash=("clash", "mean"),
                    min_nb=("min_nb", "mean")).reset_index())
        t.to_csv(out / "knob_chi1_length.csv", index=False)
        print(t.round(4).to_string(index=False))
        print("  (directions were fitted on proteins of 40-320 residues; "
              "L=300 is the extrapolation test)")

    print("\n--- crowding: where the damage concentrates (dose 6) ---")
    d = df[(df.dose == 6) & (df.frame == "canon") & (df.arm == "direction")]
    if len(d):
        t = (d.assign(crowded=d.crowd >= 5).groupby(["population", "crowded"])
              .agg(n=("hit", "size"), hit=("hit", "mean"),
                   clash=("clash", "mean"), adj=("adj_clashes", "mean"),
                   min_nb=("min_nb", "mean")).reset_index())
        t.to_csv(out / "knob_chi1_crowding.csv", index=False)
        print(t.round(4).to_string(index=False))
        base = df[(df.dose == 0) & (df.frame == "canon")]
        if len(base):
            b = base.assign(crowded=base.crowd >= 5).groupby(
                ["population", "crowded"]).clash.mean()
            print("\n  clash rate BEFORE any edit (dose 0), the baseline the "
                  "above must be read against:")
            print("  " + b.round(4).to_string().replace("\n", "\n  "))

    print("\n--- per residue type and transition (canonical, dose 6) ---")
    if len(d6):
        # Per-cell claims need a multiplicity correction and most of these
        # cells are tiny: a cell with n <= 2 cannot reach significance even at
        # a hit rate of 1.000 against 0.000, so an entry of "1.00" there is
        # not evidence of control for that residue type.
        from scipy.stats import fisher_exact
        dd = df[(df.dose == 6) & (df.frame == "canon")]
        rows = []
        for keys, g in dd.groupby(["population", "aa3", "transition"]):
            a = g[g.arm == "direction"].hit
            b = g[g.arm == "random"].hit
            if not len(a) or not len(b):
                continue
            tab = [[int(a.sum()), int((~a.astype(bool)).sum())],
                   [int(b.sum()), int((~b.astype(bool)).sum())]]
            try:
                pv = fisher_exact(tab, alternative="greater")[1]
            except ValueError:
                pv = np.nan
            rows.append(dict(population=keys[0], aa3=keys[1],
                             transition=keys[2], n=len(a), hit=a.mean(),
                             random=b.mean(), p=pv))
        t = pd.DataFrame(rows)
        if len(t):
            t["q"] = bh(t.p.to_numpy())
            t["survives_bh"] = t.q < 0.05
            t = t.sort_values("q")
            t.to_csv(out / "knob_chi1_bytype.csv", index=False)
            print(t.round(4).head(20).to_string(index=False))
            print(f"  {int(t.survives_bh.sum())} of {len(t)} per-cell "
                  f"comparisons survive Benjamini-Hochberg at FDR 5%; "
                  f"{int((t.n <= 2).sum())} cells have n <= 2 and are "
                  f"unresolvable at any effect size")
            print("  (multiplicity does NOT touch the pooled headline above -- "
                  "it bears only on these per-cell entries)")


def report_identity(path: Path, out: Path) -> None:
    print("\n" + "=" * 72)
    print("IDENTITY STEERING")
    print("=" * 72)
    if not path.exists():
        print("  no measurements found")
        return
    df = pd.read_parquet(path)
    df["clash"] = df.clashes > 0
    print(f"  {len(df):,} rows, "
          f"{df.groupby(['population','sample','resi']).ngroups:,} residues")

    summ = (df.groupby(["population", "frame", "arm", "t"])
              .agg(n=("hit", "size"), hit=("hit", "mean"),
                   clash=("clash", "mean"), cacb=("cacb", "mean"),
                   min_nb=("min_nb", "mean"), bb_shift=("bb_shift", "mean"))
              .reset_index())
    summ.to_csv(out / "knob_identity_summary.csv", index=False)
    print("\n--- dose response (t=1 lands on the target island centroid) ---")
    print(summ.round(4).to_string(index=False))

    c = contrast(df, ["population", "frame", "t"])
    c.to_csv(out / "knob_identity_contrast.csv", index=False)
    print("\n--- direction vs matched-norm random ---")
    print(c.round(4).to_string(index=False))

    d1 = df[(df.arm == "direction") & (df.t == 1.0)]
    if not len(d1):
        return
    print("\n--- the substitution-chemistry hypothesis ---")
    print(d1.groupby(["population", "frame", "partner"])
            .agg(n=("hit", "size"), hit=("hit", "mean"),
                 clash=("clash", "mean"), gap=("gap", "mean"))
            .round(4).to_string())

    print("\n  gap-matched (partners are CLOSER, and closer is easier):")
    rows = []
    for (pop, fr), g in d1.groupby(["population", "frame"]):
        pg = g[g.partner].gap
        if not len(pg):
            continue
        lo, hi = float(pg.min()), float(pg.max())
        m = g[(~g.partner) & g.gap.between(lo, hi)]
        rows.append(dict(population=pop, frame=fr, n_partner=int(g.partner.sum()),
                         partner=g[g.partner].hit.mean(), gap_lo=lo, gap_hi=hi,
                         n_arb=len(m), arbitrary=m.hit.mean() if len(m) else np.nan))
    gm = pd.DataFrame(rows)
    gm.to_csv(out / "knob_identity_partner.csv", index=False)
    print("  " + gm.round(4).to_string(index=False).replace("\n", "\n  "))

    print("\n  within source type (removes the type-mix confound):")
    from scipy.stats import wilcoxon
    for (pop, fr), g in d1.groupby(["population", "frame"]):
        diffs = []
        for _src, h in g.groupby("src"):
            p, a = h[h.partner].hit, h[~h.partner].hit
            if len(p) >= 2 and len(a) >= 2:
                diffs.append(p.mean() - a.mean())
        if diffs:
            try:
                pv = wilcoxon(diffs).pvalue
            except ValueError:
                pv = np.nan
            print(f"    {pop}/{fr}: {np.mean(diffs):+.4f} +- "
                  f"{np.std(diffs) / np.sqrt(len(diffs)):.4f} over "
                  f"{len(diffs)} source types, Wilcoxon p={pv:.3f}")

    print("\n  structural cost: chemistry, or just volume?")
    t = (d1.assign(size=np.where(d1.bigger, "to larger", "to smaller/equal"))
           .groupby(["size", "partner"])
           .agg(n=("clash", "size"), clash=("clash", "mean"),
                min_nb=("min_nb", "mean"), hit=("hit", "mean")).reset_index())
    t.to_csv(out / "knob_identity_volume.csv", index=False)
    print("  " + t.round(4).to_string(index=False).replace("\n", "\n  "))

    probe = out / "knob_identity_probe.csv"
    if probe.exists():
        pr = pd.read_csv(probe)
        tot = int(pr.n.sum())
        print(f"\n--- probe transfer: a LINEAR identity probe trained on real "
              f"GLOBAL-frame latents, scored on LD1's generated z: "
              f"{(pr.acc * pr.n).sum() / tot:.4f} ({tot:,} residues) ---")


def report_composition(path: Path, out: Path) -> None:
    print("\n" + "=" * 72)
    print("COMPOSITION CORRECTION (the application)")
    print("=" * 72)
    if not path.exists():
        print("  no measurements found")
        return
    df = pd.read_parquet(path)
    print(f"  {df['sample'].nunique()} samples, "
          f"{df.groupby('sample').L.first().sum():,} residues, "
          f"{df[df.arm == 'transport'].n_edits.mean():.1f} edits per protein")

    g = (df.groupby(["arm", "t"])
           .agg(n=("tvd", "size"), tvd=("tvd", "mean"),
                plan_hit=("plan_hit", "mean"), collateral=("collateral", "mean"),
                clash_ed=("clash_edited", "mean"),
                clash_oth=("clash_other", "mean"), drift=("drift", "mean"),
                trp=("n_trp", "mean"), cys=("n_cys", "mean"),
                ser=("n_ser", "mean"), glu=("n_glu", "mean"))
           .reset_index())
    g.to_csv(out / "knob_composition_summary.csv", index=False)
    print("\n--- TVD from natural composition, by arm and dose ---")
    print(g.round(4).to_string(index=False))
    print(f"\n  plan integerisation floor {df.plan_floor.mean():.4f} "
          f"(what a PERFECT plan reaches -- the ceiling on this result)")
    print(f"  LD1's own re-encode drift   {df.ld1_drift.mean():.4f} "
          f"(the floor any drift figure sits above)")

    print("\n--- paired per-sample change, transport against its nulls ---")
    from scipy.stats import wilcoxon
    base = df[(df.t == 0) & (df.arm == "transport")].set_index("sample").tvd
    lenof = df.groupby("sample").L.first()
    rows = []
    for arm in ("transport", "random", "shuffled"):
        a = df[(df.t == 1.0) & (df.arm == arm)].set_index("sample").tvd
        j = base.align(a, join="inner")
        d = (j[1] - j[0]).dropna()
        if len(d) < 3:
            continue
        try:
            pv = wilcoxon(d).pvalue
        except ValueError:
            pv = np.nan
        # Samples at one length share a length, and dTVD turns out to depend
        # on length, so the naive SE over samples treats blocks as units and
        # comes out too narrow. The clustered SE uses the length as the block.
        icc, deff, neff = design_effect(d.to_numpy(float),
                                        lenof.reindex(d.index).to_numpy())
        se_naive = d.std() / np.sqrt(len(d))
        rows.append(dict(arm=arm, n=len(d), dTVD=d.mean(), se=se_naive,
                         se_clustered=se_naive * np.sqrt(max(deff, 1.0)),
                         icc=icc, deff=deff, n_eff=neff, p=pv,
                         residual=j[1].mean()))
    pt = pd.DataFrame(rows)
    pt.to_csv(out / "knob_composition_paired.csv", index=False)
    print(pt.round(5).to_string(index=False))
    n_s = int(df["sample"].nunique())
    floor_p = 2.0 / (2.0 ** n_s)
    print(f"  NOTE on the p-value: with {n_s} samples the smallest attainable "
          f"two-sided signed-rank p is {floor_p:.3g}. A reported p at or near "
          f"that value is reporting the SAMPLE SIZE, not the effect size "
          f"(every dose returns it once all samples move the same way), so "
          f"quote the interval instead.")
    print("  (the nulls DO move TVD: LD1's composition is over-concentrated, "
          "so any identity churn disperses it toward natural. That is exactly "
          "why they are needed.)")

    print("\n--- stratified by length, because dTVD depends on it ---")
    rows = []
    for L, g in df[df.arm == "transport"].groupby("L"):
        b = g[g.t == 0].set_index("sample").tvd
        a = g[g.t == 1.0].set_index("sample").tvd
        j = b.align(a, join="inner")
        d = (j[1] - j[0]).dropna()
        if not len(d):
            continue
        rows.append(dict(L=L, n=len(d), dTVD=d.mean(),
                         se=d.std() / np.sqrt(max(len(d), 1)),
                         n_improved=int((d < 0).sum()),
                         residual=j[1].mean()))
    sl = pd.DataFrame(rows)
    if len(sl):
        sl.to_csv(out / "knob_composition_bylength.csv", index=False)
        print(sl.round(4).to_string(index=False))
        print(f"  {len(sl)} distinct length(s). An interval over samples does "
              f"not generalise past the lengths measured; with few blocks the "
              f"length-level interval is very wide, so scope the claim to the "
              f"lengths listed here.")

    print("\n--- TVD improvement as a fraction of the achievable range ---")
    b0 = df[(df.t == 0) & (df.arm == "transport")]
    b1 = df[(df.t == 1.0) & (df.arm == "transport")].set_index("sample")
    b0i = b0.set_index("sample")
    frac = ((b0i.tvd - b1.tvd) / (b0i.tvd - b0i.plan_floor)).dropna()
    if len(frac):
        lo, hi = knob.boot_ci(frac.to_numpy(float))
        print(f"  {frac.mean():.4f} [{lo:.4f}, {hi:.4f}] of the distance from "
              f"the starting TVD to the plan's own integerisation floor "
              f"(1.0 = reaches the floor exactly)")

    tr1 = df[(df.t == 1.0) & (df.arm == "transport")]
    if len(tr1):
        n_non = float((tr1.L - tr1.n_edits).sum())
        n_evt = float((tr1.collateral * (tr1.L - tr1.n_edits)).sum())
        if n_non > 0:
            ub = rule_of_three(round(n_evt), round(n_non))
            print(f"\n--- collateral identity change at non-edited residues "
                  f"---\n  {round(n_evt)} events in {round(n_non):,} residues "
                  f"=> rate {n_evt / n_non:.5f}, 95% upper bound {ub:.5f} "
                  f"({100 * ub:.2f}%). Zero observed is not zero; quote the "
                  f"bound.")

    print("\n--- by length ---")
    t = (df[(df.arm == "transport")].groupby(["L", "t"])
           .agg(n=("tvd", "size"), tvd=("tvd", "mean"),
                hit=("plan_hit", "mean"), edits=("n_edits", "mean"),
                drift=("drift", "mean")).reset_index())
    print(t[t.t.isin([0.0, 1.0])].round(4).to_string(index=False))

    pr = out / "knob_composition_perres.parquet"
    if pr.exists():
        p = pd.read_parquet(pr)
        p1 = p[(p.t == 1.0) & (p.arm == "transport")]
        if len(p1):
            lo, hi = knob.boot_ci(p1.hit.to_numpy(float))
            print(f"\n--- per-edit outcome at t=1: {p1.hit.mean():.4f} "
                  f"[{lo:.4f}, {hi:.4f}] over {len(p1):,} edits ---")
            t = (p1.assign(crowded=p1.crowd >= 5).groupby("crowded")
                   .agg(n=("hit", "size"), hit=("hit", "mean"),
                        clash=("clashes", lambda x: float((x > 0).mean())),
                        min_nb=("min_nb", "mean")).reset_index())
            print("  by crowding:")
            print("  " + t.round(4).to_string(index=False).replace("\n", "\n  "))
            # Severity, not just incidence: real structures contain no
            # sub-1.5 A heavy-atom contacts at all, so a contact COUNT at
            # 2.5 A understates how bad the worst overlap is by several fold.
            if "worst_nb" in p1.columns:
                print("\n  contact SEVERITY at edited residues "
                      "(real structures have no sub-1.5 A contacts):")
                for cut in (2.5, 2.0, 1.5, 1.0):
                    f = float((p1.worst_nb < cut).mean())
                    print(f"    < {cut} A: {f:.4f}")
                print(f"    worst single contact: {p1.worst_nb.min():.2f} A")
            if "bb_shift" in p1.columns:
                print(f"\n  backbone displacement at edited residues "
                      f"(N/C/O; CA is exactly 0 by passthrough): "
                      f"{p1.bb_shift.mean():.4f} A mean, "
                      f"{p1.bb_shift.max():.4f} A worst")
            if "pmi_new" in p1.columns and p1.pmi_new.notna().any():
                d = (p1.pmi_new - p1.pmi_old).dropna()
                print(f"\n  natural sequence-structure fit of the edit "
                      f"(PMI of the new type at that position minus the old): "
                      f"{d.mean():+.4f} bits, {float((d < 0).mean()):.3f} of "
                      f"edits make their residue a worse fit")
                for arm_name, g in p.loc[(p.t == 1.0)].groupby("arm"):
                    dd = (g.pmi_new - g.pmi_old).dropna()
                    if len(dd):
                        print(f"    {arm_name:18s} {dd.mean():+.4f} bits "
                              f"(n={len(dd)})")
                if "ss3" in p1.columns:
                    print("\n  where the plan puts helix-breakers "
                          "(position-blind placement installs them in helices):")
                    hb = p1[p1.dst.isin(["GLY", "PRO"])]
                    if len(hb):
                        print("  " + hb.groupby("dst").ss3
                              .value_counts(normalize=True).round(3)
                              .to_string().replace("\n", "\n  "))
            t2 = (p1.groupby("dst").agg(n=("hit", "size"), hit=("hit", "mean"),
                                        clash=("clashes", lambda x: float((x > 0).mean())))
                    .reset_index().sort_values("hit"))
            t2.to_csv(out / "knob_composition_bytarget.csv", index=False)
            print("  hardest targets:")
            print("  " + t2.round(4).head(10).to_string(index=False)
                  .replace("\n", "\n  "))
        pf = p[(p.t == 1.0) & (p.arm == "focus")]
        if len(pf):
            print("\n--- focused arm (Trp/Cys/Ser only) at t=1 ---")
            print("  " + pf.groupby("dst").agg(n=("hit", "size"),
                                               hit=("hit", "mean"))
                  .round(4).to_string().replace("\n", "\n  "))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chi1", default="results/knob_chi1*.parquet")
    ap.add_argument("--identity", type=Path,
                    default=Path("results/knob_identity.parquet"))
    ap.add_argument("--composition", type=Path,
                    default=Path("results/knob_composition.parquet"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report_chi1(args.chi1, args.out)
    report_identity(args.identity, args.out)
    report_composition(args.composition, args.out)
    print("\ndone")


if __name__ == "__main__":
    main()
