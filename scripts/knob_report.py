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
        out.append(row)
    return pd.DataFrame(out)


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
        cells = d6.groupby(["aa3", "transition", "population"]).hit.mean().unstack()
        if {"gen", "real"}.issubset(cells.columns):
            both = cells.dropna()
            if len(both) >= 3:
                from scipy.stats import wilcoxon
                try:
                    pv = wilcoxon(both["gen"], both["real"]).pvalue
                except ValueError:
                    pv = np.nan
                print(f"  paired over {len(both)} shared (type, transition) "
                      f"cells: gen {both['gen'].mean():.4f} vs real "
                      f"{both['real'].mean():.4f}, Wilcoxon p={pv:.3f}")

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
        print("  (a null here means 'steering generated proteins' is not "
              "secretly 'steering the AE's reading of them')")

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
        t = (d6.groupby(["population", "aa3", "transition"])
               .agg(n=("hit", "size"), hit=("hit", "mean"))
               .reset_index().sort_values("hit"))
        t.to_csv(out / "knob_chi1_bytype.csv", index=False)
        print(t.round(4).head(20).to_string(index=False))
        print(f"  ({len(t)} cells; the 20 weakest shown)")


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
        rows.append(dict(arm=arm, n=len(d), dTVD=d.mean(),
                         se=d.std() / np.sqrt(len(d)), p=pv,
                         residual=j[1].mean()))
    pt = pd.DataFrame(rows)
    pt.to_csv(out / "knob_composition_paired.csv", index=False)
    print(pt.round(5).to_string(index=False))
    print("  (the nulls DO move TVD: LD1's composition is over-concentrated, "
          "so any identity churn disperses it toward natural. That is exactly "
          "why they are needed.)")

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
