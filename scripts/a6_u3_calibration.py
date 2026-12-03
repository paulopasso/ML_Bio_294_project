#!/usr/bin/env python
"""AGENT 6 / TASK A: calibrate the six per-protein U3 bounds from NATURE only.

`OVERNIGHT-PROTOCOL.md` section 1 freezes U3 as a RULE and delegates the
NUMBERS to this script, computed on crystal + AFDB only, so the usable-design
criterion is not circular. Six per-protein quantities:

  1 CA-CA consecutive mean   (steps > 4.5 A dropped as chain breaks)
  2 CA-CA consecutive sd     (same exclusion)
  3 clash rate per residue   (heavy atoms < 2.2 A, |i-j| > 1, SG-SG excluded)
  4 clash30 per residue      (heavy atoms < 3.0 A) -- FLOOR and CEILING
  5 Rg / L^0.38
  6 C-N peptide bond mean    (steps > 2.0 A dropped as chain breaks)

The clash30 FLOOR is owed from amendment 17a: a ceiling alone passes a
partially unfolded structure, and `proj_at_late` currently clears every gate
while losing 62% of its H-bonds. Agent 4 proposed ~0.5 from its own arms;
calibrating a bound on the arms it must judge is the circularity this whole
exercise exists to avoid, so the floor here comes from crystal + AFDB.

A STATISTICAL PROBLEM WITH U3 AS SPECIFIED, stated before measuring: U3 is a
CONJUNCTION of six two-sided 1st-99th percentile windows. Even if every bound
is perfectly calibrated, a conjunction of six independent 98% intervals passes
only 0.98^6 = 88.6% of real proteins, so U3 would reject ~11% of NATURE by
construction -- the multiple-comparison problem wearing a validity-gate
costume. Measured below (the six are correlated, so the real figure differs),
with a joint-calibrated alternative.

    .venv/bin/python scripts/a6_u3_calibration.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import a6_lib as L  # noqa: E402
from a6_gate_validation import gate_metrics  # noqa: E402

RES = Path("results")
CN_BREAK = 2.0
METRICS = ["ca_mean_nb", "ca_sd_nb", "clash_nosg", "clash30", "rg_norm",
           "cn_mean_nb"]
LABEL = {"ca_mean_nb": "CA-CA mean (break>4.5 excl)",
         "ca_sd_nb": "CA-CA sd (break>4.5 excl)",
         "clash_nosg": "clash/res <2.2 A (SG-SG excl)",
         "clash30": "clash30/res <3.0 A",
         "rg_norm": "Rg / L^0.38",
         "cn_mean_nb": "C-N mean (break>2.0 excl)"}
# one-sided (ceiling only) vs two-sided (floor and ceiling)
SIDED = {"ca_mean_nb": "both", "ca_sd_nb": "hi", "clash_nosg": "hi",
         "clash30": "both", "rg_norm": "both", "cn_mean_nb": "both"}


def cn_metrics(st):
    """C-N peptide bond distances, residue i C to residue i+1 N."""
    d = []
    for i in range(len(st["atoms"]) - 1):
        a, b = st["atoms"][i].get("C"), st["atoms"][i + 1].get("N")
        if a is not None and b is not None:
            d.append(float(np.linalg.norm(np.array(a) - np.array(b))))
    d = np.array(d) if d else np.array([np.nan])
    ok = d <= CN_BREAK
    return dict(cn_mean=float(np.nanmean(d)), cn_sd=float(np.nanstd(d)),
                cn_mean_nb=float(d[ok].mean()) if ok.any() else np.nan,
                cn_sd_nb=float(d[ok].std()) if ok.any() else np.nan,
                cn_breaks=int((~ok).sum()))


def natural_rows():
    out = RES / "a6_u3_natural.parquet"
    if out.exists():
        return pd.read_parquet(out)
    base = pd.read_parquet(RES / "a6_gate_validation.parquet")
    base = base[base.arm != "generated"].copy()
    rows = []
    for arm, src in (("crystal", "data/crystal"), ("afdb", "data/structures")):
        want = set(base[base.arm == arm].tag)
        for t in sorted(want):
            st = L.read_pdb(Path(src) / f"{t}.pdb")
            if st is None:
                continue
            rows.append(dict(arm=arm, tag=t, **cn_metrics(st)))
    cn = pd.DataFrame(rows)
    df = base.merge(cn, on=["arm", "tag"])
    assert len(df) == len(base), f"merge lost rows: {len(df)} vs {len(base)}"
    df.to_parquet(out, index=False)
    return df


def arm_rows():
    """Generated arms, including the two artifacts U3 must reject."""
    out = RES / "a6_u3_arms.parquet"
    if out.exists():
        return pd.read_parquet(out)
    import re
    from laprot import knob
    rows = []
    z = np.load(RES / "a4_samples.npz", allow_pickle=True)
    arms = sorted(set(re.sub(r"_(X|aa|z|ca|wall)$", "", k) for k in z.files))
    for a in arms:
        if f"{a}_aa" not in z.files:
            continue
        X, A = z[f"{a}_X"], z[f"{a}_aa"]
        for i in range(len(A)):
            st = L.from_atom37(X[i], A[i])
            rows.append(dict(arm=re.sub(r"_s\d+$", "", a), src=a, tag=f"{a}_{i}",
                             **gate_metrics(st), **cn_metrics(st)))
        print(f"  {a}: {len(A)}", flush=True)
    for s in knob.load_bank(RES / "knob_samples.npz"):
        st = L.from_atom37(s["X"], s["aa"])
        rows.append(dict(arm="LD1_bank", src="bank", tag=s["tag"],
                         **gate_metrics(st), **cn_metrics(st)))
    df = pd.DataFrame(rows)
    df.to_parquet(out, index=False)
    return df


def main() -> None:
    nat = natural_rows()
    print(f"natural calibration set: {len(nat)} proteins "
          f"{nat.arm.value_counts().to_dict()}\n")

    print("=" * 78)
    print("TASK A -- the six U3 bounds, calibrated on crystal + AFDB ONLY")
    print("=" * 78)
    print(f"{'quantity':32s} {'p1':>9s} {'p99':>9s} {'min':>9s} {'max':>9s} "
          f"{'p50':>9s} {'sided':>6s}")
    bounds = {}
    for m in METRICS:
        v = nat[m].dropna()
        p1, p99 = float(v.quantile(.01)), float(v.quantile(.99))
        bounds[m] = dict(p1=p1, p99=p99, lo=p1, hi=p99,
                         min=float(v.min()), max=float(v.max()),
                         p50=float(v.median()), sided=SIDED[m], n=int(len(v)))
        print(f"  {LABEL[m]:30s} {p1:9.4f} {p99:9.4f} {v.min():9.4f} "
              f"{v.max():9.4f} {v.median():9.4f} {SIDED[m]:>6s}")

    def fails(df, bd, q=None):
        """Per-metric boolean failure matrix under bounds bd."""
        F = pd.DataFrame(index=df.index)
        for m in METRICS:
            lo, hi = bd[m]["lo"], bd[m]["hi"]
            v = df[m]
            bad = v.isna()
            if SIDED[m] in ("both", "lo"):
                bad = bad | (v < lo)
            if SIDED[m] in ("both", "hi"):
                bad = bad | (v > hi)
            F[m] = bad
        return F

    print("\n" + "=" * 78)
    print("THE CONJUNCTION PROBLEM: U3 as specified rejects how much of NATURE?")
    print("=" * 78)
    F = fails(nat, bounds)
    print(f"  per-metric rejection of real proteins:")
    for m in METRICS:
        print(f"    {LABEL[m]:30s} {100*F[m].mean():5.2f}%")
    joint = F.any(axis=1)
    print(f"\n  JOINT rejection of real proteins = {100*joint.mean():.2f}% "
          f"({int(joint.sum())}/{len(nat)})")
    print(f"    crystal {100*joint[nat.arm=='crystal'].mean():.2f}%   "
          f"afdb {100*joint[nat.arm=='afdb'].mean():.2f}%")
    print(f"  (independent-metric prediction was "
          f"{100*(1-0.98**sum(1 for m in METRICS if SIDED[m]=='both') * 0.99**sum(1 for m in METRICS if SIDED[m]!='both')):.2f}%)")

    print("\n  JOINT-CALIBRATED alternative: widen every per-metric quantile to")
    print("  q, until the CONJUNCTION passes the intended share of nature.")
    print(f"  {'q':>8s} {'per-metric window':>20s} {'joint reject (nat)':>20s}")
    choice = None
    for q in (0.01, 0.005, 0.0025, 0.001, 0.0005):
        bd = {}
        for m in METRICS:
            v = nat[m].dropna()
            bd[m] = dict(lo=float(v.quantile(q)), hi=float(v.quantile(1 - q)))
        r = fails(nat, bd).any(axis=1).mean()
        print(f"  {q:8.4f} {f'[{q*100:.2f}%, {100-q*100:.2f}%]':>20s} "
              f"{100*r:19.2f}%")
        if choice is None and r <= 0.05:
            choice = q
    print(f"\n  -> q = {choice} is the loosest per-metric quantile whose"
          f" conjunction rejects <= 5% of nature.")

    bd5 = {}
    for m in METRICS:
        v = nat[m].dropna()
        bd5[m] = dict(lo=float(v.quantile(choice)),
                      hi=float(v.quantile(1 - choice)), sided=SIDED[m])

    print("\n" + "=" * 78)
    print("VALIDATION: does U3 reject the artifacts it exists to reject?")
    print("=" * 78)
    arms = arm_rows()
    print(f"  {len(arms)} generated proteins "
          f"{arms.arm.value_counts().to_dict()}\n")
    for nm, bd in (("U3 as specified (1-99)", bounds),
                   (f"U3 joint-calibrated (q={choice})", bd5)):
        print(f"  --- {nm} ---")
        Fa = fails(arms, bd)
        print(f"    {'arm':16s} {'n':>3s} {'reject':>7s}  failing metrics")
        for a, g in arms.groupby("arm"):
            fa = Fa.loc[g.index]
            rej = fa.any(axis=1)
            why = ", ".join(f"{m.replace('_nb','')} {100*fa[m].mean():.0f}%"
                            for m in METRICS if fa[m].any())
            print(f"    {a:16s} {len(g):3d} {100*rej.mean():6.1f}%  "
                  f"{why if why else '-'}")
        print()

    print("=" * 78)
    print("the two named artifacts, metric by metric (U3 1-99 bounds)")
    print("=" * 78)
    print(f"  {'metric':32s} {'bound':>22s} {'proj_at':>10s} "
          f"{'proj_at_late':>13s} {'hinoise':>9s} {'crystal p50':>12s}")
    for m in METRICS:
        b = bounds[m]
        rng = (f"[{b['lo']:.3f}, {b['hi']:.3f}]" if SIDED[m] == "both"
               else f"<= {b['hi']:.3f}")
        vals = []
        for a in ("proj_at", "proj_at_late", "hinoise"):
            g = arms[arms.arm == a]
            vals.append(g[m].mean() if len(g) else np.nan)
        print(f"  {LABEL[m]:30s} {rng:>22s} {vals[0]:10.4f} {vals[1]:13.4f} "
              f"{vals[2]:9.4f} {nat[nat.arm=='crystal'][m].median():12.4f}")

    frozen = dict(
        calibrated_on=dict(n=int(len(nat)),
                           crystal=int((nat.arm == 'crystal').sum()),
                           afdb=int((nat.arm == 'afdb').sum())),
        break_cuts=dict(ca_ca=4.5, c_n=CN_BREAK),
        u3_as_specified={m: dict(lo=bounds[m]['lo'], hi=bounds[m]['hi'],
                                 sided=SIDED[m]) for m in METRICS},
        u3_as_specified_natural_rejection=float(joint.mean()),
        u3_joint_calibrated_q=choice,
        u3_joint_calibrated={m: dict(lo=bd5[m]['lo'], hi=bd5[m]['hi'],
                                     sided=SIDED[m]) for m in METRICS},
    )
    (RES / "a6_u3_bounds.json").write_text(json.dumps(frozen, indent=2))
    print(f"\nwrote results/a6_u3_bounds.json, results/a6_u3_natural.parquet, "
          f"results/a6_u3_arms.parquet")


if __name__ == "__main__":
    main()
