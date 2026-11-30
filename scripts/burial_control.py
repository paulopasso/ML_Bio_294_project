#!/usr/bin/env python
"""Does `z` add anything for burial? A matched comparison, AFDB vs X-ray.

Sections 3a/3b report burial as the clean negative: `z` adds +0.019 over the
Ca trace. Two things make that number untrustworthy, and both inflate it.

1. UNMATCHED MODEL CLASS. "Best without z" (0.847) is a LINEAR probe on the Ca
   trace, while "best using z" (0.866) is GRADIENT BOOSTING on z + Ca. Some of
   the gap is therefore just the model class, not the latent. A boosted
   Ca-only baseline was never run, so this runs it.

2. UNMATCHED ROW COUNTS. The boosted rungs subsample to 40k while the linear
   rungs use every row, so the two sides of the subtraction saw different
   amounts of data -- and differently in each dataset.

Everything below is fit on ONE identical subsample per dataset, with the same
grouped-CV folds, so the only thing varying between rungs is the feature set.
Run against both populations: AFDB predictions (pLDDT >= 80, what the model
was trained on) and X-ray entries below 2.0 A (where RSA is computed from
observed density rather than a prediction).

    python scripts/burial_control.py
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from laprot.probes import probe_angle, probe_classify

# Two different baselines, kept separate on purpose. Section 3a mixed them:
# it used a SEQUENCE baseline for chi1 (the modal-rotamer lookup, 43.3 deg) but
# a BACKBONE baseline for psi, SS and burial (the Ca trace). Those answer
# different questions -- "what does z add over what the DECODER already has"
# (Ca only, since identity reaches the decoder only through z) versus "what
# does z add over what is cheaply knowable" (sequence + backbone). Both are
# reported, and the second is the harder bar.
RUNGS = [
    ("Ca trace, linear", "ca", "linear"),
    ("Ca trace, NONLINEAR", "ca", "gbm"),
    ("sequence only, nonlinear", "aa", "gbm"),
    ("sequence + Ca, NONLINEAR", "aa+ca", "gbm"),
    ("z, linear", "z", "linear"),
    ("z, nonlinear", "z", "gbm"),
    ("z + Ca, nonlinear", "z+ca", "gbm"),
]

NO_Z_BACKBONE = ["ca"]
NO_Z_ANY = ["ca", "aa", "aa+ca"]


def run(df: pd.DataFrame, name: str, target: str, n_rows: int,
        seed: int = 0) -> pd.DataFrame:
    d = df[df[target].notna()]
    if d[target].dtype == object:
        d = d[d[target].astype(str) != ""]
    if len(d) > n_rows:
        idx = np.random.default_rng(seed).choice(len(d), n_rows, replace=False)
        d = d.iloc[np.sort(idx)]
    maj = float(d[target].value_counts(normalize=True).max())
    rows = []
    for label, spec, model in RUNGS:
        # predicting identity FROM identity is trivially perfect, not a baseline
        if target == "aa3" and "aa" in spec.split("+"):
            continue
        t = probe_classify(d, target, [spec], permute=False, model=model)
        r = t[t.spec == spec].iloc[0]
        rows.append(dict(dataset=name, target=target, readout=label, spec=spec,
                         model=model, n_rows=len(d), majority=maj,
                         accuracy=float(r.accuracy), macro_f1=float(r.macro_f1)))
        print(f"    {label:24s} acc {r.accuracy:.4f}")
    return pd.DataFrame(rows)


def run_angle(df: pd.DataFrame, name: str, target: str, n_rows: int,
              seed: int = 0) -> pd.DataFrame:
    """Same matched comparison for the circular targets (chi1, phi, psi).

    Section 3a's angle claims have the identical flaw: psi "17.8 -> 6.6 deg,
    a 63% error cut" subtracts a LINEAR Ca probe from a BOOSTED z + Ca one.
    """
    d = df[df[target].notna()]
    if len(d) > n_rows:
        idx = np.random.default_rng(seed).choice(len(d), n_rows, replace=False)
        d = d.iloc[np.sort(idx)]
    rows = []
    for label, spec, model in RUNGS:
        t = probe_angle(d, target, [spec], model=model)
        r = t[t.spec == spec].iloc[0]
        rows.append(dict(dataset=name, target=target, readout=label, spec=spec,
                         model=model, n_rows=len(d), mae=float(r.mae),
                         within_30=float(r.within_30)))
        print(f"    {label:24s} MAE {r.mae:7.2f} deg")
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--afdb", type=Path, default=Path("data/residues.parquet"))
    ap.add_argument("--crystal", type=Path,
                    default=Path("results/crystal_residues.parquet"))
    ap.add_argument("--n-rows", type=int, default=40000)
    ap.add_argument("--targets", nargs="+", default=["buried", "ss3", "rotamer"])
    ap.add_argument("--angles", nargs="+", default=["chi1", "psi", "phi"])
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    sets = []
    if args.afdb.exists():
        sets.append(("AFDB (pLDDT>=80)", pd.read_parquet(args.afdb)))
    if args.crystal.exists():
        sets.append(("X-ray (<2.0 A)", pd.read_parquet(args.crystal)))

    out = []
    for name, df in sets:
        print(f"\n=== {name}: {df.pid.nunique()} structures, {len(df):,} residues")
        for target in args.targets:
            print(f"  --- {target}")
            out.append(run(df, name, target, args.n_rows))
        for target in args.angles:
            if target not in df.columns:
                continue
            print(f"  --- {target} (circular MAE)")
            out.append(run_angle(df, name, target, args.n_rows))

    res = pd.concat(out, ignore_index=True)
    res.to_csv(args.out / "burial_control.csv", index=False)

    print("\n== what does z actually add, with the model class held fixed? ==")
    for target in args.targets:
        print(f"\n{target}:")
        for name, _ in sets:
            s = res[(res.dataset == name) & (res.target == target)]
            if s.empty:
                continue
            bb = float(s[s.spec.isin(NO_Z_BACKBONE)].accuracy.max())
            anyb = float(s[s.spec.isin(NO_Z_ANY)].accuracy.max())
            best_z = float(s[s.spec.isin(["z", "z+ca"])].accuracy.max())
            print(f"  {name:18s} best w/o z: backbone {bb:.4f} | "
                  f"+sequence {anyb:.4f} | best with z {best_z:.4f}")
            print(f"  {'':18s} z adds: {best_z - bb:+.4f} over backbone, "
                  f"{best_z - anyb:+.4f} over backbone+sequence")
    print("\n== and the same for the circular targets ==")
    for target in args.angles:
        s_t = res[(res.target == target) & res.mae.notna()]
        if s_t.empty:
            continue
        print(f"\n{target}:")
        for name, _ in sets:
            q = s_t[s_t.dataset == name]
            if q.empty:
                continue
            bb = float(q[q.spec.isin(NO_Z_BACKBONE)].mae.min())
            anyb = float(q[q.spec.isin(NO_Z_ANY)].mae.min())
            best = float(q[q.spec.isin(["z", "z+ca"])].mae.min())
            print(f"  {name:18s} best w/o z: backbone {bb:6.2f} | "
                  f"+sequence {anyb:6.2f} | best with z {best:6.2f} deg")
            print(f"  {'':18s} z cuts error: {bb - best:+6.2f} deg "
                  f"({(bb-best)/bb:+.1%}) vs backbone, {anyb - best:+6.2f} deg "
                  f"({(anyb-best)/anyb:+.1%}) vs backbone+sequence")
    print(f"\nwrote {args.out/'burial_control.csv'}")


if __name__ == "__main__":
    main()
