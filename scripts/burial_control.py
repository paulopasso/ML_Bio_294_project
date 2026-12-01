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
   amounts of data -- and differently in each dataset. Matching the subsample
   is not enough on its own: the Ca-trace block is undefined near chain ends
   and numbering gaps (4.5% of rows) while `z` is finite everywhere, so the
   rungs must be intersected down to the rows EVERY feature set can use before
   any of them is fitted.

3. THE UNDEFINED ROTAMER CLASS. ALA and GLY have no chi1, so their rotamer
   label is `""`. The guard meant to drop them tested `dtype == object`, which
   stopped being true for string columns in pandas 3 -- so the rotamer probe
   was quietly a FOUR-class problem with 15% of rows in a class that residue
   identity predicts perfectly. Both the sequence baseline and `z` were
   inflated by it. The rotamer and chi1 targets now use the project's standard
   population (`ROTAMER_RESIDUES`, which also drops PRO, whose chi1 is locked
   by the ring), matching scripts/part_a.py.

Everything below is fit on ONE identical row set per dataset, with the same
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

from laprot.constants import ROTAMER_RESIDUES
from laprot.labels import defined
from laprot.probes import _common_rows, probe_angle, probe_classify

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

# chi1 and its rotamer bin only mean something for the 17 types with a free
# chi1: ALA and GLY have none, and PRO's is locked near +/-30 deg by the ring.
SIDECHAIN_TARGETS = ("rotamer", "chi1")


def population(df: pd.DataFrame, target: str, specs, n_rows: int,
               plddt_min: float | None, seed: int = 0) -> pd.DataFrame:
    """The ONE row set every rung for this target is fitted on.

    Three filters, in order: the target has to be defined, every feature set
    has to be finite on the row, and side-chain targets are restricted to the
    residue types whose chi1 exists. Only then is the subsample drawn, so each
    rung sees the identical rows.
    """
    d = df[defined(df[target])]
    if target in SIDECHAIN_TARGETS:
        d = d[d.aa3.isin(ROTAMER_RESIDUES)]
        # AlphaFold side chains below pLDDT 70 are not trustworthy. The crystal
        # set reuses the same column for the crystallographic B-factor, where
        # the comparison would be meaningless (low B is GOOD), so it is skipped.
        if plddt_min is not None and "plddt" in d.columns:
            d = d[d.plddt >= plddt_min]
    d = d[_common_rows(d, [spec for _, spec, _ in RUNGS], target)]
    if len(d) > n_rows:
        idx = np.random.default_rng(seed).choice(len(d), n_rows, replace=False)
        d = d.iloc[np.sort(idx)]
    return d


def run(df: pd.DataFrame, name: str, target: str, n_rows: int,
        seed: int = 0, plddt_min: float | None = None) -> pd.DataFrame:
    d = population(df, target, RUNGS, n_rows, plddt_min, seed)
    maj = float(d[target].value_counts(normalize=True).max())
    print(f"    [{len(d):,} rows, {d.pid.nunique()} structures, "
          f"{d[target].nunique()} classes, majority {maj:.4f}]")
    rows = []
    for label, spec, model in RUNGS:
        # predicting identity FROM identity is trivially perfect, not a baseline
        if target == "aa3" and "aa" in spec.split("+"):
            continue
        t = probe_classify(d, target, [spec], permute=False, model=model)
        r = t[t.spec == spec].iloc[0]
        assert int(t.attrs["n_rows"]) == len(d), "rungs must share rows"
        rows.append(dict(dataset=name, target=target, readout=label, spec=spec,
                         model=model, n_rows=len(d), majority=maj,
                         accuracy=float(r.accuracy), macro_f1=float(r.macro_f1)))
        print(f"    {label:24s} acc {r.accuracy:.4f}")
    return pd.DataFrame(rows)


def run_angle(df: pd.DataFrame, name: str, target: str, n_rows: int,
              seed: int = 0, plddt_min: float | None = None) -> pd.DataFrame:
    """Same matched comparison for the circular targets (chi1, phi, psi).

    Section 3a's angle claims have the identical flaw: psi "17.8 -> 6.6 deg,
    a 63% error cut" subtracts a LINEAR Ca probe from a BOOSTED z + Ca one.
    """
    d = population(df, target, RUNGS, n_rows, plddt_min, seed)
    print(f"    [{len(d):,} rows, {d.pid.nunique()} structures]")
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
    ap.add_argument("--min-plddt", type=float, default=70.0,
                    help="per-residue pLDDT floor for the side-chain targets "
                         "(AFDB only; the X-ray column is a B-factor)")
    ap.add_argument("--targets", nargs="+",
                    default=["aa3", "buried", "ss3", "rotamer"],
                    help="aa3 is the positive control and belongs in the same "
                         "matched table as the rest; its sequence rungs are "
                         "skipped automatically")
    ap.add_argument("--angles", nargs="+", default=["chi1", "psi", "phi"])
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    # (name, frame, per-residue pLDDT floor for side-chain targets or None)
    sets = []
    if args.afdb.exists():
        sets.append(("AFDB (pLDDT>=80)", pd.read_parquet(args.afdb), args.min_plddt))
    if args.crystal.exists():
        sets.append(("X-ray (<2.0 A)", pd.read_parquet(args.crystal), None))

    out = []
    for name, df, plddt_min in sets:
        print(f"\n=== {name}: {df.pid.nunique()} structures, {len(df):,} residues")
        for target in args.targets:
            print(f"  --- {target}")
            out.append(run(df, name, target, args.n_rows, plddt_min=plddt_min))
        for target in args.angles:
            if target not in df.columns:
                continue
            print(f"  --- {target} (circular MAE)")
            out.append(run_angle(df, name, target, args.n_rows,
                                 plddt_min=plddt_min))

    res = pd.concat(out, ignore_index=True)
    res.to_csv(args.out / "burial_control.csv", index=False)

    print("\n== what does z actually add, with the model class held fixed? ==")
    for target in args.targets:
        print(f"\n{target}:")
        for name, *_ in sets:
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
        for name, *_ in sets:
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
