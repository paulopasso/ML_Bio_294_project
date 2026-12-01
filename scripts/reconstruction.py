#!/usr/bin/env python
"""Measure what `z` contains, by decoding it back to structure.

    python scripts/reconstruction.py --n 120
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from laprot.encoder import Autoencoder
from laprot.recon import roundtrip, summarise

pd.set_option("display.width", 200, "display.max_columns", 40)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures", type=Path, default=Path("data/structures"))
    ap.add_argument("--ckpt", type=Path, default=Path("checkpoints/AE1_ucond_512.ckpt"))
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    paths = sorted(args.structures.glob("*.pdb"))[: args.n]
    ae = Autoencoder(str(args.ckpt))
    rows = []
    for i, p in enumerate(paths, 1):
        try:
            rows.append(roundtrip(ae, p, p.stem))
        except Exception as e:
            print(f"  skip {p.stem}: {type(e).__name__}")
        if i % 25 == 0:
            print(f"  {i}/{len(paths)}")

    df = pd.concat(rows, ignore_index=True)
    df.to_parquet(args.out / "reconstruction.parquet", index=False)

    print(f"\n{df.pid.nunique()} proteins, {len(df):,} residues")
    print(f"sequence recovery : {df.seq_ok.mean():.4f}")
    print(f"per-residue RMSD  : {df.res_rmsd.mean():.3f} A")
    print(f"phi MAE {df.phi_err.mean():.2f} deg | psi MAE {df.psi_err.mean():.2f} deg")
    # NaN < 20 is False, so comparing the raw column counts every ALA and GLY
    # (14.8% of residues, no chi1 at all) as a miss: 99.8% comes out as 85.9%.
    has_chi1 = df.chi1_err.notna()
    print(f"chi1 MAE {df.chi1_err.mean():.2f} deg "
          f"| within 20 deg: {(df.loc[has_chi1, 'chi1_err'] < 20).mean():.1%} "
          f"of the {int(has_chi1.sum()):,} residues that have a chi1")

    tab = summarise(df).sort_values("chi1_mae")
    print("\nper residue type (sorted by chi1 reconstruction error):")
    print(tab.round(3).to_string(index=False))
    tab.to_csv(args.out / "reconstruction_by_type.csv", index=False)

    print("\nchi1 error vs side-chain confidence:")
    bins = pd.cut(df.plddt, [0, 50, 70, 80, 90, 100])
    print(df.groupby(bins, observed=True)
            .agg(n=("chi1_err", "size"), chi1_mae=("chi1_err", "mean"),
                 res_rmsd=("res_rmsd", "mean")).round(2).to_string())


if __name__ == "__main__":
    main()
