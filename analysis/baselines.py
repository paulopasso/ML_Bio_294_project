#!/usr/bin/env python
"""Reference distributions for T4: every metric on natives and reconstructions.

The plan's T4 step 6: a metric reported as a bare absolute is not
interpretable. "No clashes" is meaningless without the native baseline, and a
bond z-score is meaningless without knowing what the unedited round trip
already scores. This prints the two reference columns every T3 number is read
against, and writes them to `results/summary/baselines.csv`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

METRICS = [
    ("sc_rmsd", "side-chain heavy-atom RMSD vs native", "Å", 3),
    ("chi1_err", "|χ1 error| vs native", "°", 2),
    ("chi2_err", "|χ2 error| vs native", "°", 2),
    ("bb_rmsd_NCO", "backbone N/C/O RMSD vs native", "Å", 3),
    ("cb_dev", "Cβ deviation from native Cβ", "Å", 3),
    ("bond_z_max", "max |z|, bond lengths", "sd", 2),
    ("bond_z_mean", "mean |z|, bond lengths", "sd", 2),
    ("angle_z_max", "max |z|, bond angles", "sd", 2),
    ("angle_z_mean", "mean |z|, bond angles", "sd", 2),
    ("n_clashes", "clashes (vdW overlap > 0.4 Å)", "count", 3),
    ("max_vdw_overlap", "largest vdW overlap", "Å", 3),
    ("decoded_mode_dist", "distance to the nearest rotamer well", "°", 2),
    ("phi_shift", "|Δφ| at the residue", "°", 3),
    ("psi_shift", "|Δψ| at the residue", "°", 3),
]
NATIVE_OF = {"n_clashes": "n_clashes_native",
             "max_vdw_overlap": "max_vdw_overlap_native",
             "decoded_mode_dist": "native_mode_dist"}


def main() -> int:
    ceil = pd.read_parquet("results/ceiling.parquet")
    rows = []
    for aa, g in ceil.groupby("native_aa"):
        for col, label, unit, dp in METRICS:
            if col not in g:
                continue
            rec = g[col].astype(float)
            nat_col = NATIVE_OF.get(col)
            nat = g[nat_col].astype(float) if nat_col and nat_col in g else None
            rows.append(dict(
                residue=aa, metric=col, label=label, unit=unit,
                n=int(rec.notna().sum()),
                native_mean=float(nat.mean()) if nat is not None else np.nan,
                native_p95=float(nat.quantile(0.95)) if nat is not None else np.nan,
                recon_mean=float(rec.mean()), recon_median=float(rec.median()),
                recon_p95=float(rec.quantile(0.95)), recon_max=float(rec.max()),
                decimals=dp))
    out = pd.DataFrame(rows)
    Path("results/summary").mkdir(parents=True, exist_ok=True)
    out.to_csv("results/summary/baselines.csv", index=False)

    for aa in out.residue.unique():
        s = out[out.residue == aa]
        print(f"\n{aa}  (n = {int(s.n.max())})")
        print(f"  {'metric':42s} {'native':>10s} {'recon':>10s} {'recon p95':>10s}")
        for _, r in s.iterrows():
            f = lambda v: ("—" if not np.isfinite(v) else f"{v:.{int(r.decimals)}f}")
            print(f"  {r.label + ' (' + r.unit + ')':42s} "
                  f"{f(r.native_mean):>10s} {f(r.recon_mean):>10s} "
                  f"{f(r.recon_p95):>10s}")

    # extra: outlier and chirality rates, which are fractions not means
    print("\nrates")
    for aa, g in ceil.groupby("native_aa"):
        print(f"  {aa}: decoded rotamer = outlier {g.rotamer_outlier.mean():.4f}  "
              f"(native outlier {(g.native_rotamer == 'outlier').mean():.4f})  "
              f"Cβ chirality ok {g.cb_chirality_ok.mean():.4f}  "
              f"identity kept {g.identity_kept.mean():.4f}")
    print(f"\nmax Calpha shift across all rows: "
          f"{ceil.bb_rmsd_NCO.notna().sum()} rows carried an N/C/O RMSD; "
          f"Calpha invariance is asserted per call in metrics.backbone_displacement")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
