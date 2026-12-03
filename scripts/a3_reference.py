#!/usr/bin/env python
"""AGENT 3: natural-protein references for the area-based patch metrics.

`PROTOCOL-benchmark.md` section 0 already fixes the reference values for
`surf_ratio` and P(largest >= 6). It does not fix one for **largest patch
area in A^2**, which section 5 names as the aggregation-risk proxy, so this
computes it on the same two reference populations the rest of the project
uses, with the same loading and filtering rules as
`scripts/diag_hydrophobic_patches.py` (40 <= L <= 320, no non-canonical
residues, AFDB mean pLDDT >= 80).

No model, no compute lock. chi1 rotamer references are NOT recomputed here:
they already exist in `results/audit_residues.parquet` (experimental) and
`results/audit_afdb.parquet` (AFDB).

    .venv/bin/python scripts/a3_reference.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from a3_metrics import patch_components  # noqa: E402
from diag_hydrophobic_patches import EXPOSED, HYD, rsa_of  # noqa: E402
from laprot.constants import AA_INDEX  # noqa: E402
from laprot.features import load_atom37  # noqa: E402

RES = Path("results")
NMAX = 70


def main() -> None:
    rows = []
    for arm, src, plddt in (("crystal", "data/crystal", None),
                            ("afdb", "data/structures", 80.0)):
        n = 0
        for p in sorted(Path(src).glob("*.pdb")):
            if n >= NMAX:
                break
            try:
                st = load_atom37(p)
            except Exception:
                continue
            L = len(st["resname"])
            if not 40 <= L <= 320:
                continue
            aa = np.array([AA_INDEX.get(r, 20) for r in st["resname"]])
            if (aa >= 20).any():
                continue
            if plddt is not None and float(np.mean(st["plddt"])) < plddt:
                continue
            names = np.array(st["resname"], dtype=object)
            X, M = np.nan_to_num(st["coords"]), st["mask"]
            sasa, rsa = rsa_of(X, M, aa, names)
            if sasa is None:
                continue
            sel = np.isin(names, list(HYD)) & (rsa >= EXPOSED)
            comps = patch_components(X, M, sel)
            rows.append(dict(arm=arm, tag=p.stem, L=L,
                             largest_patch=len(comps[0]) if comps else 0,
                             largest_patch_area=float(sasa[comps[0]].sum())
                             if comps else 0.0,
                             exposed_hyd_sasa=float(sasa[sel].sum()),
                             total_sasa=float(sasa.sum()),
                             mean_rsa=float(rsa.mean())))
            n += 1
    df = pd.DataFrame(rows)
    df.to_csv(RES / "a3_reference.csv", index=False)
    rng = np.random.default_rng(0)

    def ci(v):
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        b = np.array([rng.choice(v, len(v), replace=True).mean()
                      for _ in range(4000)])
        return v.mean(), *np.percentile(b, [2.5, 97.5])

    print(f"wrote {RES / 'a3_reference.csv'}: {len(df)} proteins\n")
    for c in ("largest_patch", "largest_patch_area", "exposed_hyd_sasa",
              "mean_rsa", "L"):
        print(f"--- {c} ---")
        for arm in ("crystal", "afdb"):
            g = df[df.arm == arm]
            m, lo, hi = ci(g[c])
            print(f"  {arm:9s} {m:9.2f} [{lo:8.2f}, {hi:8.2f}]  (n={len(g)})")
    print("\nchi1 rotamer references (from the existing audit parquets):")
    for f, sel in (("audit_residues.parquet", "experimental"),
                   ("audit_afdb.parquet", "afdb")):
        d = pd.read_parquet(RES / f)
        d = d[d.arm == sel]
        v = d.rot1.astype(str).value_counts()
        c = np.array([float(v.get(s, 0)) for s in ("m", "p", "t")])
        q = c / c.sum()
        H = float(-(q[q > 0] * np.log2(q[q > 0])).sum())
        print(f"  {sel:12s} m/p/t = {np.round(q, 4)}  entropy = {H:.3f} bits")


if __name__ == "__main__":
    main()
