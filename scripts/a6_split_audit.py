#!/usr/bin/env python
"""AGENT 6 / attacks on the ~43% assignment / ~57% backbone split (claim R4).

No model is re-run here: every defect below is visible in the committed
`results/fixed_backbone.parquet`, which is the point -- these are analysis
errors, not sampling noise.

  A9  BOOTSTRAP UNIT. ProteinMPNN was asked for 4 sequences per temperature
      per backbone, and `exp_fixed_backbone.py::ci` resamples the resulting
      160 ROWS for 40 proteins. Four sequences off one backbone are not four
      independent observations. Recompute with a protein-level (cluster)
      bootstrap and report how much the CIs widen.

  REF  REFERENCE SENSITIVITY. The split's denominator is
      (MPNN on crystal bb - LD1 native). But MPNN reads 0.6122 on crystal
      backbones and 0.7665 on AFDB backbones -- a spread of 0.154 between two
      NATURAL populations, 39% of the whole gap being decomposed. The project
      argues elsewhere that AFDB, not crystal, is the correct reference
      because it is LD1's training distribution. Recompute the split under
      both choices.

  ORD  ORDER DEPENDENCE. The decomposition is sequential: swap the designer
      first (assignment), then the backbone (backbone). The other order needs
      LD1's designer on a crystal backbone, which cannot be run. So only one
      of the two orderings is computable and the split is not a Shapley value.
      Stated, not fixed.

    .venv/bin/python scripts/a6_split_audit.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import a6_lib as L  # noqa: E402

RES = Path("results")


def cell(d, arm, src, temp=None):
    g = d[(d.arm == arm) & (d.seqsrc == src)]
    if temp is not None:
        g = g[g.temp == temp]
    return g


def row_boot(v, n=4000, seed=3):
    rg = np.random.default_rng(seed)
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    b = v[rg.integers(0, v.size, (n, v.size))].mean(1)
    return float(v.mean()), *np.percentile(b, [2.5, 97.5])


def cluster_boot(g, n=4000, seed=3):
    """Resample PROTEINS, then average within protein first."""
    rg = np.random.default_rng(seed)
    per = g.groupby("tag").ratio.mean().dropna().to_numpy(float)
    b = per[rg.integers(0, per.size, (n, per.size))].mean(1)
    return float(per.mean()), *np.percentile(b, [2.5, 97.5]), per.size


def main() -> None:
    d = pd.read_parquet(RES / "fixed_backbone.parquet")
    print("=== A9: bootstrap unit ===")
    print(f"{'cell':26s} {'rows':>5s} {'prot':>5s} "
          f"{'ROW bootstrap (upstream)':>28s} {'PROTEIN bootstrap':>26s} "
          f"{'width x':>8s}")
    rows = []
    for arm in ("crystal", "afdb", "generated"):
        for src, T in (("native", None), ("mpnn", 0.1), ("mpnn", 0.3)):
            g = cell(d, arm, src, T)
            if not len(g):
                continue
            m, lo, hi = row_boot(g.ratio)
            cm, clo, chi, npro = cluster_boot(g)
            w = (chi - clo) / max(hi - lo, 1e-12)
            nm = f"{arm}/{src}" + (f" T={T}" if T else "")
            rows.append(dict(cell=nm, rows=len(g), prot=npro, row_lo=lo,
                             row_hi=hi, pr_mean=cm, pr_lo=clo, pr_hi=chi,
                             width_ratio=w))
            print(f"  {nm:24s} {len(g):5d} {npro:5d} "
                  f"{m:7.4f} [{lo:.4f}, {hi:.4f}] "
                  f"{cm:7.4f} [{clo:.4f}, {chi:.4f}] {w:8.2f}")
    pd.DataFrame(rows).to_parquet(RES / "a6_split_audit.parquet", index=False)

    print("\n=== REF: the split under each choice of natural reference ===")
    g = cluster_boot(cell(d, "generated", "native"))[0]
    f = cluster_boot(cell(d, "generated", "mpnn", 0.1))[0]
    out = []
    for ref in ("crystal", "afdb"):
        for T in (0.1, 0.3):
            fT = cluster_boot(cell(d, "generated", "mpnn", T))[0]
            dref = cluster_boot(cell(d, ref, "mpnn", T))[0]
            tot = dref - g
            asg = (fT - g) / tot
            print(f"  reference = MPNN on {ref:8s} bb, T={T}: total gap "
                  f"{tot:.4f}  -> assignment {100*asg:5.1f}%  backbone "
                  f"{100*(1-asg):5.1f}%")
            out.append((ref, T, 100 * asg))
    print("\n  spread in the headline percentage across these four equally")
    print(f"  defensible choices: {min(o[2] for o in out):.1f}% to "
          f"{max(o[2] for o in out):.1f}% assignment")

    print("\n  protein-level bootstrap CI on the split (crystal reference, T=0.1):")
    rg = np.random.default_rng(5)
    pg = cell(d, "generated", "native").groupby("tag").ratio.mean()
    pf = cell(d, "generated", "mpnn", 0.1).groupby("tag").ratio.mean()
    pc = cell(d, "crystal", "mpnn", 0.1).groupby("tag").ratio.mean()
    gi = pg.index.intersection(pf.index)
    bs = []
    for _ in range(4000):
        ig = rg.integers(0, len(gi), len(gi))
        ic = rg.integers(0, len(pc), len(pc))
        gg = pg.loc[gi].to_numpy()[ig].mean()
        ff = pf.loc[gi].to_numpy()[ig].mean()
        cc = pc.to_numpy()[ic].mean()
        bs.append(100 * (ff - gg) / (cc - gg))
    bs = np.array(bs)
    print(f"    assignment share = {np.mean(bs):.1f}% "
          f"[{np.percentile(bs,2.5):.1f}%, {np.percentile(bs,97.5):.1f}%]")

    print("\n=== the counter-hypothesis control, with the right bootstrap ===")
    for arm in ("crystal", "afdb"):
        nm, nlo, nhi, _ = cluster_boot(cell(d, arm, "native"))
        mm, mlo, mhi, _ = cluster_boot(cell(d, arm, "mpnn", 0.1))
        print(f"  {arm:8s} native {nm:.4f} [{nlo:.4f}, {nhi:.4f}]  vs "
              f"MPNN T=0.1 {mm:.4f} [{mlo:.4f}, {mhi:.4f}]  -> "
              f"{'MPNN not biased low' if mhi > nlo else 'MPNN IS biased low'}")


if __name__ == "__main__":
    main()
