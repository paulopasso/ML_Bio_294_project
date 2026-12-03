#!/usr/bin/env python
"""AGENT 6 / attack A1: is the surface-hydrophobic deficit partly circular?

RSA is computed FROM a residue's own side-chain atoms. So two different
things both lower a residue's RSA:

  (i)  ASSIGNMENT -- the model put a polar residue at a backbone-exposed
       position and a hydrophobic one at a backbone-buried position;
  (ii) PLACEMENT  -- the model put a hydrophobic residue at a
       backbone-exposed position but folded its side chain back against the
       protein, so the side chain's own atoms report it as buried.

Every project claim is phrased as (i) ("identity assignment", "a count
deficit, not a placement deficit"), but the metric cannot separate them.
`scripts/a6_reproduce.py` already shows the pooled deficit falling from 3.4x
(RSA) to 1.6x (backbone-only SASA). That could be real circularity OR mere
ATTENUATION: the backbone-only measure is coarser, so it shrinks ANY effect
toward the null -- crystal's own surf_ratio also rises, 0.59 -> 0.79.

This script separates them with conditional probabilities that each isolate
one step, on the SAME residues:

  step 1 (pure assignment, identity-free conditioning)
      P(hydrophobic | backbone-exposed) / own hydrophobic fraction
  step 2 (pure placement, identity held fixed)
      P(RSA > 0.5 | hydrophobic AND backbone-exposed)
      and the same for polar residues as a within-arm reference, so an arm
      that simply has a tighter structure overall cancels out.

If step 2 is equal across arms, the deficit is assignment and the project's
framing is right. If LD1 is low on step 2 as well, part of what is being
reported as missing surface hydrophobics is side chains that ARE at exposed
backbone positions but are folded inward.

    .venv/bin/python scripts/a6_circularity.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import a6_lib as L  # noqa: E402
from a6_reproduce import structures, ALA_MAX  # noqa: E402

RES = Path("results")


ARMS = ("experimental", "afdb", "generated")
CELLS = ["n", "h", "rg", "h_rg", "bbe", "h_bbe", "h_bbe_rg", "p_bbe",
         "p_bbe_rg", "nbe", "h_nbe"]


def build():
    """One pass over the structures -> per-residue parquet + per-protein cells."""
    if (RES / "a6_residues.parquet").exists():
        R = pd.read_parquet(RES / "a6_residues.parquet")
        print(f"reusing {RES / 'a6_residues.parquet'}: {len(R)} residues")
        return R
    rows = []
    for k, (arm, tag, st) in enumerate(structures()):
        names = st["names"]
        _, rsa = L.rsa_of(st)
        bb = L.sasa_biopython(st, subset={"N", "CA", "C", "O", "CB"}) / ALA_MAX
        nbr = L.nbr_count(st)
        h = np.isin(names, list(L.HYD9))
        rows.append(pd.DataFrame(dict(
            arm=arm, tag=tag, name=names, rsa=rsa, bb=bb, nbr=nbr, hyd=h,
            bb_exposed=bb >= np.quantile(bb, 2 / 3),
            nbr_exposed=nbr <= np.quantile(nbr, 1 / 3))))
        if (k + 1) % 60 == 0:
            print(f"  {k + 1}", flush=True)
    R = pd.concat(rows, ignore_index=True)
    R.to_parquet(RES / "a6_residues.parquet", index=False)
    print(f"wrote {RES / 'a6_residues.parquet'}: {len(R)} residues")
    return R


def cells_of(R):
    """Per-protein sufficient statistics, so every ratio below is a ratio of
    sums and the protein-level bootstrap is one matrix index + one sum."""
    out = {}
    for arm in ARMS:
        g = R[R.arm == arm]
        rg_ = g.rsa > 0.5
        h, b, nb = g.hyd.to_numpy(), g.bb_exposed.to_numpy(), g.nbr_exposed.to_numpy()
        rr = rg_.to_numpy()
        d = pd.DataFrame(dict(tag=g.tag, n=1, h=h, rg=rr, h_rg=h & rr,
                              bbe=b, h_bbe=h & b, h_bbe_rg=h & b & rr,
                              p_bbe=~h & b, p_bbe_rg=~h & b & rr,
                              nbe=nb, h_nbe=h & nb))
        out[arm] = d.groupby("tag")[CELLS].sum().to_numpy(float)
    return out


def pboot(C, fn, seed=21, n=4000):
    rg = np.random.default_rng(seed)
    res = {}
    for arm in ARMS:
        M = C[arm]
        pt = fn(M.sum(0))
        b = np.array([fn(M[rg.integers(0, len(M), len(M))].sum(0))
                      for _ in range(n)])
        b = b[np.isfinite(b)]
        res[arm] = (float(pt), float(np.percentile(b, 2.5)),
                    float(np.percentile(b, 97.5)))
    return res


def main() -> None:
    R = build()
    C = cells_of(R)
    ix = {c: i for i, c in enumerate(CELLS)}

    def show(label, fn):
        print(f"--- {label} ---")
        r = pboot(C, fn)
        for a in ARMS:
            m, lo, hi = r[a]
            print(f"  {a:13s} {m:7.4f} [{lo:.4f}, {hi:.4f}]")
        nat = max(r["experimental"][0], r["afdb"][0])
        print(f"  natural(best)/generated = "
              f"{nat / max(r['generated'][0], 1e-9):.2f}x\n")
        return r

    print("\n=== THE CIRCULAR MEASURE (project definition) ===")
    rsa_sr = show("P(hyd | RSA>0.5) / own hydrophobic fraction",
                  lambda v: (v[ix["h_rg"]] / v[ix["rg"]])
                  / (v[ix["h"]] / v[ix["n"]]))

    print("=== STEP 1: pure ASSIGNMENT, identity-free conditioning ===")
    bb_sr = show("P(hyd | backbone-exposed tercile) / own hyd fraction",
                 lambda v: (v[ix["h_bbe"]] / v[ix["bbe"]])
                 / (v[ix["h"]] / v[ix["n"]]))
    show("P(hyd | CB-neighbour exposed tercile) / own hyd fraction",
         lambda v: (v[ix["h_nbe"]] / v[ix["nbe"]])
         / (v[ix["h"]] / v[ix["n"]]))

    print("=== STEP 2: pure PLACEMENT, identity held fixed ===")
    show("P(RSA>0.5 | hydrophobic AND backbone-exposed)",
         lambda v: v[ix["h_bbe_rg"]] / v[ix["h_bbe"]])
    show("P(RSA>0.5 | POLAR AND backbone-exposed)   [within-arm reference]",
         lambda v: v[ix["p_bbe_rg"]] / v[ix["p_bbe"]])
    rr = show("ratio of the two (hyd vs polar, SAME backbone-exposed set)",
              lambda v: (v[ix["h_bbe_rg"]] / v[ix["h_bbe"]])
              / (v[ix["p_bbe_rg"]] / v[ix["p_bbe"]]))

    print("=== DECOMPOSITION of the RSA-based deficit (log scale) ===")
    for nat in ("afdb", "experimental"):
        tot = np.log(rsa_sr[nat][0] / rsa_sr["generated"][0])
        a_t = np.log(bb_sr[nat][0] / bb_sr["generated"][0])
        p_t = np.log(rr[nat][0] / rr["generated"][0])
        print(f"  reference {nat}:  total {tot:+.4f}"
              f"   assignment {a_t:+.4f} ({100*a_t/tot:4.0f}%)"
              f"   placement {p_t:+.4f} ({100*p_t/tot:4.0f}%)"
              f"   residual {tot-a_t-p_t:+.4f} "
              f"({100*(tot-a_t-p_t)/tot:4.0f}%)")

    print("\n=== ATTENUATION: each measure's dynamic range, from a shuffle")
    print("    that must send every ratio to exactly 1.0 ===")
    rgn = np.random.default_rng(3)
    for a in ARMS:
        g = R[R.arm == a]
        line = f"  {a:13s}"
        for nm, col in (("RSA>0.5", None), ("bb terc", "bb_exposed"),
                        ("nbr terc", "nbr_exposed")):
            m = (g.rsa > 0.5).to_numpy() if col is None else g[col].to_numpy()
            real = g.hyd.to_numpy()[m].mean() / g.hyd.mean()
            sh = []
            for _ in range(10):
                hs = np.concatenate([rgn.permutation(d.hyd.to_numpy())
                                     for _, d in g.groupby("tag", sort=False)])
                sh.append(hs[m].mean() / hs.mean())
            line += (f"  {nm}: real {real:.3f} shuf {np.mean(sh):.3f}"
                     f" |1-real| {abs(1-real):.3f}")
        print(line)
    print("\n  A measure with a SMALLER |1-real| on NATURAL proteins has less")
    print("  dynamic range, so it shrinks every arm's effect. Compare the")
    print("  natural/generated RATIOS above, not the raw distances from 1.")


if __name__ == "__main__":
    main()
