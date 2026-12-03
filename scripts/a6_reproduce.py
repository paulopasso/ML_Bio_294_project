#!/usr/bin/env python
"""AGENT 6 / independent reproduction of claims R1-R3, plus attacks A1/A3/A4.

Same protein population as `results/hydrophobic_patches.parquet` (joined on
`tag`), so the ONLY thing that differs is the implementation: my own PDB
parser, Biopython Shrake-Rupley SASA, hand-typed Tien table, and scipy
connected components.

Three burial definitions are carried side by side, which is the point:

  rsa      all heavy atoms / Tien MAX_ASA        -- the project's definition,
                                                   CIRCULAR: a side chain's own
                                                   atoms set its own exposure
  bbrsa    N, CA, C, O, CB only / 129 A^2 (ALA)  -- identity-FREE: that atom
                                                   set and the CB position are
                                                   fixed by the backbone
  nbr10    CB neighbours within 10 A             -- identity-free, no SASA

If the LD1 deficit is an identity-ASSIGNMENT phenomenon it must appear under
all three. If it is partly a side-chain-PLACEMENT phenomenon (LD1 tucks its
hydrophobics in, lowering their own RSA) it shrinks under bbrsa and nbr10.

    .venv/bin/python scripts/a6_reproduce.py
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

RES = Path("results")
ALA_MAX = 129.0            # Tien theoretical ALA = exactly the N,CA,C,O,CB set
OUT = RES / "a6_reproduce.parquet"


def structures():
    """Yield (arm, tag, st) over exactly the population the project used."""
    ref = pd.read_parquet(RES / "hydrophobic_patches.parquet")
    want = {a: set(g.tag) for a, g in ref.groupby("arm")}
    for arm, src in (("experimental", "data/crystal"), ("afdb", "data/structures")):
        for t in sorted(want[arm]):
            p = Path(src) / f"{t}.pdb"
            if not p.exists():
                continue
            st = L.read_pdb(p)
            if st is None:
                continue
            yield arm, t, st
    from laprot import knob
    for s in knob.load_bank(RES / "knob_samples.npz"):
        if s["tag"] in want["generated"]:
            yield "generated", s["tag"], L.from_atom37(s["X"], s["aa"])


def ratio(h, expo):
    if expo.sum() < 10 or h.mean() <= 0:
        return np.nan
    return float(h[expo].mean() / h.mean())


def main() -> None:
    rows = []
    for k, (arm, tag, st) in enumerate(structures()):
        names = st["names"]
        n = len(names)
        sasa, rsa = L.rsa_of(st)
        bb = L.sasa_biopython(st, subset={"N", "CA", "C", "O", "CB"})
        bbrsa = bb / ALA_MAX
        nbr = L.nbr_count(st)
        cb = L.cb_points(st)
        h = np.isin(names, list(L.HYD9))
        h6 = np.isin(names, list(L.HYD6))
        rec = dict(arm=arm, tag=tag, L=n, hyd_frac=float(h.mean()))
        # --- patches, three exposure definitions -------------------------
        for nm, ex in (("rsa", rsa >= 0.25),
                       ("bbrsa", bbrsa >= np.quantile(bbrsa, 0.5)),
                       ("nbr", nbr <= np.quantile(nbr, 1 / 3))):
            ps = L.patch_sizes(cb, h & ex)
            rec[f"largest_{nm}"] = ps[0] if ps else 0
            rec[f"nge3_{nm}"] = int(sum(1 for v in ps if v >= 3))
        rec["exposed_hyd_sasa"] = float(sasa[h & (rsa >= 0.25)].sum())
        rec["n_exposed_hyd"] = int((h & (rsa >= 0.25)).sum())
        # --- surf_ratio, three burial definitions ------------------------
        rec["sr_rsa"] = ratio(h, rsa > 0.5)
        rec["sr_rsa_strict"] = ratio(h6, rsa > 0.5)
        rec["sr_bbrsa"] = ratio(h, bbrsa > 0.5)
        rec["sr_bbrsa_terc"] = ratio(h, bbrsa >= np.quantile(bbrsa, 2 / 3))
        rec["sr_nbr"] = ratio(h, nbr <= np.quantile(nbr, 1 / 3))
        # pooled-statistic ingredients (A4): counts, not ratios
        for nm, ex in (("rsa", rsa > 0.5), ("bbrsa", bbrsa > 0.5),
                       ("nbr", nbr <= np.quantile(nbr, 1 / 3))):
            rec[f"nexp_{nm}"] = int(ex.sum())
            rec[f"nexph_{nm}"] = int((h & ex).sum())
        rec["n_hyd"] = int(h.sum())
        rows.append(rec)
        if (k + 1) % 40 == 0:
            print(f"  {k + 1} structures", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT, index=False)
    print(f"\nwrote {OUT}: {len(df)} proteins "
          f"{df.arm.value_counts().to_dict()}\n")

    ARMS = ("experimental", "afdb", "generated")

    def show(col, label, fn=None):
        print(f"--- {label} ---")
        for a in ARMS:
            g = df[df.arm == a]
            v = (g[col].to_numpy(float) if fn is None else fn(g))
            m, lo, hi = L.boot_mean(v)
            print(f"  {a:13s} {m:8.4f} [{lo:7.4f}, {hi:7.4f}]  (n={len(g)})")
        print()

    print("=== R1/R2  P(largest exposed hydrophobic patch >= 6) ===")
    print("    claimed: generated 0.025, crystal 0.378, AFDB 0.656")
    show("largest_rsa", "P(>=6), project burial definition (RSA >= 0.25)",
         lambda g: (g.largest_rsa >= 6).astype(float).to_numpy())
    print("=== A1  the same thing under IDENTITY-FREE exposure ===")
    show("largest_bbrsa", "P(>=6), backbone-only SASA, upper half exposed",
         lambda g: (g.largest_bbrsa >= 6).astype(float).to_numpy())
    show("largest_nbr", "P(>=6), CB-neighbour exposed tercile",
         lambda g: (g.largest_nbr >= 6).astype(float).to_numpy())

    print("=== R3  surf_ratio = P(hyd | exposed) / own hydrophobic fraction ===")
    print("    claimed: generated 0.16, crystal 0.59, AFDB 0.65")
    show("sr_rsa", "surf_ratio, RSA > 0.5 (project definition)")
    print("=== A1  surf_ratio under identity-free burial ===")
    show("sr_bbrsa", "surf_ratio, backbone-only RSA > 0.5")
    show("sr_bbrsa_terc", "surf_ratio, backbone-only upper tercile")
    show("sr_nbr", "surf_ratio, CB-neighbour exposed tercile")
    show("sr_rsa_strict", "surf_ratio, strict hydrophobic set (VLIMFW)")

    print("=== A4  mean-of-ratios vs POOLED ratio (same data) ===")
    for nm, lab in (("rsa", "RSA > 0.5"), ("bbrsa", "bbRSA > 0.5"),
                    ("nbr", "CB-nbr tercile")):
        print(f"  {lab}:")
        for a in ARMS:
            g = df[df.arm == a]
            mr = L.boot_mean(g[f"sr_{nm}"].to_numpy(float))[0]
            pooled = (g[f"nexph_{nm}"].sum() / g[f"nexp_{nm}"].sum()) / \
                     (g.n_hyd.sum() / g.L.sum())
            print(f"    {a:13s} mean-of-ratios {mr:7.4f}   pooled {pooled:7.4f}"
                  f"   bias {mr - pooled:+.4f}")
        print()

    print("=== A3  length matching ===")
    for a in ARMS:
        g = df[df.arm == a]
        print(f"  {a:13s} L mean {g.L.mean():6.1f} median {g.L.median():6.0f}"
              f"  range [{g.L.min()}, {g.L.max()}]")
    print("\n  P(>=6) restricted to a common length window:")
    for lo, hi in ((60, 160), (100, 200), (140, 320)):
        line = f"    L in [{lo},{hi}]: "
        for a in ARMS:
            g = df[(df.arm == a) & (df.L >= lo) & (df.L <= hi)]
            line += f"{a[:4]} {(g.largest_rsa >= 6).mean():.3f} (n={len(g)})  "
        print(line)

    print("\n=== D-check: is the deficit robust to the exposure threshold? ===")
    print("  (threshold sensitivity was never swept upstream)")
    for a in ARMS:
        g = df[df.arm == a]
        print(f"  {a:13s} patches>=3 rsa {g.nge3_rsa.mean():.3f} | "
              f"bbrsa {g.nge3_bbrsa.mean():.3f} | nbr {g.nge3_nbr.mean():.3f}")


if __name__ == "__main__":
    main()
