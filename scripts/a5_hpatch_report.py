#!/usr/bin/env python
"""hpatch as a PRE-REGISTERED FOLLOW-UP, not a replacement for anything frozen.

Status, stated before any number. The metric freeze stands at `a7-1.0`. Agent 7
predicted in its section 6.2 that hpatch would STABILISE the method contrast --
that is, it would most likely FLATTER our arms -- and refused to re-freeze on
it, because adopting a statistic after seeing how it ranks your own arms is
exactly the metric-shopping the protocol forbids. That reasoning binds here.

So this is reported as an independent check with a declared direction of likely
bias: **if the gain survives hpatch, that is corroboration and nothing more; if
it vanishes, that is the stronger result and it leads.** The asymmetry is
deliberate, because a statistic expected to flatter us can only be trusted when
it fails to.

WHAT IS NEW HERE, and what is deliberately not. Agent 7 already ran the
area-weighted, alphabet-free null on the AMOUNT of exposed hydrophobic area
(`exposed_hyd_sasa`, `sap_atom_max`) and found the null still wins, paired,
with no alphabet at all. That is not repeated. This implements hpatch proper --
union-find connected components over SASA-overlapping nonpolar atoms, each
patch scored by its own area (Jacak, Leaver-Fay & Kuhlman, Proteins 2012,
PMID 22223219) -- which is the CLUSTERING statistic, and reports where the null
lands on patch area specifically, since clustering can behave differently from
amount and that is the open question.

THE OVER-MERGING FINDING, which came out of calibrating on natives alone and
which independently reproduces Lijnzaad's published objection: under the
LITERAL expanded-sphere adjacency (tol 0, floor 0) the entire exposed nonpolar
surface of every structure forms ONE component -- natives included. Since the
paper's own claim is that natives are not one big patch, the literal reading
cannot be the implementation they used. Surfaces are roughly half nonpolar by
area, so bare contiguity percolates. Hence the grid: no adjacency parameter is
chosen, every conclusion is evaluated at all four points, and if they agree the
ambiguity does not matter.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
sys.path.insert(0, str(HERE))
import a5_hpatch as HP                                        # noqa: E402

NDRAW = 4000
SFX = [f"_t{t:g}_f{f:g}".replace(".", "p").replace("-", "m")
       for t, f in HP.GRID]
LBL = {s: f"tol={t:g}, floor={f:g}" for s, (t, f) in zip(SFX, HP.GRID)}


def ci(v, w, rng):
    v, w = np.asarray(v, float), np.asarray(w, float)
    v, w = v[~np.isnan(v)], w[~np.isnan(w)]
    if len(v) < 2 or len(w) < 2:
        return np.nan, np.nan, np.nan
    bs = (v[rng.integers(0, len(v), (NDRAW, len(v)))].mean(1)
          - w[rng.integers(0, len(w), (NDRAW, len(w)))].mean(1))
    return v.mean() - w.mean(), *np.percentile(bs, [2.5, 97.5])


def paired(a, b, col, rng):
    m = a[["parent_seed", "parent_index", col]].merge(
        b[["parent_seed", "parent_index", col]],
        on=["parent_seed", "parent_index"], suffixes=("_a", "_b"))
    if len(m) < 2:
        return np.nan, np.nan, np.nan, 0
    d = (m[f"{col}_a"] - m[f"{col}_b"]).to_numpy(float)
    d = d[~np.isnan(d)]
    bs = d[rng.integers(0, len(d), (NDRAW, len(d)))].mean(1)
    return d.mean(), *np.percentile(bs, [2.5, 97.5]), len(d)


def main():
    d = pd.read_parquet(RES / "a5_b4.parquet")
    try:
        nul = pd.read_parquet(RES / "a5_null.parquet")
        # a5_null writes rows straight from row_for, so it lacks the join keys
        # a5_b4.main adds. Derive them from the protein string, same rule.
        if "parent_seed" not in nul.columns:
            part = nul.protein.str.rsplit("_s", n=1).str[1].str.split("_")
            nul["parent_seed"] = part.str[0].astype(int)
            nul["parent_index"] = part.str[1].astype(int)
    except FileNotFoundError:
        nul = None
    if not any(c.startswith("hpatch") for c in d.columns):
        print("a5_b4.parquet has no hpatch columns; rebuild first")
        return
    rng = np.random.default_rng(0)
    print(__doc__)

    # ---------------- 0. the over-merging demonstration -------------------
    print("=" * 98)
    print("0. OVER-MERGING: the literal adjacency percolates, natives included")
    print("=" * 98)
    cr = d[d.armn == "crystal/none"]
    print(f"\n{'grid point':22s} {'crystal n_patches':>18s} "
          f"{'crystal max A^2':>16s} {'% of nonpolar area in largest':>30s}")
    for s in SFX:
        n = cr[f"hpatch_sc_n{s}"].mean()
        mx = cr[f"hpatch_sc_max{s}"].mean()
        tot = cr[f"hpatch_sc_total{s}"].mean()
        print(f"{LBL[s]:22s} {n:18.1f} {mx:16.1f} {100 * mx / tot:29.1f}%")
    print("\n  At the literal reading every native surface is ONE patch, which")
    print("  contradicts the paper's own premise. This reproduces Lijnzaad's")
    print("  objection from our own data and is why hpatch must be atom-level.")

    # ---------------- 1. patch AREA across arms ---------------------------
    print("\n" + "=" * 98)
    print("1. hpatch PATCH AREA (the clustering statistic) across arms, "
          "sidechain atoms, A^2 per protein")
    print("=" * 98)
    arms = [("b0/faspr", "B0 default", d), ("b4_i0/faspr", "B4 MPNN i0", d),
            ("b4_i1/faspr", "B4 MPNN i1", d), ("high/faspr", "B1 noise", d),
            ("comb_i0/faspr", "combination i0", d),
            ("comb_i1/faspr", "combination i1", d),
            ("crystal/none", "crystal", d), ("afdb/none", "AFDB", d)]
    if nul is not None and any(c.startswith("hpatch") for c in nul.columns):
        arms += [("shuf_mpnn/faspr", "NULL shuf MPNN", nul),
                 ("shuf_ld1/faspr", "NULL shuf LD1", nul)]
    for s in SFX:
        print(f"\n--- {LBL[s]} ---")
        print(f"    {'arm':18s} {'max A^2':>9s} {'max/res':>8s} "
              f"{'top3':>8s} {'n>=50':>6s} {'nonpolar frac':>14s}")
        for arm, lab, src in arms:
            g = src[src.armn == arm]
            if g.empty:
                continue
            print(f"    {lab:18s} {g[f'hpatch_sc_max{s}'].mean():9.1f} "
                  f"{g[f'hpatch_sc_max_per_res{s}'].mean():8.2f} "
                  f"{g[f'hpatch_sc_top3{s}'].mean():8.1f} "
                  f"{g[f'hpatch_sc_n_ge50{s}'].mean():6.1f} "
                  f"{g['hpatch_sc_frac'].mean():14.3f}")

    # ---------------- 2. the contrast, at every grid point ----------------
    print("\n" + "=" * 98)
    print("2. DOES THE GAIN SURVIVE hpatch? combination minus B4, patch area, "
          "every grid point")
    print("=" * 98)
    print("\n  (unpaired by construction: the arms sit on different parents)")
    for mi in (0, 1):
        c = d[d.armn == f"comb_i{mi}/faspr"]
        b = d[d.armn == f"b4_i{mi}/faspr"]
        print(f"\n  mpnn_i={mi}")
        for s in SFX:
            for col, nm in ((f"hpatch_sc_max{s}", "patch area"),
                            (f"hpatch_sc_top3{s}", "top-3 area")):
                dd, lo, hi = ci(c[col], b[col], rng)
                sig = "SIG" if not (lo <= 0 <= hi) else "ns "
                print(f"    {LBL[s]:22s} {nm:11s} {dd:+9.1f} "
                      f"[{lo:+8.1f}, {hi:+8.1f}] {sig}")

    # ---------------- 3. paired comb vs B1 --------------------------------
    print("\n" + "=" * 98)
    print("3. PAIRED: what does redesign do to patch area? combination minus "
          "B1, same parents")
    print("=" * 98)
    h = d[d.armn == "high/faspr"]
    for mi in (0, 1):
        c = d[d.armn == f"comb_i{mi}/faspr"]
        print(f"\n  mpnn_i={mi}")
        for s in SFX:
            dd, lo, hi, n = paired(c, h, f"hpatch_sc_max{s}", rng)
            sig = "SIG" if not (lo <= 0 <= hi) else "ns "
            print(f"    {LBL[s]:22s} patch area  {dd:+9.1f} "
                  f"[{lo:+8.1f}, {hi:+8.1f}] {sig}  n={n}")

    # ---------------- 4. where the null lands on patch AREA ---------------
    print("\n" + "=" * 98)
    print("4. WHERE DOES THE NULL LAND ON PATCH AREA? (the open question -- "
          "clustering, not amount)")
    print("=" * 98)
    if nul is None or not any(c.startswith("hpatch") for c in nul.columns):
        print("   a5_null.parquet has no hpatch columns yet.")
    else:
        print("\n  Paired against each permuted sequence's OWN parent "
              "backbone, which is\n  the form Agent 7 established as the "
              "defensible one -- unpaired, the\n  natural populations straddle "
              "the baseline (AFDB above it, crystals below).")
        # Each null is paired against the sequence it was permuted FROM, on
        # the identical backbone: shuf_mpnn against MPNN's own placement
        # (comb_i0), shuf_ld1 against LD1's own (high/faspr). That isolates
        # PLACEMENT, since composition is identical by construction.
        for nm, parent, plab in (
                ("shuf_mpnn/faspr", "comb_i0/faspr", "MPNN's own placement"),
                ("shuf_ld1/faspr", "high/faspr", "LD1's own placement")):
            sh = nul[nul.armn == nm]
            if sh.empty:
                continue
            print(f"\n  {nm} vs {plab}:")
            for s in SFX:
                col = f"hpatch_sc_max{s}"
                dd, lo, hi, n = paired(sh, d[d.armn == parent], col, rng)
                sig = ("SIG null HIGHER" if lo > 0 else
                       ("SIG null LOWER" if hi < 0 else "ns"))
                print(f"    {LBL[s]:22s} permuted - parent {dd:+9.1f} "
                      f"[{lo:+8.1f}, {hi:+8.1f}] {sig}  n={n}")
        sh = nul[nul.armn == "shuf_mpnn/faspr"]
        print("\n  And unpaired against the naturals, for the straddle check:")
        for s in SFX:
            col = f"hpatch_sc_max{s}"
            print(f"    {LBL[s]:22s} null {sh[col].mean():8.1f}  "
                  f"crystal {cr[col].mean():8.1f}  "
                  f"AFDB {d[d.armn == 'afdb/none'][col].mean():8.1f}")

    print("\n" + "=" * 98)
    print("READING THIS: hpatch was expected to flatter us (Agent 7 sec 6.2).")
    print("Survival is therefore weak evidence; vanishing is strong evidence.")
    print("=" * 98)


if __name__ == "__main__":
    main()
