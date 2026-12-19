#!/usr/bin/env python
"""T13 step 2: assemble the budget table from the task outputs.

The table the plan asks for --- dimensions consumed by identity, by backbone,
by side-chain conformation, by symmetry bookkeeping, and unexplained --- is
assembled here rather than typed into the report, so that every cell traces to
a file and a key and re-running the pipeline updates it.

**The table is a budget heuristic and not a partition, and the caption says so
rather than a footnote.** The shares come from different measurements in
different units, pushed onto a common "equivalent dimensions out of eight"
scale, and the subspaces they describe are not orthogonal --- T9 measures the
smallest principal angle between the leading between-class and within-class
subspaces and it is nowhere near 90 degrees. The columns therefore do not sum
to eight and must not be made to.

Each row states its own provenance:

  identity        effective rank of the between-class scatter S_b (T9 step 1),
                  the number of dimensions identity actually consumes
  conformation    mean fiber dimension over types with at least one chi,
                  minus the chi-less floor (T9 step 2) --- the part of the
                  within-type cloud that scales with chi count
  non-conformational
                  the GLY/ALA floor itself (T9 step 2): fiber dimension in
                  types that have no chi at all, so it cannot be side chain
  backbone        the share of that floor attributable to backbone placement,
                  from T11's ablation ladder
  symmetry        variance along the ordering-sensitive direction as a
                  fraction of within-type variance (T12 step 4), in dimensions
  unexplained     T9 step 3's residual: latent variance no measured property
                  accounts for
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load(p):
    q = Path(p)
    return json.loads(q.read_text()) if q.exists() else None


def main() -> int:
    bud = load("results/budget_meta.json")
    pay = load("results/payload_meta.json")
    sym = load("results/symmetry_meta.json")
    if bud is None:
        print("results/budget_meta.json missing; run scripts/t9_budget.py")
        return 1

    D = 8
    rows = []
    sc = bud["scatter_canonical"]
    fib = bud["fiber"]

    rows.append(dict(
        component="identity",
        dims=float(sc["spectrum_between"]["participation_ratio"]),
        dims_95=float(sc["spectrum_between"]["n_components_95"]),
        basis="participation ratio of S_b",
        source="T9 step 1 · budget_meta.scatter_canonical.spectrum_between"))

    have = {aa: v for aa, v in fib.items() if "fiber_dim" in v}
    chi_less = [v["fiber_dim"] for aa, v in have.items() if v["n_chi"] == 0]
    chi_full = [v["fiber_dim"] for aa, v in have.items()
                if v["n_chi"] and aa != "PRO"]
    floor = float(np.mean(chi_less)) if chi_less else np.nan
    rows.append(dict(
        component="side-chain conformation",
        dims=float(np.mean(chi_full) - floor) if chi_full else np.nan,
        dims_95=None,
        basis="mean fiber dim of chi-bearing types minus the chi-less floor",
        source="T9 step 2 · budget_meta.fiber"))
    rows.append(dict(
        component="non-conformational payload (GLY/ALA floor)",
        dims=floor, dims_95=None,
        basis="fiber dim of types with no chi at all",
        source="T9 step 2 · budget_meta.fiber[GLY|ALA]"))

    if pay and "backbone_share" in pay:
        bs = pay["backbone_share"].get("nco")
        rows.append(dict(
            component="  of which backbone placement",
            dims=(float(bs) * floor if bs is not None and np.isfinite(floor)
                  else np.nan),
            dims_95=None,
            basis=f"backbone share {bs:.3f} of the chi-less floor"
                  if bs is not None else "n/a",
            source="T11 step 2 · payload_meta.backbone_share.nco"))

    if sym and sym.get("ordering_cost"):
        # Prefer the held-out variance share (T12 step 4b). The step-4 figure
        # is measured along a direction fitted to the same latents, so it is
        # inflated --- for GLU it is 0.369 in sample and 0.124 held out, which
        # is the isotropic expectation, i.e. no real ordering signal at all.
        # Putting the in-sample number in a summary table would overstate this
        # row for exactly the type that does not show the effect.
        pax = (sym or {}).get("ordering_principal_axis", {})
        vals, held = [], 0
        for aa, v in sym["ordering_cost"].items():
            fd = v.get("fiber_dim")
            if not fd:
                continue
            f = pax.get(aa, {}).get("fraction_heldout")
            if f is not None:
                held += 1
            else:
                f = v.get("fraction")
            if f is not None:
                vals.append(f * fd)
        rows.append(dict(
            component="symmetry bookkeeping (atom ordering)",
            dims=float(np.mean(vals)) if vals else np.nan, dims_95=None,
            basis=f"mean over {len(vals)} symmetric types of (held-out "
                  f"variance share along the ordering direction) x fiber dim"
                  + ("" if held == len(vals) else f"; {held}/{len(vals)} "
                     "held out, the rest in sample"),
            source="T12 step 4b · symmetry_meta.ordering_principal_axis"))

    varnt = bud.get("payload", {}).get("chi_continuous", {})
    if varnt:
        res = [v["cumulative"][-1]["residual"] for v in varnt.values()
               if v["cumulative"][-1]["residual"] is not None]
        sw_pr = float(sc["spectrum_within"]["participation_ratio"])
        rows.append(dict(
            component="unexplained by any measured property",
            dims=float(np.mean(res)) * sw_pr if res else np.nan, dims_95=None,
            basis=f"mean residual {np.mean(res):.3f} of within-type variance "
                  f"x PR(S_w) {sw_pr:.2f}" if res else "n/a",
            source="T9 step 3 · budget_meta.payload.chi_continuous"))

    w = max(len(r["component"]) for r in rows) + 2
    print(f"\n{'component':<{w}} {'dims (of 8)':>12}   basis")
    print("-" * (w + 14 + 60))
    for r in rows:
        d = r["dims"]
        print(f"{r['component']:<{w}} {d:>12.2f}   {r['basis']}"
              if d is not None and np.isfinite(d)
              else f"{r['component']:<{w}} {'n/a':>12}   {r['basis']}")
    tot = sum(r["dims"] for r in rows
              if r["dims"] is not None and np.isfinite(r["dims"])
              and not r["component"].startswith("  "))
    ang = min(sc["principal_angles_deg"])
    print("-" * (w + 14 + 60))
    print(f"{'sum of listed shares':<{w}} {tot:>12.2f}   "
          f"NOT a partition: the subspaces are non-orthogonal (smallest "
          f"principal angle {ang:.1f} deg),")
    print(f"{'':<{w}} {'':>12}   so these shares overlap and need not sum to "
          f"{D}.")

    out = Path("results/summary/budget_table.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    import csv
    with out.open("w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=["component", "dims", "dims_95",
                                             "basis", "source"])
        wtr.writeheader()
        for r in rows:
            wtr.writerow(r)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
