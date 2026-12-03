#!/usr/bin/env python
"""Two confounders that could overturn the audit's largest effect.

The audit found generated proteins bury hydrophobics far more aggressively
than crystals: burial/hydrophobicity odds ratio 29.2 against 4.5, exposed
hydrophobic fraction 0.135 against 0.337. Two alternative explanations must be
eliminated before that is called a model deficiency.

CONFOUNDER 1 -- crystal interfaces. `load_atom37` keeps CHAIN A only. In a
    multimeric crystal the residues at a subunit interface are genuinely
    buried in the biological assembly but look EXPOSED once the partners are
    discarded. That inflates the crystal arm's exposed-hydrophobic fraction
    and deflates its odds ratio, manufacturing the gap.

CONFOUNDER 2 -- the wrong reference distribution. La-Proteina is trained on
    AFDB, not on the PDB. AFDB entries are single-chain AlphaFold models of
    monomers, which is also what LD1 generates. If AFDB monomers look like the
    generated proteins, then LD1 is reproducing its TRAINING distribution
    faithfully and the "deficiency" is a dataset difference, not a model
    failure. This is the more dangerous of the two, because it would
    invalidate using crystals as the target at all.

Both are addressed by the same arm: AFDB predicted monomers, filtered to the
project's standard population (length 40-320, mean pLDDT >= 80).

    .venv/bin/python scripts/audit_afdb_control.py --proteins 90
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")
from laprot.constants import AA_INDEX  # noqa: E402
from laprot.features import load_atom37  # noqa: E402

from audit_structural import analyse  # noqa: E402

RES = Path("results")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proteins", type=int, default=90)
    ap.add_argument("--structures", type=Path, default=Path("data/structures"))
    ap.add_argument("--min-plddt", type=float, default=80.0)
    args = ap.parse_args()

    geom = np.load(RES / "sidechain_geometry.npy", allow_pickle=True).item()
    out, n = [], 0
    for p in sorted(args.structures.glob("*.pdb")):
        if n >= args.proteins:
            break
        try:
            st = load_atom37(p)
        except Exception:
            continue
        L = len(st["resname"])
        if not 40 <= L <= 320:
            continue
        if float(np.mean(st["plddt"])) < args.min_plddt:
            continue
        aa = np.array([AA_INDEX.get(r, 20) for r in st["resname"]])
        if (aa >= 20).any():
            continue
        X, M = np.nan_to_num(st["coords"]), st["mask"]
        d = analyse(X, M, aa, f"a_{p.stem}", geom)
        d["arm"] = "afdb"
        out.append(d)
        n += 1
        if n % 20 == 0:
            print(f"  afdb {n}/{args.proteins}", flush=True)

    df = pd.concat(out, ignore_index=True)
    df.to_parquet(RES / "audit_afdb.parquet", index=False)
    print(f"\nwrote results/audit_afdb.parquet: {len(df):,} residues from "
          f"{df.tag.nunique()} AFDB monomers\n")

    full = pd.concat([pd.read_parquet(RES / "audit_residues.parquet"), df],
                     ignore_index=True)
    rng = np.random.default_rng(0)
    BUR = 0.25

    def per(g, fn):
        return np.array([fn(h) for _, h in g.groupby("tag")])

    def burial_or(g):
        h, q = g[g.hydrophobic], g[~g.hydrophobic]
        a, b = (h.rsa < BUR).sum(), (h.rsa >= BUR).sum()
        c, e = (q.rsa < BUR).sum(), (q.rsa >= BUR).sum()
        if min(b, c) == 0 or min(a, e) == 0:
            return np.nan
        return float((a * e) / (b * c))

    metrics = [
        ("burial/hydrophobicity odds ratio", burial_or, "{:.3f}"),
        ("exposed hydrophobic fraction",
         lambda g: float((g[g.hydrophobic].rsa >= BUR).mean()), "{:.4f}"),
        ("hydrophobic contacts per hydrophobic residue",
         lambda g: g[g.hydrophobic].n_hphob_contact.mean(), "{:.3f}"),
        ("mean RSA", lambda g: g.rsa.mean(), "{:.4f}"),
        ("chi1 rotamer-outlier fraction (>40 deg)",
         lambda g: float((np.abs(((g.chi1.to_numpy(float)[:, None]
                                   - np.array([-60., 180., 60.])[None] + 180)
                                  % 360) - 180).min(1) > 40)[
             np.isfinite(g.chi1.to_numpy(float))].mean()), "{:.4f}"),
        ("buried unsatisfied polar atoms per residue",
         lambda g: g.n_unsat_buried.mean(), "{:.4f}"),
    ]
    order = ["experimental", "afdb", "ae_recon", "generated", "repacked"]
    for name, fn, f in metrics:
        print(f"--- {name} ---")
        vals = {}
        for arm in order:
            g = full[full.arm == arm]
            if not len(g):
                continue
            v = per(g, fn)
            v = v[np.isfinite(v)]
            bs = np.array([np.mean(rng.choice(v, len(v), replace=True))
                           for _ in range(4000)])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            vals[arm] = v
            print(f"  {arm:14s} " + f.format(v.mean())
                  + f"  [{f.format(lo)}, {f.format(hi)}]  ({len(v)})")
        for a, b in (("afdb", "experimental"), ("generated", "afdb")):
            x, y = vals.get(a), vals.get(b)
            if x is None or y is None:
                continue
            bs = np.array([np.mean(rng.choice(x, len(x), replace=True))
                           - np.mean(rng.choice(y, len(y), replace=True))
                           for _ in range(4000)])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            tag = "differs" if not (lo <= 0 <= hi) else "n.s."
            print(f"    {a:10s} - {b:13s} {x.mean() - y.mean():+.4f} "
                  f"[{lo:+.4f}, {hi:+.4f}]  {tag}")
        print()


if __name__ == "__main__":
    main()
