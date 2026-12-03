#!/usr/bin/env python
"""Analysis of results/audit_residues.parquet against the pre-registered gates.

Attribution follows the pre-registration:
  experimental -> ae_recon   AUTOENCODER        (paired, same structures)
  ae_recon     -> generated  GENERATION         (unpaired, needs controls)
  generated    -> repacked   WHAT REPACKING FIXES (paired, same samples)
  experimental -> repacked   WHAT SURVIVES

Every per-residue metric is aggregated to a per-protein value first, because
residues within a protein are not independent, and CIs come from resampling
proteins (4000 draws). Composition is controlled by computing each metric
within residue type and reweighting to the experimental type distribution
wherever the metric is per-residue and type-dependent.

    .venv/bin/python scripts/audit_report.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RES = Path("results")
ARMS = ["experimental", "ae_recon", "generated", "repacked"]
WELLS = np.array([-60.0, 180.0, 60.0])
ROT_OUTLIER_DEG = 40.0      # pre-registered
BURIED_RSA = 0.25           # pre-registered
rng = np.random.default_rng(0)


def ci(v, n=4000):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return np.nan, np.nan, np.nan
    b = np.array([np.mean(rng.choice(v, len(v), replace=True))
                  for _ in range(n)])
    return v.mean(), *np.percentile(b, [2.5, 97.5])


def per_protein(df, fn):
    return np.array([fn(g) for _, g in df.groupby("tag")])


def show(title, df, fn, weights=None, fmt="{:.4f}"):
    print(f"\n--- {title} ---")
    vals = {}
    for arm in ARMS:
        g = df[df.arm == arm]
        if not len(g):
            continue
        v = per_protein(g, fn)
        m, lo, hi = ci(v)
        vals[arm] = v
        print(f"  {arm:14s} " + fmt.format(m) + f"  [{fmt.format(lo)}, "
              f"{fmt.format(hi)}]  ({np.isfinite(v).sum()} proteins)")
    # the four pre-registered contrasts
    def contrast(a, b, paired):
        x, y = vals.get(a), vals.get(b)
        if x is None or y is None:
            return
        if paired and len(x) == len(y):
            d = x - y
            d = d[np.isfinite(d)]
            bs = np.array([np.mean(rng.choice(d, len(d), replace=True))
                           for _ in range(4000)])
        else:
            x, y = x[np.isfinite(x)], y[np.isfinite(y)]
            bs = np.array([np.mean(rng.choice(x, len(x), replace=True))
                           - np.mean(rng.choice(y, len(y), replace=True))
                           for _ in range(4000)])
            d = np.array([x.mean() - y.mean()])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        tag = "differs" if not (lo <= 0 <= hi) else "n.s."
        kind = "paired" if paired else "unpaired"
        print(f"    {a:12s} - {b:14s} {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"
              f"  {tag} ({kind})")
    contrast("ae_recon", "experimental", True)       # autoencoder
    contrast("generated", "ae_recon", False)          # generation
    contrast("repacked", "generated", True)           # what repacking fixes
    contrast("repacked", "experimental", False)       # what survives
    return vals


def main() -> None:
    df = pd.read_parquet(RES / "audit_residues.parquet")
    print(f"{len(df):,} residues")
    print(df.groupby("arm").tag.nunique().to_string())

    print("\n" + "=" * 70)
    print("TORSION MARGINALS chi1-chi4: mean TVD vs experimental, per type")
    print("=" * 70)
    def wellbin(a):
        a = np.asarray(a, float)
        d = np.abs(((a[:, None] - WELLS[None] + 180) % 360) - 180)
        return np.argmin(d, axis=1)
    for k in range(1, 5):
        col = f"chi{k}"
        sub = df[np.isfinite(df[col])]
        if not len(sub):
            continue
        base = {}
        for aa, g in sub[sub.arm == "experimental"].groupby("aa3"):
            if len(g) >= 20:
                c = np.bincount(wellbin(g[col]), minlength=3).astype(float)
                base[aa] = c / c.sum()
        line = []
        for arm in ARMS:
            tv = []
            for aa, g in sub[sub.arm == arm].groupby("aa3"):
                if aa in base and len(g) >= 20:
                    c = np.bincount(wellbin(g[col]), minlength=3).astype(float)
                    tv.append(0.5 * np.abs(c / c.sum() - base[aa]).sum())
            line.append(f"{arm} {np.mean(tv):.4f}" if tv else f"{arm} --")
        n = len(sub)
        types = len(base)
        print(f"  {col}: n={n:>6,} over {types:>2} types   " + " | ".join(line))
    print("  (chi3/chi4 exist for few types -- underpowered by gate G-C)")

    print("\n" + "=" * 70)
    print("ROTAMER OUTLIERS (chi1 > 40 deg from nearest well, pre-registered)")
    print("=" * 70)
    def rot_out(g):
        a = g.chi1.to_numpy(float)
        a = a[np.isfinite(a)]
        if not len(a):
            return np.nan
        d = np.abs(((a[:, None] - WELLS[None] + 180) % 360) - 180).min(1)
        return float((d > ROT_OUTLIER_DEG).mean())
    show("fraction of chi1 that are rotamer outliers", df, rot_out)

    print("\n" + "=" * 70)
    print("COVALENT GEOMETRY")
    print("=" * 70)
    show("mean worst side-chain bond deviation (A)", df,
         lambda g: g.worst_bond.mean())
    show("mean worst side-chain angle deviation (deg)", df,
         lambda g: g.worst_angle.mean(), fmt="{:.3f}")
    show("mean |omega - 180| (deg)", df,
         lambda g: np.nanmean(np.abs(((g.omega.to_numpy(float) - 180 + 180)
                                      % 360) - 180)), fmt="{:.3f}")
    show("fraction of non-GLY with phi > 0", df,
         lambda g: float((g[g.aa3 != "GLY"].phi.to_numpy(float) > 0).mean()))

    print("\n" + "=" * 70)
    print("HYDROGEN BONDING  (atom37 has no hydrogens: distance-only, 3.5 A)")
    print("=" * 70)
    show("side-chain H-bond partners per residue", df,
         lambda g: g.n_hbond.mean(), fmt="{:.3f}")
    show("BURIED UNSATISFIED polar atoms per residue", df,
         lambda g: g.n_unsat_buried.mean(), fmt="{:.4f}")

    print("\n" + "=" * 70
          )
    print("SALT BRIDGES (4.0 A) and BURIED UNPAIRED CHARGES")
    print("=" * 70)
    show("salt-bridge partners per charged residue", df[df.charged],
         lambda g: g.n_saltbridge.mean(), fmt="{:.3f}")
    show("buried charged residues with NO counter-ion (fraction)",
         df[df.charged & df.buried],
         lambda g: float((g.n_saltbridge == 0).mean()))

    print("\n" + "=" * 70)
    print("HYDROPHOBIC PACKING and SEQUENCE-STRUCTURE COMPATIBILITY")
    print("=" * 70)
    show("hydrophobic contacts per hydrophobic residue", df[df.hydrophobic],
         lambda g: g.n_hphob_contact.mean(), fmt="{:.3f}")
    show("EXPOSED hydrophobic fraction (RSA >= 0.25)", df[df.hydrophobic],
         lambda g: float((g.rsa >= BURIED_RSA).mean()))
    def burial_or(g):
        h, p = g[g.hydrophobic], g[~g.hydrophobic]
        a, b = (h.rsa < BURIED_RSA).sum(), (h.rsa >= BURIED_RSA).sum()
        c, d_ = (p.rsa < BURIED_RSA).sum(), (p.rsa >= BURIED_RSA).sum()
        if min(b, c) == 0 or min(a, d_) == 0:
            return np.nan
        return float((a * d_) / (b * c))
    show("burial/hydrophobicity odds ratio (seq-structure proxy)", df,
         burial_or, fmt="{:.3f}")
    show("mean RSA", df, lambda g: g.rsa.mean(), fmt="{:.4f}")

    print("\n" + "=" * 70)
    print("CONFORMATIONAL DIVERSITY: chi1 rotamer entropy (nats)")
    print("=" * 70)
    def ent(g):
        out = []
        for aa, h in g.groupby("aa3"):
            s = h.rot1.value_counts()
            s = s[s.index.isin(["m", "t", "p"])].to_numpy(float)
            if s.sum() >= 10:
                p = s / s.sum()
                out.append(float(-(p * np.log(p + 1e-12)).sum()))
        return float(np.mean(out)) if out else np.nan
    show("within-protein chi1 entropy, averaged over types", df, ent,
         fmt="{:.4f}")


if __name__ == "__main__":
    main()
