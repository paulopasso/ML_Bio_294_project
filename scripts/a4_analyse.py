#!/usr/bin/env python
"""AGENT 4: scoring the cached guidance arms against the protocol's metrics.

Reads `results/a4_samples.npz` (written by `scripts/a4_sweep.py`) and scores
every cached protein with the metric definitions the protocol fixes. No
generation happens here, so it needs no compute lock.

Reused, not re-invented:
  patches / RSA          scripts/diag_hydrophobic_patches.py
  surf_ratio + validity  scripts/exp_correction_noise.py::measure
  chi1 / rotamers / H-bonds / salt bridges / buried-unsatisfied
                         scripts/audit_structural.py::analyse

Added here because nothing else computes them:
  AGGREGATION PROXY      total exposed hydrophobic SASA, and the area in A^2
                         of the largest exposed hydrophobic patch (the sum of
                         its members' SASA). Labelled a proxy: no
                         sequence-based aggregation predictor is installed.
                         Required by the protocol's aggregation caveat --
                         recovering surface hydrophobics may raise this, and
                         that must be reported, not assumed benign.

    .venv/bin/python scripts/a4_analyse.py --arms hinoise,rep_a1e3
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

import torch  # noqa: E402

from a4_projection import geom as covalent_geom  # noqa: E402
from diag_hydrophobic_patches import EXPOSED, HYD, patches, rsa_of  # noqa: E402
from exp_correction_noise import measure  # noqa: E402
from laprot.constants import AA3, ATOM37_INDEX, MAX_ASA  # noqa: E402
from laprot.encoder import _add_paths  # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc  # noqa: E402

RES = Path("results")
BANK = RES / "a4_samples.npz"
iCA, iCB = ATOM37_INDEX["CA"], ATOM37_INDEX["CB"]
ROT_OK = sorted(set(AA3) - {"ALA", "GLY", "PRO"})


def patch_areas(X, am, aa):
    """Aggregation proxy. Returns (total exposed hydrophobic SASA,
    largest exposed hydrophobic patch area in A^2, largest patch size)."""
    names = np.array([AA3[int(a)] for a in np.clip(aa, 0, 19)], dtype=object)
    sasa, rsa = rsa_of(X, am, np.clip(aa, 0, 19), names)
    if sasa is None:
        return np.nan, np.nan, np.nan
    hyd = np.isin(names, list(HYD))
    sel = hyd & (rsa >= EXPOSED)
    idx = np.flatnonzero(sel)
    tot = float(sasa[sel].sum())
    if not len(idx):
        return tot, 0.0, 0
    cb = np.where(am[:, iCB][:, None], X[:, iCB], X[:, iCA])[idx]
    adj = np.linalg.norm(cb[:, None] - cb[None], axis=-1) <= 8.0
    seen, best, best_a = set(), 0, 0.0
    for a in range(len(idx)):
        if a in seen:
            continue
        stack, comp = [a], []
        while stack:
            k = stack.pop()
            if k in seen:
                continue
            seen.add(k)
            comp.append(k)
            stack.extend(np.flatnonzero(adj[k] & ~np.isin(np.arange(len(idx)),
                                                          list(seen))))
        area = float(sasa[idx[comp]].sum())
        if len(comp) > best or (len(comp) == best and area > best_a):
            best, best_a = len(comp), area
    return tot, best_a, best


def chem_diversity(X, am, aa, tag):
    """chi1 entropy over the three rotamer wells, and within-well sd."""
    from audit_structural import analyse
    geom = np.load(RES / "sidechain_geometry.npy", allow_pickle=True).item()
    try:
        df = analyse(X, am, np.clip(aa, 0, 19), tag, geom)
    except Exception as e:                       # geometry helper unavailable
        return dict(chi1_entropy=np.nan, chi1_well_sd=np.nan,
                    n_hbond=np.nan, n_saltbridge=np.nan,
                    n_unsat_buried=np.nan, err=str(e)[:60])
    d = df[df.aa3.isin(ROT_OK) & df.chi1.notna()]
    p = d.rot1.value_counts(normalize=True).to_numpy()
    ent = float(-(p * np.log(p)).sum()) if len(p) else np.nan
    sd = float(d.groupby("rot1").chi1.std().mean()) if len(d) else np.nan
    return dict(chi1_entropy=ent, chi1_well_sd=sd,
                n_hbond=float(df.n_hbond.sum() / len(df)),
                n_saltbridge=float(df.n_saltbridge.sum() / len(df)),
                n_unsat_buried=float(df.n_unsat_buried.sum() / len(df)),
                err="")


def boot(v, n=4000, seed=0):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if len(v) < 2:
        return np.nan, np.nan, np.nan
    r = np.random.default_rng(seed)
    d = v[r.integers(0, len(v), (n, len(v)))].mean(1)
    return float(v.mean()), *np.percentile(d, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True)
    ap.add_argument("--ref", default="hinoise",
                    help="arm every other arm is tested against")
    ap.add_argument("--chem", action="store_true",
                    help="also run the slow chi1/H-bond analysis")
    args = ap.parse_args()
    bank = dict(np.load(BANK, allow_pickle=True))
    tags = args.arms.split(",")

    rows = []
    for tag in tags:
        for seed in (0, 1, 2):
            k = f"{tag}_s{seed}"
            if f"{k}_aa" not in bank:
                continue
            X, AA = bank[f"{k}_X"], bank[f"{k}_aa"]
            wall = float(bank.get(f"{k}_wall", np.nan))
            for b in range(len(AA)):
                aa = np.clip(AA[b], 0, 19)
                am = rc.restype_atom37_mask[aa].astype(bool)
                m = measure(X[b], AA[b]) or {}
                tot, area, size = patch_areas(X[b], am, aa)
                cg = covalent_geom(torch.tensor(np.asarray(X[b]),
                                                dtype=torch.float32),
                                   torch.as_tensor(am), len(aa))
                r = dict(arm=tag, seed=seed, sample=b,
                         s_per_sample=wall / len(AA), **m,
                         exp_hyd_sasa=tot, largest_patch_area=area,
                         cn_mean=cg["cn_mean"], cn_sd=cg["cn_sd"],
                         cn_bad=cg["cn_bad"], near=cg["near"])
                if args.chem:
                    r.update(chem_diversity(X[b], am, aa, f"{k}_{b}"))
                rows.append(r)
    df = pd.DataFrame(rows)
    df.to_parquet(RES / "a4_scored.parquet", index=False)
    print(f"wrote results/a4_scored.parquet, n={len(df)}")

    from scipy.stats import fisher_exact
    ref = df[df.arm == args.ref]
    narms = max(1, len([t for t in tags if t != args.ref]))
    alpha = 0.05 / narms
    print(f"\nBonferroni-corrected alpha = 0.05/{narms} = {alpha:.4f} "
          f"(reference arm: {args.ref})")
    cols = ["surf_ratio", "largest_patch", "exp_hyd_sasa",
            "largest_patch_area", "clash", "near", "mean_rsa", "cn_sd"]
    if args.chem:
        cols += ["chi1_entropy", "n_hbond", "n_saltbridge", "n_unsat_buried"]
    for tag in tags:
        g = df[df.arm == tag]
        if not len(g):
            continue
        print(f"\n--- {tag}  (n={len(g)} proteins, "
              f"{g.s_per_sample.mean():.0f}s/sample) ---")
        v1 = (3.75 <= g.ca_mean.mean() <= 3.85) and g.ca_sd.mean() <= 0.10
        v2 = g.clash.mean() <= 0.10
        v3 = 1.95 <= g.rg.mean() <= 2.45
        v4 = 0.20 <= g.mean_rsa.mean() <= 0.45
        v5 = len(g) >= 24
        v6 = (1.30 <= g.cn_mean.mean() <= 1.36) and g.cn_bad.mean() <= 0.05
        bad = "".join(k for k, c in zip("123456",
                                        (v1, v2, v3, v4, v5, v6)) if not c)
        print(f"  gates V1-V6: {'PASS' if not bad else 'FAIL ' + bad} "
              f"(ca {g.ca_mean.mean():.3f}+-{g.ca_sd.mean():.3f}, "
              f"clash {g.clash.mean():.3f}, rg {g.rg.mean():.2f}, "
              f"rsa {g.mean_rsa.mean():.2f}, n {len(g)}, "
              f"C-N {g.cn_mean.mean():.3f}+-{g.cn_sd.mean():.3f} "
              f"bad {g.cn_bad.mean():.3f})")
        for c in cols:
            if c not in g:
                continue
            m, lo, hi = boot(g[c])
            rm, rlo, rhi = boot(ref[c]) if len(ref) else (np.nan,) * 3
            flag = ""
            if tag != args.ref and np.isfinite(lo) and np.isfinite(rm):
                flag = "  BETTER" if lo > rm else ("  WORSE" if hi < rm else "")
            print(f"  {c:>20s} {m:8.3f} [{lo:7.3f}, {hi:7.3f}]"
                  f"   ref {rm:7.3f}{flag}")
        if tag != args.ref and len(ref):
            a, b = int((g.largest_patch >= 6).sum()), len(g)
            c, d = int((ref.largest_patch >= 6).sum()), len(ref)
            orr, pv = fisher_exact([[a, b - a], [c, d - c]])
            print(f"  P(largest>=6) {a}/{b} vs ref {c}/{d}: "
                  f"Fisher p={pv:.4f} "
                  f"{'SIGNIFICANT' if pv < alpha else 'not significant'} "
                  f"at alpha={alpha:.4f}")


if __name__ == "__main__":
    main()
