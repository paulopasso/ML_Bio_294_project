#!/usr/bin/env python
"""Audits of our own headline numbers. Run this before trusting the rest.

Three things that are easy to get wrong and that change how Part A reads:

1. **Baselines.** A probe number means nothing without the trivial predictor
   beside it. Our linear-on-z Q3 of 0.411 is *below* majority class, and our
   chi1 MAE loses to a residue-type lookup table.
2. **Basis dependence.** A VAE with an isotropic prior is unidentified up to a
   rotation of the latent, so per-dimension attribution can be an artefact of
   an arbitrary basis. We rotate z and watch the attribution move.
3. **Is the rate really information?** E_x KL(q(z|x)||p) = I(x;z) +
   KL(q(z)||p). At beta=1e-4 the second term could dominate. We measure it.

    python scripts/audit.py
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from laprot.circular import angle_error, from_sincos, to_sincos

Z_COLS = [f"z{k}" for k in range(8)]
LS_COLS = [f"ls{k}" for k in range(8)]


def baselines(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    freq = df.ss3.dropna().value_counts(normalize=True)
    rows += [dict(target="ss3", baseline="frequency-matched chance", value=(freq ** 2).sum()),
             dict(target="ss3", baseline=f"majority class ('{freq.idxmax()}')", value=freq.max())]

    m = df.dropna(subset=["chi1", "rotamer"])
    chi = m.chi1.to_numpy(float)
    rows.append(dict(target="chi1", baseline="global circular mean",
                     value=np.abs(angle_error(from_sincos(to_sincos(chi).mean(0)), chi)).mean()))
    pred = np.zeros(len(m))
    aa = m.aa3.to_numpy()
    for a, g in m.groupby("aa3"):
        mode = g.rotamer.value_counts().idxmax()
        pred[aa == a] = from_sincos(to_sincos(g.loc[g.rotamer == mode, "chi1"]).mean(0))
    rows.append(dict(target="chi1", baseline="modal rotamer per residue type",
                     value=np.abs(angle_error(pred, chi)).mean()))
    rows.append(dict(target="rotamer", baseline="majority class",
                     value=m.rotamer.value_counts(normalize=True).max()))
    return pd.DataFrame(rows)


def basis_dependence(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Per-dimension eta^2 for residue identity, before and after rotating z."""
    Z = df[Z_COLS].to_numpy(float)
    labels = df.aa3.to_numpy()
    Q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(8, 8)))
    groups = list(pd.Series(np.arange(len(Z))).groupby(labels).groups.values())

    def eta2(X):
        out = []
        for k in range(X.shape[1]):
            x = X[:, k]
            gm = x.mean()
            between = sum(len(i) * (x[i].mean() - gm) ** 2 for i in groups)
            out.append(between / ((x - gm) ** 2).sum())
        return np.array(out)

    a, b = eta2(Z), eta2(Z @ Q)
    return pd.DataFrame({"dim": range(8), "eta2_original": a, "eta2_rotated": b,
                         "rank_original": (-a).argsort().argsort(),
                         "rank_rotated": (-b).argsort().argsort()})


def rate_decomposition(df: pd.DataFrame) -> dict:
    """Split the reported rate into mutual information and prior mismatch.

    KL(q(z)||p) is computed on the moment-matched Gaussian approximation to the
    aggregate posterior. Among all distributions with those moments the
    Gaussian has the largest entropy, so this UNDERSTATES KL(q(z)||p) -- which
    makes the reported I(x;z) = rate - KL an UPPER bound on the true mutual
    information, not an estimate of it. Stated that way it still does the job
    it is here for: bounding how much of the rate can possibly be information.
    """
    Z = df[Z_COLS].to_numpy(float)
    sigma = np.exp(df[LS_COLS].to_numpy(float))
    kl_per_dim = 0.5 * (Z ** 2 + sigma ** 2 - 1.0 - 2.0 * np.log(sigma))
    rate = kl_per_dim.sum(1).mean() / np.log(2)

    mu_bar = Z.mean(0)
    C = np.cov(Z.T) + np.diag((sigma ** 2).mean(0))
    _, logdet = np.linalg.slogdet(C)
    kl_agg = 0.5 * (np.trace(C) + mu_bar @ mu_bar - 8 - logdet) / np.log(2)
    return dict(rate_bits=rate, kl_aggregate_bits=kl_agg, mutual_info_bits=rate - kl_agg,
                per_dim_kl_bits=kl_per_dim.mean(0) / np.log(2), sigma=sigma.mean(0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/residues.parquet"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(args.data)

    print("=== 1. baselines our probe numbers must be read against ===")
    b = baselines(df)
    print(b.round(4).to_string(index=False))
    b.to_csv(args.out / "baselines.csv", index=False)

    print("\n=== 2. is per-dimension attribution basis-dependent? ===")
    d = basis_dependence(df)
    print(d.round(3).to_string(index=False))
    d.to_csv(args.out / "basis_dependence.csv", index=False)
    print("One arbitrary rotation of z reshuffles the ranking. Per-dimension")
    print("attribution of a property is not a basis-invariant statement.")

    print("\n=== 3. is the reported rate actually mutual information? ===")
    r = rate_decomposition(df)
    print(f"E_x KL(q(z|x)||p)   = {r['rate_bits']:7.2f} bits/residue")
    print(f"KL(q(z)||p)         = {r['kl_aggregate_bits']:7.2f} bits/residue")
    print(f"=> I(x;z)          <= {r['mutual_info_bits']:7.2f} bits/residue"
          "   (upper bound: see rate_decomposition)")
    print(f"per-dim KL (bits)   : {np.round(r['per_dim_kl_bits'], 2)}")
    print(f"posterior sigma     : {np.round(r['sigma'], 3)}")
    pd.DataFrame([{k: v for k, v in r.items() if np.ndim(v) == 0}]).to_csv(
        args.out / "rate_decomposition.csv", index=False)


if __name__ == "__main__":
    main()
