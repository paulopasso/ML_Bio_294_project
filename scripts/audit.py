#!/usr/bin/env python
"""Audits of our own headline numbers. Run this before trusting the rest.

Three things that are easy to get wrong and that change how Part A reads:

1. **Baselines.** A probe number means nothing without the trivial predictor
   beside it. Our linear-on-z Q3 of 0.411 is *below* majority class, and our
   chi1 MAE loses to a residue-type lookup table. Two traps here, both of
   which this report fell into and both of which inflate how good a probe
   looks:
     - THE WRONG ESTIMATOR. The circular mean minimises squared chordal error,
       not MAE, so quoting it as "the trivial MAE baseline" sets the bar
       several degrees too low. The MAE-optimal constant is found by grid
       search and reported beside it (`laprot.circular.best_constant_mae`).
     - THE WRONG POPULATION. A baseline has to be computed on the rows the
       probe was scored on. Every chi1/rotamer probe in this report runs on
       the 17 free-chi1 types; the all-labelled figure includes PRO, whose
       chi1 the ring locks. Both populations are reported, labelled.
2. **Basis dependence.** A VAE with an isotropic prior is unidentified up to a
   rotation of the latent, so per-dimension attribution can be an artefact of
   an arbitrary basis. We rotate z and watch the attribution move.
3. **Is the rate really information?** E_x KL(q(z|x)||p) = I(x;z) +
   KL(q(z)||p). At beta=1e-4 the second term could dominate. We measure it.
   And a rate is NOT a capacity: the matched Gaussian channel capacity under
   the posterior noise is computed here too, because "20.8 bits, near
   capacity" was asserted in the report with no capacity ever measured.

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

from laprot.circular import (angle_error, best_constant_mae, from_sincos,
                             to_sincos)
from laprot.constants import ROTAMER_RESIDUES

Z_COLS = [f"z{k}" for k in range(8)]
LS_COLS = [f"ls{k}" for k in range(8)]


def baselines(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    freq = df.ss3.dropna().value_counts(normalize=True)
    rows += [dict(target="ss3", population="all labelled",
                  baseline="frequency-matched chance", value=(freq ** 2).sum()),
             dict(target="ss3", population="all labelled",
                  baseline=f"majority class ('{freq.idxmax()}')", value=freq.max())]

    m_all = df.dropna(subset=["chi1", "rotamer"])
    # "free-chi1 types" is the population EVERY chi1 and rotamer probe in this
    # report is scored on, so it is the one its baselines have to come from.
    for pop, m in (("all labelled", m_all),
                   ("free-chi1 types", m_all[m_all.aa3.isin(ROTAMER_RESIDUES)])):
        chi = m.chi1.to_numpy(float)
        cm = float(from_sincos(to_sincos(chi).mean(0)))
        best, best_mae = best_constant_mae(chi)
        rows.append(dict(target="chi1", population=pop, n_rows=len(m),
                         baseline="global circular mean", constant_deg=cm,
                         value=float(np.abs(angle_error(cm, chi)).mean())))
        rows.append(dict(target="chi1", population=pop, n_rows=len(m),
                         baseline="BEST constant (MAE-optimal)",
                         constant_deg=best, value=best_mae))
        pred = np.zeros(len(m))
        aa = m.aa3.to_numpy()
        for a, g in m.groupby("aa3"):
            mode = g.rotamer.value_counts().idxmax()
            pred[aa == a] = from_sincos(to_sincos(g.loc[g.rotamer == mode, "chi1"]).mean(0))
        rows.append(dict(target="chi1", population=pop, n_rows=len(m),
                         baseline="modal rotamer per residue type",
                         value=float(np.abs(angle_error(pred, chi)).mean())))
        rows.append(dict(target="rotamer", population=pop, n_rows=len(m),
                         baseline="majority class",
                         value=float(m.rotamer.value_counts(normalize=True).max())))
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


def sparsity(df: pd.DataFrame) -> pd.DataFrame:
    """The SAE comparison in section 3d rested on an undisclosed threshold.

    "43-67% of residues activate each dimension" is reproducible only at
    |z_k| > 0.5 * sd_k -- a cut nothing in this repo computed and nobody chose
    in advance. At 1 sd the same statistic reads 21-36%, which sounds MORE
    SAE-like, not less; at 2 sd it reads a few percent. The row's force moves
    with a free parameter, so all three thresholds are reported and the
    argument is left to rest on the ones that do not have a knob in them
    (participation ratio, and the frame-dependence of every direction).

    Excess kurtosis is reported per dimension as well. The pooled 0.60 that
    section 3d quotes averages over a range from -0.67 (platykurtic, the
    opposite of heavy-tailed) to +2.25, so three of the eight dimensions ARE
    somewhat heavy-tailed and the single pooled figure hides that.
    """
    Z = df[Z_COLS].to_numpy(float)
    sd = Z.std(0)
    Zc = (Z - Z.mean(0)) / sd
    kurt = (Zc ** 4).mean(0) - 3.0
    pooled = float((Zc.ravel() ** 4).mean() - 3.0)
    return pd.DataFrame(dict(
        dim=range(8), sd=sd,
        frac_above_0p5sd=(np.abs(Zc) > 0.5).mean(0),
        frac_above_1sd=(np.abs(Zc) > 1.0).mean(0),
        frac_above_2sd=(np.abs(Zc) > 2.0).mean(0),
        excess_kurtosis=kurt, pooled_excess_kurtosis=pooled))


def alignment_null(path: Path, n_draws: int = 20000, seed: int = 0) -> pd.DataFrame:
    """Are the per-type rotamer directions "near-orthogonal"? No -- the opposite.

    Section 5 reported mean |cos| = 0.363 across 17 per-type chi1 directions
    and called them near-orthogonal. In 8 dimensions that reasoning has no
    null behind it: unit vectors in R^8 are nearly orthogonal BY DEFAULT, and
    for two random directions E|cos| is about 0.29. So 0.363 is ABOVE what
    chance produces, not below it, and the directions are slightly LESS
    orthogonal than random -- which is the opposite of the claim, and the
    friendlier reading for section 5's transfer result.

    The null is drawn rather than taken from the closed form for E|cos| so that
    the sample size (the same number of directions) and the spread are matched,
    and so the maximum |cos| gets a reference too.
    """
    A = pd.read_csv(path, index_col=0).to_numpy(float)
    n = len(A)
    offdiag = ~np.eye(n, dtype=bool)
    off = A[offdiag]
    rng = np.random.default_rng(seed)
    mean_abs, maxes, means = np.empty(n_draws), np.empty(n_draws), np.empty(n_draws)
    for i in range(n_draws):
        V = rng.normal(size=(n, 8))
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        C = (V @ V.T)[offdiag]
        mean_abs[i], maxes[i], means[i] = np.abs(C).mean(), np.abs(C).max(), C.mean()
    return pd.DataFrame([
        dict(statistic="mean |cos|", n_directions=n, observed=float(np.abs(off).mean()),
             null_mean=float(mean_abs.mean()), null_sd=float(mean_abs.std()),
             z=float((np.abs(off).mean() - mean_abs.mean()) / mean_abs.std()),
             p_more_orthogonal=float((mean_abs <= np.abs(off).mean()).mean()),
             n_draws=n_draws),
        dict(statistic="mean cos", n_directions=n, observed=float(off.mean()),
             null_mean=float(means.mean()), null_sd=float(means.std()),
             z=float((off.mean() - means.mean()) / means.std()),
             p_more_orthogonal=float((np.abs(means) <= abs(off.mean())).mean()),
             n_draws=n_draws),
        dict(statistic="max |cos|", n_directions=n, observed=float(np.abs(off).max()),
             null_mean=float(maxes.mean()), null_sd=float(maxes.std()),
             z=float((np.abs(off).max() - maxes.mean()) / maxes.std()),
             p_more_orthogonal=float((maxes >= np.abs(off).max()).mean()),
             n_draws=n_draws),
    ])


def channel_capacity(df: pd.DataFrame) -> pd.DataFrame:
    """A rate is not a capacity, and the report conflated them.

    `rate_decomposition` measures E_x KL(q(z|x)||p) = 20.8 bits/residue. That
    is the RATE: what it costs to code the posterior against the prior. It is
    not the number of distinguishable messages the channel admits, and "near
    capacity, nothing spare" needs the latter.

    The matched quantity is the per-dimension Gaussian channel capacity with
    signal power Var(mu_k) and noise power E[sigma_k^2]:

        C_k = 0.5 log2(1 + Var(mu_k) / E[sigma_k^2])

    Two things to keep straight when reading it:
      - E[sigma^2], not (E sigma)^2. Jensen makes the latter strictly smaller,
        so using the mean of sigma (as this project did in pose_cost.py)
        understates the noise and overstates every bit figure. The ratio is up
        to 3.3x per dimension here, which is not a rounding error.
      - the deterministic path does not pay this. Section 2 decodes the
        posterior MEAN, which carries no channel noise at all, so C is the
        bound on what a SAMPLED latent (what the flow model generates) can
        resolve -- not a bound on reconstruction.
    """
    mu = df[Z_COLS].to_numpy(float)
    sigma = np.exp(df[LS_COLS].to_numpy(float))
    var_mu, msq = mu.var(0), (sigma ** 2).mean(0)
    kl = 0.5 * (mu ** 2 + sigma ** 2 - 1.0 - 2.0 * np.log(sigma)).mean(0) / np.log(2)
    return pd.DataFrame(dict(
        dim=range(8), var_mu=var_mu,
        mean_sigma=sigma.mean(0), rms_sigma=np.sqrt(msq),
        jensen_ratio=msq / sigma.mean(0) ** 2,
        capacity_bits=0.5 * np.log2(1.0 + var_mu / msq),
        capacity_bits_meansigma=0.5 * np.log2(1.0 + var_mu / sigma.mean(0) ** 2),
        rate_bits=kl, mu_term_bits=0.5 * (mu ** 2).mean(0) / np.log(2)))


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

    print("\n=== 4. is that rate anywhere near a capacity? ===")
    c = channel_capacity(df)
    c.to_csv(args.out / "channel_capacity.csv", index=False)
    print(c.round(4).to_string(index=False))
    print(f"\nrate              = {c.rate_bits.sum():6.2f} bits/residue"
          f"   (of which {c.mu_term_bits.sum():.2f} is the mu^2 coding term)")
    print(f"channel capacity  = {c.capacity_bits.sum():6.2f} bits/residue"
          f"   (E[sigma^2]; {c.capacity_bits_meansigma.sum():.2f} if you"
          " wrongly use (E sigma)^2)")
    print("The rate EXCEEDS the capacity, so it was never evidence that the")
    print("code is full. Nothing here measures spare capacity either way.")

    print("\n=== 5. the SAE sparsity row, with its threshold made explicit ===")
    sp = sparsity(df)
    sp.to_csv(args.out / "sparsity.csv", index=False)
    print(sp.round(4).to_string(index=False))
    for c, lab in (("frac_above_0p5sd", "0.5 sd"), ("frac_above_1sd", "1 sd"),
                   ("frac_above_2sd", "2 sd")):
        print(f"  'activates' at |z| > {lab:6s}: "
              f"{sp[c].min():.1%} - {sp[c].max():.1%} of residues per dimension")
    print(f"  excess kurtosis: pooled {sp.pooled_excess_kurtosis.iloc[0]:+.2f}, "
          f"per dimension {sp.excess_kurtosis.min():+.2f} to "
          f"{sp.excess_kurtosis.max():+.2f}")

    cos = args.out / "rotamer_direction_cosine.csv"
    if cos.exists():
        print("\n=== 6. are the per-type rotamer directions near-orthogonal? ===")
        a = alignment_null(cos)
        a.to_csv(args.out / "direction_alignment_null.csv", index=False)
        print(a.round(4).to_string(index=False))
        print("In 8 dimensions random directions are already nearly orthogonal,")
        print("so mean |cos| ABOVE the null means LESS orthogonal than chance.")


if __name__ == "__main__":
    main()
