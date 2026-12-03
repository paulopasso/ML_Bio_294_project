"""Agent 2 — does the high-noise patch gain survive filtering for designability?

THE QUESTION. The practical claim is that raising latent noise recovers exposed
hydrophobic patches (6/30 at k>=6 vs 0/30 for default, surf_ratio +0.326). That
is measured on UNFILTERED output. Agent 2's designability column shows only 53%
of high-noise proteins clear mean pLDDT >= 70, against 93% of default. So if the
patch-bearing proteins are concentrated among the ones that fail, the gain
evaporates for any practitioner who filters -- and practitioners do filter
(La-Proteina's own Appendix J.4 / Table 1 report co-designable samples only).

This is a join of two per-protein columns that already exist, on the canonical
bank (protocol 9a): patch statistics from the existing `measure()` in
scripts/exp_correction_noise.py (NOT reimplemented here), and scTM / pLDDT from
results/a2_designability.parquet.

PRE-REGISTERED, not searched for: the two filters are **scTM >= 0.8** and
**mean pLDDT >= 70**. The k-sweep is k = 3..10 and threshold-free statistics
(mean largest patch, surf_ratio) are primary, per amendment 9e.

Usage:  python scripts/a2_codesignable.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.exp_correction_noise import measure  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
BANK = "results/correction_samples.npz"
DESIG = REPO / "results" / "a2_designability.parquet"

SCTM_CUT = 0.8          # applied to scTM_indexed per frozen U1
PLDDT_CUT = 70.0        # frozen U2
KS = range(3, 11)

ARM_KEYS = {
    "B0_default": {0: "baseline", 1: "baseline_s1", 2: "baseline_s2"},
    "highnoise_global_1.0": {0: "noise_global_1.0", 1: "noise_global_1.0_s1",
                             2: "noise_global_1.0_s2"},
}


def boot_ci(x, n=4000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    d = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(x.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def cp_interval(k, n):
    """Clopper-Pearson exact 95% interval for k/n."""
    if n == 0:
        return (np.nan, np.nan)
    lo = 0.0 if k == 0 else stats.beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(0.975, k + 1, n - k)
    return float(lo), float(hi)


def build():
    """Join patch statistics onto the designability rows."""
    des = pd.read_parquet(DESIG)
    des = des[des.arm.isin(ARM_KEYS)].copy()
    # Idempotent: a previous run writes these back into the designability
    # table, and leaving them in would collide with the merge below.
    des = des.drop(columns=["largest_patch", "surf_ratio", "mean_rsa",
                            "n_patches_ge3", "codesignable",
                            "codesignable_rawTM", "confident", "U1", "U2",
                            "ca_sd", "ca_mean", "clash", "rg"],
                   errors="ignore")
    z = np.load(REPO / BANK)
    recs = []
    for arm, keys in ARM_KEYS.items():
        for seed, key in keys.items():
            X_all, aa_all = z[f"{key}_X"], z[f"{key}_aa"]
            for i in range(len(X_all)):
                m = measure(np.asarray(X_all[i], dtype=np.float64),
                            np.asarray(aa_all[i]))
                if m is None:
                    continue
                recs.append({"arm": arm, "seed": seed, "index": i, **m})
    pat = pd.DataFrame(recs)
    df = des.merge(pat, on=["arm", "seed", "index"], how="inner",
                   validate="one_to_one")
    idx = df.scTM_indexed.where(df.scTM_indexed.notna(), df.scTM)
    df["codesignable"] = idx >= SCTM_CUT      # frozen U1
    df["codesignable_rawTM"] = df.scTM >= SCTM_CUT
    df["confident"] = df.plddt_mean >= PLDDT_CUT
    df["bank"] = BANK
    return df


def report_subset(df, label, mask_col=None):
    print(f"\n{'=' * 72}\n{label}\n{'=' * 72}")
    for arm in ARM_KEYS:
        g = df[df.arm == arm]
        if mask_col:
            g = g[g[mask_col]]
        n = len(g)
        if n == 0:
            print(f"\n{arm}: NO PROTEINS SURVIVE THIS FILTER")
            continue
        lp_m, lp_lo, lp_hi = boot_ci(g.largest_patch)
        sr_m, sr_lo, sr_hi = boot_ci(g.surf_ratio)
        print(f"\n{arm}  n={n}")
        print(f"  mean largest patch (threshold-free, PRIMARY) "
              f"{lp_m:.2f}  95% CI [{lp_lo:.2f}, {lp_hi:.2f}]")
        print(f"  surf_ratio                                   "
              f"{sr_m:.3f}  95% CI [{sr_lo:.3f}, {sr_hi:.3f}]")
        print(f"  mean_rsa {g.mean_rsa.mean():.4f}   "
              f"n_patches>=3 {g.n_patches_ge3.mean():.2f}")
        sweep = []
        for k in KS:
            c = int((g.largest_patch >= k).sum())
            sweep.append(f"k>={k}: {c}/{n}")
        print("  P(largest>=k) sweep: " + "  ".join(sweep))
        print(f"  largest_patch values: "
              f"{sorted(g.largest_patch.tolist(), reverse=True)}")
    # arm contrast under this filter
    a = df[df.arm == "B0_default"]
    b = df[df.arm == "highnoise_global_1.0"]
    if mask_col:
        a, b = a[a[mask_col]], b[b[mask_col]]
    if len(a) >= 2 and len(b) >= 2:
        d_sr = b.surf_ratio.mean() - a.surf_ratio.mean()
        rng = np.random.default_rng(0)
        bs = (rng.choice(b.surf_ratio.dropna(), (4000, b.surf_ratio.notna().sum()), True).mean(1)
              - rng.choice(a.surf_ratio.dropna(), (4000, a.surf_ratio.notna().sum()), True).mean(1))
        d_lp = b.largest_patch.mean() - a.largest_patch.mean()
        bl = (rng.choice(b.largest_patch, (4000, len(b)), True).mean(1)
              - rng.choice(a.largest_patch, (4000, len(a)), True).mean(1))
        print(f"\n  DELTA (highnoise - B0) under this filter:")
        print(f"    surf_ratio    {d_sr:+.3f}  95% CI "
              f"[{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
        print(f"    largest patch {d_lp:+.2f}   95% CI "
              f"[{np.percentile(bl, 2.5):+.2f}, {np.percentile(bl, 97.5):+.2f}]")
        for k in (4, 5, 6, 7):
            ka, na = int((a.largest_patch >= k).sum()), len(a)
            kb, nb = int((b.largest_patch >= k).sum()), len(b)
            odds, p = stats.fisher_exact([[kb, nb - kb], [ka, na - ka]])
            print(f"    k>={k}: highnoise {kb}/{nb} vs B0 {ka}/{na}  "
                  f"Fisher p={p:.4f}")


def main():
    df = build()
    df.to_parquet(REPO / "results" / "a2_codesignable.parquet")
    # also write the join keys back into the designability table for Agent 5
    des = pd.read_parquet(DESIG)
    for col in ("codesignable", "codesignable_rawTM", "confident", "U1", "U2",
                "largest_patch", "surf_ratio", "mean_rsa", "n_patches_ge3"):
        des = des.drop(columns=[col], errors="ignore")
    # codesignable/confident are pure threshold flags on columns every arm has,
    # so annotate ALL arms (B4 included). Patch statistics are merged only for
    # the arms where they can be computed validly from this bank: they need
    # side-chain atoms consistent with residue identity, and an MPNN-redesigned
    # sequence on LD1's own side-chain coordinates does not satisfy that (see
    # the protocol's note that the decoder atom mask is indexed by predicted
    # identity). Agent 5 owns the repacked/identity-free version for B4.
    # FROZEN U1 (overnight protocol section 1) is scTM_indexed >= 0.8, NOT raw
    # TM-align: TM-align can realign repeats and return a high but
    # residue-wrong score. `codesignable` therefore follows U1. The previous
    # raw-TM definition is preserved as `codesignable_rawTM` so nothing silently
    # changes meaning for anyone who already joined on it.
    idx = des.scTM_indexed.where(des.scTM_indexed.notna(), des.scTM)
    des["codesignable"] = idx >= SCTM_CUT
    des["codesignable_rawTM"] = des.scTM >= SCTM_CUT
    des["confident"] = des.plddt_mean >= PLDDT_CUT
    des["U1"] = des["codesignable"]
    des["U2"] = des["confident"]
    des = des.merge(
        df[["arm", "seed", "index", "largest_patch", "surf_ratio",
            "mean_rsa", "n_patches_ge3"]],
        on=["arm", "seed", "index"], how="left")
    des.to_parquet(DESIG)
    print(f"[a2] wrote codesignable/confident into {DESIG.name} for all "
          f"{len(des)} rows; patch cols for "
          f"{int(des.largest_patch.notna().sum())} rows "
          f"(B0/high-noise only -- see note in source)")
    print(f"[a2] filters are PRE-REGISTERED: scTM >= {SCTM_CUT}, "
          f"mean pLDDT >= {PLDDT_CUT}. Bank: {BANK}")

    report_subset(df, "(1) UNFILTERED -- the basis of the current claim")
    report_subset(df, f"(2) FILTERED: scTM >= {SCTM_CUT} (co-designable)",
                  "codesignable")
    report_subset(df, f"(3) FILTERED: mean pLDDT >= {PLDDT_CUT} (confident)",
                  "confident")

    # ---- the contingency the coordinator asked for, explicitly ----
    hn = df[df.arm == "highnoise_global_1.0"]
    print(f"\n{'=' * 72}\n(4) CONTINGENCY: are patch-bearing high-noise proteins "
          f"the ones that fail?\n{'=' * 72}")
    for k in (5, 6, 7):
        bear = hn[hn.largest_patch >= k]
        nb = len(bear)
        print(f"\n  high-noise with largest patch >= {k}: n = {nb}")
        if nb == 0:
            continue
        for col, cut in (("codesignable", f"scTM>={SCTM_CUT}"),
                         ("confident", f"pLDDT>={PLDDT_CUT}")):
            kk = int(bear[col].sum())
            lo, hi = cp_interval(kk, nb)
            base_k = int(hn[col].sum())
            blo, bhi = cp_interval(base_k, len(hn))
            print(f"    pass {cut}: {kk}/{nb} = {kk / nb:.3f} "
                  f"[{lo:.3f}, {hi:.3f}]   vs all high-noise "
                  f"{base_k}/{len(hn)} = {base_k / len(hn):.3f} [{blo:.3f}, {bhi:.3f}]")
            tbl = [[kk, nb - kk],
                   [base_k - kk, (len(hn) - nb) - (base_k - kk)]]
            try:
                odds, p = stats.fisher_exact(tbl)
                print(f"      Fisher vs non-patch-bearing: odds={odds:.3f} p={p:.4f}  "
                      f"table={tbl}")
            except Exception as e:
                print(f"      Fisher failed: {e}")

    print(f"\n{'=' * 72}\n(5) MECHANISM: is patch size correlated with quality?"
          f"\n{'=' * 72}")
    for arm in ARM_KEYS:
        g = df[df.arm == arm]
        print(f"\n  {arm} (n={len(g)})")
        for xcol in ("scTM", "plddt_mean"):
            for name, fn in (("pearson", stats.pearsonr), ("spearman", stats.spearmanr)):
                r, p = fn(g.largest_patch, g[xcol])
                print(f"    largest_patch vs {xcol:11s} {name:8s} "
                      f"r={r:+.3f} p={p:.4f}")
        for name, fn in (("pearson", stats.pearsonr), ("spearman", stats.spearmanr)):
            sub = g.dropna(subset=["surf_ratio"])
            r, p = fn(sub.surf_ratio, sub.scTM)
            print(f"    surf_ratio    vs scTM        {name:8s} r={r:+.3f} p={p:.4f}")

    print(f"\n{'=' * 72}\n(6) POWER\n{'=' * 72}")
    for arm in ARM_KEYS:
        g = df[df.arm == arm]
        print(f"  {arm}: n={len(g)}, codesignable {int(g.codesignable.sum())}, "
              f"confident {int(g.confident.sum())}, "
              f"patch>=6 {int((g.largest_patch >= 6).sum())}, "
              f"patch>=6 AND codesignable {int(((g.largest_patch >= 6) & g.codesignable).sum())}, "
              f"patch>=6 AND confident {int(((g.largest_patch >= 6) & g.confident).sum())}")
    print("\n  Cells in single digits are underpowered: a null here is NOT "
          "evidence of absence. Exact counts and Clopper-Pearson intervals are "
          "given above so this can be judged rather than assumed.")


if __name__ == "__main__":
    main()
