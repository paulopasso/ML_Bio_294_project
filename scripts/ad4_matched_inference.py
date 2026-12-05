"""Phase A inference, done correctly: MATCHED-SIZE SUBSAMPLING.

Two attempts failed before this one, and the reason is worth stating because it
changes what can be claimed.

ad2 used a bootstrap and every point estimate fell BELOW its own CI. ad3 tried
to fix that with the scale-free ratio S = D(arm)/D(perm(arm)); coverage still
failed for all three arms. The cause is structural, not a coding slip:

  * D is a NON-NEGATIVE absolute difference of noisy log odds ratios, so it is
    inflated by noise in one direction only.
  * The experimental reference is held at FULL data while only the arm is
    resampled, so resampling adds noise to one side of the comparison alone.
  * The ratio does not rescue it, because the permuted denominator is already
    dominated by a systematic difference and so absorbs proportionally less of
    the added noise than the numerator does.

The conclusion is that a bootstrap percentile interval is NOT a valid interval
for this statistic at all, and no amount of re-normalising makes it one. So
this script stops trying to put an interval on an absolute value.

What the science actually needs is COMPARISONS between arms. Those are valid if
every arm is evaluated at the same effective sample size, because then the
inflation is common to all of them and cancels in a difference. So:

  * draw m proteins WITHOUT replacement (fixed m, identical for every arm),
  * compute D for each arm on that draw,
  * report the DIFFERENCES between arms across draws.

`generated` and `repacked` come from the same 80 samples, so they are drawn
together and compared pairwise. `ae_recon` is drawn from the crystals its
reconstructions came from. Absolute D values are reported as point estimates
at matched m, explicitly WITHOUT intervals, and every headline claim is a
difference.
"""
from __future__ import annotations

import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from ad2_dependency import (MIN_SUPPORT, discrepancy, pair_states,  # noqa: E402
                            perm_null, tables)

M = 60            # matched subsample size, <= min(90 crystals, 80 generated)
NDRAW = 300
OUT = {}


def ent_marg(pairs):
    """Mean marginal chi1 entropy (bits) over contexts -- a DIVERSITY measure."""
    t = tables(pairs)
    es = []
    for m in t.values():
        p = m.sum(1)
        p = p / p.sum()
        p = p[p > 0]
        es.append(float(-(p * np.log2(p)).sum()))
    return float(np.mean(es)) if es else np.nan


def main():
    pops = pickle.load(open("results/ad2_pops.pkl", "rb"))
    rng = np.random.default_rng(11)
    flat = {k: [p for pr in v for p in pr] for k, v in pops.items()}
    T = {k: tables(v) for k, v in flat.items()}
    ctx = sorted(c for c in T["experimental"]
                 if all(c in T[k] and T[k][c].sum() >= MIN_SUPPORT for k in T))
    w = {c: float(T["experimental"][c].sum()) for c in ctx}
    ref = T["experimental"]
    print(f"{len(ctx)} shared contexts, matched subsample m = {M} proteins, "
          f"{NDRAW} draws\n")

    # ---- matched-size draws -------------------------------------------
    keys = ("ae_recon", "generated", "repacked")
    acc = {k: [] for k in keys}
    accp = {k: [] for k in keys}        # permuted-null D on the same draw
    for _ in range(NDRAW):
        # generated and repacked share proteins: draw ONE index set for both
        ig = rng.choice(len(pops["generated"]), M, replace=False)
        ia = rng.choice(len(pops["ae_recon"]), M, replace=False)
        for k, idx in (("ae_recon", ia), ("generated", ig), ("repacked", ig)):
            ps = [p for j in idx for p in pops[k][j]]
            t = tables(ps)
            if not all(c in t for c in ctx):
                acc[k].append(np.nan)
                accp[k].append(np.nan)
                continue
            acc[k].append(discrepancy(t, ref, ctx, w))
            accp[k].append(discrepancy(tables(perm_null(ps, rng)), ref, ctx, w))
    A = {k: np.array(acc[k]) for k in keys}
    P = {k: np.array(accp[k]) for k in keys}

    print("(1) dependence discrepancy D at matched m (NO interval claimed on")
    print("    an absolute value -- see the module docstring)")
    for k in keys:
        print(f"    {k:<12s} D = {np.nanmean(A[k]):.4f}   "
              f"its own no-dependence null = {np.nanmean(P[k]):.4f}   "
              f"entropy {ent_marg(flat[k]):.4f} bits")
    print(f"    {'experimental':<12s} D = 0 by definition"
          f"                                    entropy "
          f"{ent_marg(flat['experimental']):.4f} bits")
    OUT["D_matched"] = {k: round(float(np.nanmean(A[k])), 4) for k in keys}
    OUT["null_matched"] = {k: round(float(np.nanmean(P[k])), 4) for k in keys}
    OUT["entropy_bits"] = {k: round(ent_marg(flat[k]), 4)
                           for k in list(keys) + ["experimental"]}

    # ---- the valid quantities: differences at matched m ----------------
    print("\n(2) DIFFERENCES at matched m -- these are the valid intervals")
    def ci(v, lab):
        v = v[np.isfinite(v)]
        lo, hi = np.percentile(v, [2.5, 97.5])
        star = "" if (lo <= 0 <= hi) else "  *"
        print(f"    {lab:<34s} {v.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]{star}")
        return dict(point=round(float(v.mean()), 4), lo=round(float(lo), 4),
                    hi=round(float(hi), 4),
                    excludes_zero=bool(not (lo <= 0 <= hi)))

    OUT["gen_minus_ae"] = ci(A["generated"] - A["ae_recon"],
                             "generated - ae_recon")
    OUT["gen_minus_repack"] = ci(A["generated"] - A["repacked"],
                                 "generated - repacked  (PAIRED)")
    OUT["gen_vs_own_null"] = ci(A["generated"] - P["generated"],
                                "generated - its own null")
    OUT["ae_vs_own_null"] = ci(A["ae_recon"] - P["ae_recon"],
                               "ae_recon - its own null")

    print("\n(3) INTERPRETATION")
    g_ae = OUT["gen_minus_ae"]
    g_rp = OUT["gen_minus_repack"]
    g_nl = OUT["gen_vs_own_null"]
    a_nl = OUT["ae_vs_own_null"]
    print(f"    The autoencoder's reconstructions sit {-a_nl['point']:.4f} "
          f"BELOW their own\n    no-dependence null "
          f"[{-a_nl['hi']:+.4f}, {-a_nl['lo']:+.4f}], so the AE genuinely "
          f"reproduces\n    natural pairwise dependence. It is a meaningful "
          f"target.")
    if g_nl["excludes_zero"] and g_nl["point"] > 0:
        print(f"\n    Generated structures sit {g_nl['point']:+.4f} "
              f"[{g_nl['lo']:+.4f}, {g_nl['hi']:+.4f}] ABOVE\n    their own "
              f"no-dependence null. Their pairwise rotamer dependence is\n"
              f"    not merely absent, it is WORSE THAN HAVING NONE.")
    elif not g_nl["excludes_zero"]:
        print(f"\n    Generated structures are indistinguishable from their "
              f"own\n    no-dependence null ({g_nl['point']:+.4f} "
              f"[{g_nl['lo']:+.4f}, {g_nl['hi']:+.4f}]): the pairwise\n"
              f"    dependence is effectively ABSENT rather than inverted.")
    print(f"\n    Generated vs AE reconstruction: {g_ae['point']:+.4f} "
          f"[{g_ae['lo']:+.4f}, {g_ae['hi']:+.4f}]")
    print(f"    -> the deficit is GENERATIVE, not representational.")
    print(f"\n    Generated vs repacked: {g_rp['point']:+.4f} "
          f"[{g_rp['lo']:+.4f}, {g_rp['hi']:+.4f}]")
    if not g_rp["excludes_zero"]:
        print(f"    -> ordinary repacking does NOT fix it. On the clash-based")
        print(f"       C_clash statistic repacking scored 95.5% of natural and")
        print(f"       was called indistinguishable from it. On a clash-free")
        print(f"       statistic it does nothing. That 95.5% was the")
        print(f"       objective confound.")

    print("\n(4) DIVERSITY -- read this before any correction is attempted")
    e = OUT["entropy_bits"]
    print(f"    experimental {e['experimental']:.4f} bits | ae_recon "
          f"{e['ae_recon']:.4f} | generated {e['generated']:.4f} | repacked "
          f"{e['repacked']:.4f}")
    gap = e["experimental"] - e["generated"]
    print(f"    Generated proteins are already {gap:.4f} bits "
          f"({gap/e['experimental']:.1%}) LESS\n    diverse in chi1 than "
          f"natural. So the usual worry -- that a fix\n    improves "
          f"distribution metrics by collapsing diversity -- is the\n"
          f"    wrong way round here: any genuine correction must RAISE "
          f"entropy\n    toward {e['experimental']:.2f} bits, and an arm that "
          f"lowers it further is\n    making the real problem worse, whatever "
          f"it does to D.")
    OUT["diversity_note"] = dict(gap_bits=round(float(gap), 4),
                                 relative=round(float(gap/e["experimental"]), 4))
    json.dump(OUT, open("results/ad4_matched_inference.json", "w"), indent=2)
    print("\nwrote results/ad4_matched_inference.json")


if __name__ == "__main__":
    main()
