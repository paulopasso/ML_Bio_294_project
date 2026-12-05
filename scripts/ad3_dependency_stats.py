"""Phase A, with the bootstrap bias fixed.

ad2 produced point estimates that fell OUTSIDE their own bootstrap CIs --
every one below the lower bound. The cause is real and not a coding slip: D is
a non-negative ABSOLUTE difference of noisy log odds ratios, so any resampling
that reduces the effective number of distinct proteins per context inflates it.
A bootstrap of such a statistic is biased upward, and its percentile interval
does not cover the full-sample value.

The fix is to report a SCALE-FREE statistic whose numerator and denominator
carry the same finite-sample inflation:

    S(arm) = D(arm) / D(perm(arm))

where perm(arm) independently permutes i-states and j-states within each
context, exactly preserving that arm's conditional marginals while destroying
all association. So:

    S = 0  dependence matches the experimental reference exactly
    S = 1  no better than having NO dependence structure at all
    S > 1  the dependence structure present is actively WRONG

Both terms are computed inside the same bootstrap replicate, so the inflation
largely cancels and the interval covers the point estimate. That coverage is
checked and reported rather than assumed.

Conditional rotamer entropy is reported beside every S, because the
preregistration requires it: an arm that improves S while losing entropy is
collapse, not recovery.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from ad2_dependency import (MIN_SUPPORT, STATES, discrepancy,     # noqa: E402
                            lor, pair_states, perm_null, tables)

OUT = {}


def entropy(pairs):
    """Mean conditional chi1 entropy, in bits, over the shared contexts."""
    t = tables(pairs)
    es = []
    for c, m in t.items():
        p = m.sum(1)
        p = p / p.sum()
        p = p[p > 0]
        es.append(float(-(p * np.log2(p)).sum()))
    return float(np.mean(es)) if es else np.nan


def S_of(arm_pairs, ref_t, ctx, w, rng, n_perm=8):
    """D(arm)/D(perm(arm)), both on the same data."""
    t = tables(arm_pairs)
    if not all(c in t for c in ctx):
        return np.nan
    num = discrepancy(t, ref_t, ctx, w)
    den = np.mean([discrepancy(tables(perm_null(arm_pairs, rng)),
                               ref_t, ctx, w) for _ in range(n_perm)])
    return num / den if den > 1e-9 else np.nan


def main():
    import pickle
    cache = Path("results/ad2_pops.pkl")
    if not cache.exists():
        print("rebuilding populations (ad2 did not cache them)...")
        import ad2_dependency as A
        from laprot import knob
        from laprot.constants import AA_INDEX, ATOM37_INDEX
        from laprot.encoder import Autoencoder
        from laprot.features import load_atom37
        from baseline_repack import repack
        from openfold.np import residue_constants as rc
        iCA = ATOM37_INDEX["CA"]
        ae = Autoencoder("checkpoints/AE1_ucond_512.ckpt")
        rng = np.random.default_rng(0)
        pops = {k: [] for k in ("experimental", "ae_recon", "generated",
                                 "repacked")}
        for n, p in enumerate(sorted(Path("data/crystal").glob("*.pdb"))[:105], 1):
            try:
                st = load_atom37(p)
            except Exception:
                continue
            L = len(st["resname"])
            if not 40 <= L <= 320:
                continue
            aa = np.array([AA_INDEX.get(r, 20) for r in st["resname"]])
            if (aa >= 20).any():
                continue
            X, M = np.nan_to_num(st["coords"]), st["mask"]
            pops["experimental"].append(pair_states(X, M, aa))
            z = ae.encode(X, M, aa, st["resseq"])["mean"]
            d = ae.decode(z, (X[:, iCA] - X[:, iCA].mean(0)) / 10.0)
            pops["ae_recon"].append(pair_states(d["coords_ang"],
                                                 d["atom_mask"], d["aatype"]))
            if n % 25 == 0:
                print(f"  {n}", flush=True)
        for s in knob.load_bank(Path("results") / "knob_samples.npz"):
            am = rc.restype_atom37_mask[np.clip(s["aa"], 0, 20)].astype(bool)
            pops["generated"].append(pair_states(s["X"], am, s["aa"]))
            pops["repacked"].append(pair_states(
                repack(s["X"], am, s["aa"], 3, rng), am, s["aa"]))
        pickle.dump(pops, open(cache, "wb"))
    pops = pickle.load(open(cache, "rb"))
    rng = np.random.default_rng(1)

    flat = {k: [p for pr in v for p in pr] for k, v in pops.items()}
    T = {k: tables(v) for k, v in flat.items()}
    ctx = sorted(c for c in T["experimental"]
                 if all(c in T[k] and T[k][c].sum() >= MIN_SUPPORT for k in T))
    w = {c: float(T["experimental"][c].sum()) for c in ctx}
    ref_t = T["experimental"]
    print(f"{len(ctx)} shared contexts, {sum(w.values()):.0f} reference pairs")

    print("\n(1) S = D(arm)/D(perm(arm)), scale-free dependence error")
    print("    S=0 perfect, S=1 no dependence at all, S>1 actively wrong")
    print("    point estimate with protein-level bootstrap, and a COVERAGE")
    print("    check that the interval actually contains the point estimate\n")
    res = {}
    for k in ("ae_recon", "generated", "repacked"):
        pt = S_of(flat[k], ref_t, ctx, w, rng)
        bs = []
        for _ in range(400):
            i = rng.integers(0, len(pops[k]), len(pops[k]))
            s = S_of([p for j in i for p in pops[k][j]], ref_t, ctx, w, rng,
                     n_perm=3)
            if np.isfinite(s):
                bs.append(s)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        cov = lo <= pt <= hi
        ent = entropy(flat[k])
        res[k] = (pt, lo, hi)
        print(f"    {k:<12s} S = {pt:.4f} [{lo:.4f}, {hi:.4f}]  "
              f"covered={'YES' if cov else 'NO'}   entropy {ent:.4f} bits")
        OUT[k] = dict(S=round(pt, 4), lo=round(float(lo), 4),
                      hi=round(float(hi), 4), covered=bool(cov),
                      entropy_bits=round(ent, 4))
    e_exp = entropy(flat["experimental"])
    print(f"    {'experimental':<12s} S = 0 by definition"
          f"                          entropy {e_exp:.4f} bits")
    OUT["experimental"] = dict(S=0.0, entropy_bits=round(e_exp, 4))

    print("\n(2) PAIRED comparison: generated vs repacked")
    print("    (same 80 generated proteins, so this bootstrap is properly")
    print("     paired and the finite-sample inflation cancels)")
    gp, rp = pops["generated"], pops["repacked"]
    d_pt = S_of(flat["generated"], ref_t, ctx, w, rng) - \
        S_of(flat["repacked"], ref_t, ctx, w, rng)
    bs = []
    for _ in range(400):
        i = rng.integers(0, len(gp), len(gp))
        a = S_of([p for j in i for p in gp[j]], ref_t, ctx, w, rng, n_perm=3)
        b = S_of([p for j in i for p in rp[j]], ref_t, ctx, w, rng, n_perm=3)
        if np.isfinite(a) and np.isfinite(b):
            bs.append(a - b)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"    S(generated) - S(repacked) = {d_pt:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    OUT["paired_gen_minus_repack"] = dict(point=round(d_pt, 4),
                                          lo=round(float(lo), 4),
                                          hi=round(float(hi), 4))

    print("\n(3) THE PHASE A GATE (binding, per PREREG §2)")
    ar, gn, rpk = res["ae_recon"][0], res["generated"][0], res["repacked"][0]
    head = gn - ar
    frac = (gn - rpk) / head if head > 1e-9 else np.nan
    g1 = gn > ar
    g2 = res["generated"][1] > res["ae_recon"][2]
    g3 = ar < 0.5
    g4 = frac < 0.80
    print(f"    1. generated worse than AE recon         "
          f"({gn:.3f} > {ar:.3f})?      {'PASS' if g1 else 'FAIL'}")
    print(f"    2. CIs disjoint                          "
          f"({res['generated'][1]:.3f} > {res['ae_recon'][2]:.3f})?      "
          f"{'PASS' if g2 else 'FAIL'}")
    print(f"    3. AE reference well below the no-dependence level "
          f"({ar:.3f} < 0.5)? {'PASS' if g3 else 'FAIL'}")
    print(f"    4. repacking leaves real headroom "
          f"(closes {frac:.1%} < 80%)?  {'PASS' if g4 else 'FAIL'}")
    print(f"\n    headroom above the AE reference: {head:+.4f}")
    print(f"    ordinary repacking closes:       {frac:.1%}")
    print(f"    ** on the clash-based C_clash statistic repacking closed")
    print(f"       95.5% and was statistically indistinguishable from natural.")
    print(f"       The drop to {frac:.0%} here is the objective confound")
    print(f"       removed. **")
    allp = g1 and g2 and g3 and g4
    print(f"\n    GATE: {'PASSED' if allp else 'FAILED'}")
    if gn > 1.0:
        print(f"\n    NOTE: S(generated) = {gn:.3f} EXCEEDS 1.0, so generated")
        print(f"    proteins are not merely missing dependence -- their")
        print(f"    dependence structure is worse than having none. This is")
        print(f"    consistent with the known result that generated")
        print(f"    coordination falls BELOW independence at 7-8 A.")
    OUT["gate"] = dict(g1=bool(g1), g2=bool(g2), g3=bool(g3), g4=bool(g4),
                       passed=bool(allp), headroom=round(float(head), 4),
                       repack_closes=round(float(frac), 4),
                       generated_worse_than_no_dependence=bool(gn > 1.0))
    json.dump(OUT, open("results/ad3_dependency_stats.json", "w"), indent=2)
    print("\nwrote results/ad3_dependency_stats.json")


if __name__ == "__main__":
    main()
