#!/usr/bin/env python
"""ARM B2 analysis: does established refinement rescue high-noise samples?

Reads results/a5_proteins.parquet and results/a5_residues.parquet and answers
the one question the arm exists for:

  high-noise LD1 recovers chemical diversity and exposed hydrophobic patches,
  at some cost in structural quality. Does a recognised repacker restore the
  quality WITHOUT giving the diversity back?

All uncertainty is a PROTEIN-level bootstrap, 4000 draws, percentile CIs
(PROTOCOL-benchmark.md section 3). Residues within a protein are not
independent, so pooled residue statistics -- chi1 entropy, rotamer TVD,
burial odds ratio -- are recomputed inside each bootstrap draw from a
resampled set of PROTEINS, never from resampled residues.

Bonferroni: FIVE arms are compared against the default-noise baseline
(high/none, high/faspr, high/rosetta, high/greedy, low/faspr), so the
corrected alpha is 0.05 / 5 = 0.01 and the corrected interval is the
0.5-99.5 percentile. Both the nominal 95% and the corrected interval are
printed. The count was 4 before PyRosetta installed and became 5 when the
Rosetta packer arm was added; raising it only makes every test STRICTER, so
no conclusion here was reached under a looser threshold than it is reported
under. Arms derived from Agent 3's seed-0-only bank are exploratory and are
not in the corrected family.

    .venv/bin/python scripts/a5_report.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
warnings.filterwarnings("ignore")

RES = Path("results")
NDRAW = 4000
BURIED_RSA = 0.25
WELLS = np.array(["m", "t", "p"])
N_COMPARED = 5
ALPHA = 0.05 / N_COMPARED
PCT = [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)]
rng = np.random.default_rng(0)

# established references, from PROTOCOL-benchmark.md section 0
REF_PATCH6 = dict(crystal=0.378, afdb=0.656)


def arm_name(r):
    return f"{r.source}/{r.refiner}"


# ------------------------------------------------------- bootstrap engines
def boot_mean(v, n=NDRAW):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    b = np.array([np.mean(rng.choice(v, len(v), replace=True))
                  for _ in range(n)])
    lo, hi = np.percentile(b, [2.5, 97.5])
    blo, bhi = np.percentile(b, PCT)
    return v.mean(), lo, hi, blo, bhi


def boot_paired(a, b, n=NDRAW):
    """a and b are aligned per-protein vectors (same protein, two refiners)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    s = np.array([np.mean(rng.choice(d, len(d), replace=True))
                  for _ in range(n)])
    lo, hi = np.percentile(s, [2.5, 97.5])
    blo, bhi = np.percentile(s, PCT)
    return d.mean(), lo, hi, blo, bhi


def _pct(out, point):
    out = np.asarray(out, float)
    out = out[np.isfinite(out)]
    if len(out) < 2:
        return point, np.nan, np.nan, np.nan, np.nan
    lo, hi = np.percentile(out, [2.5, 97.5])
    blo, bhi = np.percentile(out, PCT)
    return point, lo, hi, blo, bhi


def rot_counts(res, types):
    """(n_proteins, n_types, 3) counts of chi1 wells m/t/p.

    Pooling residues then bootstrapping PROTEINS is the required design, and
    summing per-protein count slices is exactly equivalent to concatenating
    the resampled proteins' residue rows -- just fast enough to do 4000 times.
    """
    prots = sorted(res.protein.unique())
    ti = {t: k for k, t in enumerate(types)}
    wi = {w: k for k, w in enumerate(WELLS)}
    C = np.zeros((len(prots), len(types), 3))
    for a, p in enumerate(prots):
        g = res[res.protein == p]
        for t, w in zip(g.aa3.to_numpy(), g.rot1.to_numpy()):
            if t in ti and w in wi:
                C[a, ti[t], wi[w]] += 1
    return C


def _entropy_from(C, minn=10):
    tot = C.sum(1)
    keep = tot >= minn
    if not keep.any():
        return np.nan
    p = C[keep] / tot[keep, None]
    return float(np.mean(-(p * np.log(p + 1e-12)).sum(1)))


def _tvd_from(C, ref, minn=20):
    tot = C.sum(1)
    keep = (tot >= minn) & np.isfinite(ref).all(1)
    if not keep.any():
        return np.nan
    p = C[keep] / tot[keep, None]
    return float(np.mean(0.5 * np.abs(p - ref[keep]).sum(1)))


def boot_counts(C, fn, n=NDRAW):
    point = fn(C.sum(0))
    out = [fn(C[rng.integers(0, len(C), len(C))].sum(0)) for _ in range(n)]
    return _pct(out, point)


def boot_counts_paired(CA, CB, fn, n=NDRAW):
    """Paired contrast of a POOLED statistic: CA and CB are indexed by the
    same proteins in the same order, and each draw resamples proteins once
    and applies that one index set to both arms."""
    point = fn(CA.sum(0)) - fn(CB.sum(0))
    out = []
    for _ in range(n):
        k = rng.integers(0, len(CA), len(CA))
        out.append(fn(CA[k].sum(0)) - fn(CB[k].sum(0)))
    return _pct(out, point)


def burial_counts(res):
    """(n_proteins, 4): hyd-buried, hyd-exposed, polar-buried, polar-exposed."""
    prots = sorted(res.protein.unique())
    C = np.zeros((len(prots), 4))
    for a, p in enumerate(prots):
        g = res[res.protein == p]
        h, q = g[g.hydrophobic], g[~g.hydrophobic]
        C[a] = [(h.rsa < BURIED_RSA).sum(), (h.rsa >= BURIED_RSA).sum(),
                (q.rsa < BURIED_RSA).sum(), (q.rsa >= BURIED_RSA).sum()]
    return C


def _or_from(v):
    a, b, c, d = v
    if min(b, c) == 0 or min(a, d) == 0:
        return np.nan
    return float((a * d) / (b * c))


# ------------------------------------------- pooled residue-level statistics
def chi1_entropy(g):
    """Mean over residue types of the chi1 p/t/m entropy, in nats.

    Same definition as scripts/audit_report.py (>= 10 residues of a type).
    """
    out = []
    for _, h in g.groupby("aa3"):
        s = h.rot1.value_counts()
        s = s[s.index.isin(["m", "t", "p"])].to_numpy(float)
        if s.sum() >= 10:
            p = s / s.sum()
            out.append(float(-(p * np.log(p + 1e-12)).sum()))
    return float(np.mean(out)) if out else np.nan


def _marg(g, minn=20):
    out = {}
    for aa, h in g.groupby("aa3"):
        s = h.rot1.value_counts()
        s = s.reindex(WELLS).fillna(0).to_numpy(float)
        if s.sum() >= minn:
            out[aa] = s / s.sum()
    return out


def fisher(k1, n1, k2, n2):
    from scipy.stats import fisher_exact
    return float(fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])


# ---------------------------------------------------------------- reporting
def gates(g):
    v1 = (3.75 <= g.ca_mean.mean() <= 3.85) and g.ca_sd.mean() <= 0.10
    v2 = g.clash.mean() <= 0.10
    v3 = 1.95 <= g.rg.mean() <= 2.45
    v4 = 0.20 <= g.mean_rsa.mean() <= 0.45
    v5 = len(g) >= 24
    bad = "".join(n for n, ok in zip("12345", (v1, v2, v3, v4, v5)) if not ok)
    return ("PASS" if not bad else "FAIL:" + bad), (v1, v2, v3, v4, v5)


def line(label, stat):
    m, lo, hi, blo, bhi = stat
    return (f"  {label:30s} {m:9.4f}  95% [{lo:8.4f}, {hi:8.4f}]"
            f"  bonf [{blo:8.4f}, {bhi:8.4f}]")


def main() -> None:
    dp = pd.read_parquet(RES / "a5_proteins.parquet")
    dr = pd.read_parquet(RES / "a5_residues.parquet")
    dp["armn"] = dp.apply(arm_name, axis=1)
    dr["armn"] = dr.source + "/" + dr.refiner
    order = ["crystal", "afdb", "low", "high"]
    arms = sorted(dp.armn.unique(),
                  key=lambda a: (order.index(a.split("/")[0])
                                 if a.split("/")[0] in order else 9,
                                 "none" not in a, a))
    NAT = [a for a in arms if a.split("/")[0] in ("crystal", "afdb")]
    GEN = [a for a in arms if a not in NAT]
    print(f"{len(dp)} proteins, {len(dr):,} residues, arms: {arms}")
    print(f"Bonferroni over {N_COMPARED} compared arms: alpha = {ALPHA:.4f}\n")

    # AFDB reference marginals for the rotamer TVD
    afdb = pd.read_parquet(RES / "audit_afdb.parquet")
    exp = pd.read_parquet(RES / "audit_residues.parquet")
    exp = exp[exp.arm == "experimental"]
    ref_afdb = _marg(afdb)
    TYPES = sorted(ref_afdb)
    REF = np.array([ref_afdb[t] for t in TYPES])

    # ============================ 1. validity gates =====================
    print("=" * 78)
    print("1. VALIDITY GATES V1-V5 (an arm failing any gate is FAILED)")
    print("=" * 78)
    print(f"{'arm':16s} {'n':>3s} {'ca_mean':>8s} {'ca_sd':>7s} "
          f"{'clash/res':>9s} {'Rg/L^.38':>9s} {'meanRSA':>8s} {'gates':>9s}")
    gate_ok = {}
    for a in arms:
        g = dp[dp.armn == a]
        tag, _ = gates(g)
        gate_ok[a] = tag == "PASS"
        print(f"{a:16s} {len(g):3d} {g.ca_mean.mean():8.3f} "
              f"{g.ca_sd.mean():7.3f} {g.clash.mean():9.4f} "
              f"{g.rg.mean():9.3f} {g.mean_rsa.mean():8.3f} {tag:>9s}")

    # ============================ 2. headline table =====================
    print("\n" + "=" * 78)
    print("2. QUALITY and DIVERSITY per arm (protein-level bootstrap)")
    print("=" * 78)
    scalar = [("clash", "clashes per residue", "quality"),
              ("hb_per_res", "H-bonds per residue", "quality"),
              ("sb_per_res", "salt bridges per residue", "quality"),
              ("unsat_per_buried", "buried unsat / buried res", "quality"),
              ("hphob_per_res", "hydrophobic contacts/res", "quality"),
              ("worst_bond", "worst side-chain bond dev (A)", "quality"),
              ("worst_angle", "worst side-chain angle dev (deg)", "quality"),
              ("largest_patch", "largest exposed hyd patch", "diversity"),
              ("n_patches_ge3", "patches >= 3", "diversity"),
              ("surf_ratio", "surf_ratio", "diversity"),
              ("n_exposed_hyd", "exposed hyd residues", "diversity"),
              ("exposed_hyd_sasa", "exposed hyd SASA (A^2)", "aggregation"),
              ("largest_patch_area", "largest patch area (A^2)", "aggregation"),
              ("chi1_moved_frac", "frac chi1 moved > 40 deg", "effect"),
              ("seconds", "refiner seconds / protein", "runtime")]
    rows = []
    for a in arms:
        g = dp[dp.armn == a]
        r = {"arm": a, "n": len(g), "gates": gate_ok[a]}
        for c, _, _ in scalar:
            m, lo, hi, blo, bhi = boot_mean(g[c])
            r[c], r[c + "_lo"], r[c + "_hi"] = m, lo, hi
        k = int((g.largest_patch >= 6).sum())
        m, lo, hi, blo, bhi = boot_mean((g.largest_patch >= 6).astype(float))
        r.update(patch6=m, patch6_lo=lo, patch6_hi=hi,
                 patch6_blo=blo, patch6_bhi=bhi, patch6_k=k)
        sub = dr[dr.armn == a]
        C = rot_counts(sub, TYPES)
        B = burial_counts(sub)
        for nm, C_, fn in (
                ("chi1_entropy", C, _entropy_from),
                ("rot_tvd_afdb", C, lambda v: _tvd_from(v, REF)),
                ("burial_or", B, _or_from)):
            m, lo, hi, blo, bhi = boot_counts(C_, fn)
            r[nm], r[nm + "_lo"], r[nm + "_hi"] = m, lo, hi
            r[nm + "_blo"], r[nm + "_bhi"] = blo, bhi
        rows.append(r)
    tab = pd.DataFrame(rows)
    tab.to_parquet(RES / "a5_summary.parquet", index=False)

    for group in ("quality", "diversity", "aggregation", "effect", "runtime"):
        print(f"\n--- {group} ---")
        for c, label, gr in scalar:
            if gr != group:
                continue
            print(f"  {label}")
            for a in arms:
                r = tab[tab.arm == a].iloc[0]
                print(f"      {a:16s} {r[c]:9.4f} "
                      f"[{r[c + '_lo']:8.4f}, {r[c + '_hi']:8.4f}]")
        if group == "diversity":
            print("  P(largest exposed hyd patch >= 6)  "
                  f"[crystal {REF_PATCH6['crystal']}, "
                  f"afdb {REF_PATCH6['afdb']}]")
            for a in arms:
                r = tab[tab.arm == a].iloc[0]
                print(f"      {a:16s} {r.patch6:9.4f} "
                      f"[{r.patch6_lo:8.4f}, {r.patch6_hi:8.4f}]  "
                      f"bonf [{r.patch6_blo:.4f}, {r.patch6_bhi:.4f}]  "
                      f"({int(r.patch6_k)}/{int(r.n)})")
            for nm, label in (("chi1_entropy", "chi1 rotamer entropy (nats)"),
                              ("rot_tvd_afdb", "chi1 rotamer TVD vs AFDB"),
                              ("burial_or", "burial/hydrophobicity OR")):
                print(f"  {label}")
                for a in arms:
                    r = tab[tab.arm == a].iloc[0]
                    print(f"      {a:16s} {r[nm]:9.4f} "
                          f"[{r[nm + '_lo']:8.4f}, {r[nm + '_hi']:8.4f}]  "
                          f"bonf [{r[nm + '_blo']:.4f}, {r[nm + '_bhi']:.4f}]")
                if nm == "chi1_entropy":
                    for nmr, rf in (("experimental", exp), ("afdb", afdb)):
                        print(f"      {'REF ' + nmr:16s} "
                              f"{chi1_entropy(rf):9.4f}")

    # ============================ 3. paired contrasts ===================
    print("\n" + "=" * 78)
    print("3. WHAT REFINEMENT DOES, paired on the SAME protein")
    print("=" * 78)
    pairs = [("high", "faspr", "none"), ("high", "rosetta", "none"),
             ("high", "greedy", "none"),
             ("low", "faspr", "none"), ("low", "rosetta", "none"),
             ("low", "greedy", "none"),
             # CONTROL: what the refiner does to a REAL protein. If FASPR
             # costs 20% of salt bridges on deposited crystals too, then the
             # same 20% on LD1 says nothing about LD1.
             ("crystal", "faspr", "none"), ("crystal", "rosetta", "none"),
             ("crystal", "greedy", "none")]
    for src, ref, base in pairs:
        A = dp[(dp.source == src) & (dp.refiner == ref)].set_index("protein")
        B = dp[(dp.source == src) & (dp.refiner == base)].set_index("protein")
        common = A.index.intersection(B.index)
        if len(common) < 2:
            continue
        print(f"\n--- {src}/{ref} minus {src}/{base}  ({len(common)} proteins "
              f"paired) ---")
        for c, label, _ in scalar:
            if c == "seconds":
                continue
            print(line(label, boot_paired(A.loc[common, c],
                                          B.loc[common, c])))
        print(line("rel. H-bond change (%)",
                   boot_paired(100 * (A.loc[common, "hb_per_res"]
                                      / B.loc[common, "hb_per_res"] - 1),
                               np.zeros(len(common)))))
        print(line("rel. salt-bridge change (%)",
                   boot_paired(100 * (A.loc[common, "sb_per_res"]
                                      / B.loc[common, "sb_per_res"].replace(0, np.nan)
                                      - 1), np.zeros(len(common)))))
        # pooled residue statistics, paired by resampling the protein set once
        # per draw and applying it to both arms
        ra = dr[(dr.source == src) & (dr.refiner == ref)]
        rb = dr[(dr.source == src) & (dr.refiner == base)]
        CA, CB = rot_counts(ra, TYPES), rot_counts(rb, TYPES)
        BA, BB = burial_counts(ra), burial_counts(rb)
        print(line("chi1 rotamer entropy (nats)",
                   boot_counts_paired(CA, CB, _entropy_from)))
        print(line("chi1 rotamer TVD vs AFDB",
                   boot_counts_paired(CA, CB, lambda v: _tvd_from(v, REF))))
        print(line("burial/hydrophobicity OR",
                   boot_counts_paired(BA, BB, _or_from)))

    # ============================ 4. noise effect =======================
    print("\n" + "=" * 78)
    print("4. WHAT RAISING NOISE DOES, before any refinement (unpaired: the")
    print("   two noise levels are different samples, matched only by seed)")
    print("=" * 78)
    hi_g, lo_g = dp[dp.armn == "high/none"], dp[dp.armn == "low/none"]
    cry, afd = dp[dp.armn == "crystal/none"], dp[dp.armn == "afdb/none"]
    print(f"  {'metric':30s} {'low':>9s} {'high':>9s} "
          f"{'diff (unpaired bootstrap)':>30s} {'crystal':>9s} {'afdb':>9s}")
    for c, label, _ in scalar:
        if c in ("seconds", "chi1_moved_frac"):
            continue
        a, b = hi_g[c].mean(), lo_g[c].mean()
        va, vb = hi_g[c].to_numpy(float), lo_g[c].to_numpy(float)
        s = np.array([np.mean(rng.choice(va, len(va), replace=True))
                      - np.mean(rng.choice(vb, len(vb), replace=True))
                      for _ in range(NDRAW)])
        lo2, hi2 = np.percentile(s, [2.5, 97.5])
        print(f"  {label:30s} {b:9.4f} {a:9.4f}   "
              f"{a - b:+9.4f} [{lo2:+.4f}, {hi2:+.4f}]   "
              f"{cry[c].mean():9.4f} {afd[c].mean():9.4f}")
    print(f"  {'P(patch>=6)':30s} low "
          f"{(lo_g.largest_patch >= 6).mean():8.4f} -> high "
          f"{(hi_g.largest_patch >= 6).mean():8.4f}   Fisher p = "
          f"{fisher(int((hi_g.largest_patch >= 6).sum()), len(hi_g), int((lo_g.largest_patch >= 6).sum()), len(lo_g)):.4f}")

    # ============================ 5. the verdict ========================
    print("\n" + "=" * 78)
    print("5. VERDICT on arm B2")
    print("=" * 78)
    base = tab[tab.arm == "low/none"].iloc[0]
    hi = tab[tab.arm == "high/none"].iloc[0]
    print("Three questions per refined arm, each with the statistic that")
    print("actually answers it:")
    print("  Q1 does it KEEP the diversity the noise recovered? -- paired")
    print("     vs the SAME unrefined high-noise proteins")
    print("  Q2 does it RESTORE quality? -- paired, same proteins")
    print("  Q3 does the result still beat default noise on diversity?")
    print("     -- Fisher exact on P(patch>=6) vs low/none")
    todo = [("high", "faspr"), ("high", "rosetta"), ("high", "greedy"),
            ("low", "faspr"), ("low", "rosetta")]
    todo += [(s, r) for s in sorted(dp.source.unique()) if s.startswith("a3_")
             for r in ("faspr", "rosetta")]
    for src, ref in todo:
        a = f"{src}/{ref}"
        if a not in arms or f"{src}/none" not in arms:
            continue
        r = tab[tab.arm == a].iloc[0]
        b = tab[tab.arm == f"{src}/none"].iloc[0]
        A = dp[(dp.source == src) & (dp.refiner == ref)].set_index("protein")
        B = dp[(dp.source == src) & (dp.refiner == "none")].set_index("protein")
        cm = A.index.intersection(B.index)
        ra = dr[(dr.source == src) & (dr.refiner == ref)]
        rb = dr[(dr.source == src) & (dr.refiner == "none")]
        ent = boot_counts_paired(rot_counts(ra, TYPES), rot_counts(rb, TYPES),
                                 _entropy_from)
        hb = boot_paired(A.loc[cm, "hb_per_res"], B.loc[cm, "hb_per_res"])
        sb = boot_paired(A.loc[cm, "sb_per_res"], B.loc[cm, "sb_per_res"])
        cl = boot_paired(A.loc[cm, "clash"], B.loc[cm, "clash"])
        lp = boot_paired(A.loc[cm, "largest_patch"],
                         B.loc[cm, "largest_patch"])
        p = fisher(int(r.patch6_k), int(r.n), int(base.patch6_k), int(base.n))

        def verdict(stat, good_if_positive, name):
            m, lo, hi_, blo, bhi = stat
            sig = not (blo <= 0 <= bhi)
            if not sig:
                return f"{name} {m:+.4f} bonf[{blo:+.4f},{bhi:+.4f}] UNCHANGED"
            better = (m > 0) == good_if_positive
            return (f"{name} {m:+.4f} bonf[{blo:+.4f},{bhi:+.4f}] "
                    f"{'IMPROVED' if better else 'DAMAGED'}")
        print(f"\n  {a}   gates {'PASS' if r.gates else 'FAIL'}   "
              f"{r.seconds:.3f} s/protein")
        print(f"    Q1 diversity kept : {verdict(lp, True, 'largest patch')}")
        print(f"                        {verdict(ent, True, 'chi1 entropy ')}")
        print(f"    Q2 quality        : {verdict(cl, False, 'clashes      ')}")
        print(f"                        {verdict(hb, True, 'H-bonds      ')}")
        print(f"                        {verdict(sb, True, 'salt bridges ')}")
        print(f"    Q3 vs low/none    : P(patch>=6) {r.patch6:.3f} vs "
              f"{base.patch6:.3f}, Fisher p = {p:.4f} "
              f"(corrected alpha {ALPHA:.4f}) -> "
              f"{'WINS' if p < ALPHA else 'not significant'}")
    # ---------------- threshold fragility of the binarised primary ---------
    print("\n" + "-" * 78)
    print("  THRESHOLD FRAGILITY of P(largest >= 6). The pre-registered")
    print("  primary is a BINARISED metric and the largest-patch distribution")
    print("  piles up right at the cut, so a refiner that nudges RSA upward")
    print("  can convert 5s into 6s without changing the distribution. The")
    print("  cut stays at 6 (pre-registered); this is a labelled robustness")
    print("  check, not a replacement metric.")
    print(f"\n  {'arm':16s} {'dRSA':>7s} {'dNexp':>7s}  "
          + "  ".join(f"P(>={k})" for k in (4, 5, 6, 7, 8))
          + "   mean largest patch")
    for src in ("low", "high"):
        B = dp[(dp.source == src) & (dp.refiner == "none")].set_index("protein")
        for ref in ("none", "faspr", "rosetta", "greedy"):
            g = dp[(dp.source == src) & (dp.refiner == ref)]
            if g.empty:
                continue
            A = g.set_index("protein")
            c = A.index.intersection(B.index)
            drsa = (A.loc[c, "mean_rsa"] - B.loc[c, "mean_rsa"]).mean()
            dn = (A.loc[c, "n_exposed_hyd"]
                  - B.loc[c, "n_exposed_hyd"]).mean()
            ks = "  ".join(f"{int((g.largest_patch >= k).sum()):2d}/{len(g)}"
                           for k in (4, 5, 6, 7, 8))
            print(f"  {src + '/' + ref:16s} {drsa:+7.4f} {dn:+7.3f}  {ks}"
                  f"       {g.largest_patch.mean():.3f}")
    print("\n  If an arm separates from unrefined ONLY at k = 6 and not at")
    print("  k = 5 or 7, its 'win' is three proteins crossing a knife edge,")
    print("  not a diversity gain. Read the mean largest patch beside it.")

    # ------- distance from natural, because direction alone is not quality --
    print("\n" + "-" * 78)
    print("  DISTANCE FROM CRYSTAL, for the metrics where LD1 OVERSHOOTS.")
    print("  'fewer salt bridges' is only damage if LD1 had the right number;")
    print("  it has roughly twice too many, so some of the loss is a fix.")
    cr = tab[tab.arm == "crystal/none"].iloc[0]
    af = tab[tab.arm == "afdb/none"].iloc[0]
    for c, label in (("hb_per_res", "H-bonds per residue"),
                     ("sb_per_res", "salt bridges per residue"),
                     ("unsat_per_buried", "buried unsat / buried"),
                     ("clash", "clashes per residue"),
                     ("burial_or", "burial/hydrophobicity OR"),
                     ("chi1_entropy", "chi1 rotamer entropy"),
                     ("largest_patch", "largest exposed hyd patch"),
                     ("exposed_hyd_sasa", "exposed hyd SASA (A^2)")):
        print(f"\n    {label}   crystal {cr[c]:.4f}   afdb {af[c]:.4f}")
        for a in [g for g in GEN if not g.startswith("a3_")]:
            r = tab[tab.arm == a].iloc[0]
            print(f"      {a:14s} {r[c]:9.4f}   |x - crystal| = "
                  f"{abs(r[c] - cr[c]):8.4f}")

    print("\n  What NO repacker can do, by construction: it does not change")
    print("  residue identity. The burial/hydrophobicity odds ratio moves")
    print(f"  from {base.burial_or:.1f} at default noise to "
          f"{hi.burial_or:.1f} at high noise, against crystal "
          f"{cr.burial_or:.1f} and AFDB {af.burial_or:.1f}:")
    print("  high noise is what fixes it, and FASPR leaves it where it found")
    print("  it. Identity assignment is exactly the part of the surface")
    print("  deficit a repacker cannot reach (~43% of the gap, PROTOCOL")
    print("  section 0); a sequence designer such as ProteinMPNN can, which")
    print("  is why arm B4 and not B2 owns that comparison.")
    print("  Designability (scTM) is Agent 2's pipeline and is not claimed")
    print("  here; these are structural-quality and diversity metrics only.")
    print(f"\nwrote {RES / 'a5_summary.parquet'}")


if __name__ == "__main__":
    main()
