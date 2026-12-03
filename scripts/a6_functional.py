#!/usr/bin/env python
"""AGENT 6 / independent re-analysis of the functional-site enrichment claim.

Audits `scripts/exp_functional_sites.py`, whose headline is
"exposed hydrophobics are enriched at functional sites, OR 2.385 [1.918,
2.925]". Three pre-registered attacks (AGENT-6-audit.md s0.4):

  A4 the reported OR is the ARITHMETIC MEAN of per-protein odds ratios. The
     mean of a ratio is upward-biased by small denominators. Recompute as a
     pooled (Mantel-Haenszel) OR and as a geometric mean.
  A5 `if min(a,b,c,dd) > 0` drops any protein with an empty cell -- including
     every protein with NO exposed functional hydrophobic, i.e. the evidence
     AGAINST enrichment. Recompute on all proteins with Haldane-Anscombe.
  A6 ligand pockets are CONCAVE, so "exposed" functional residues may simply
     be less exposed. P(hyd) rises steeply as RSA falls, so the enrichment may
     be a burial gradient wearing a functional label. Stratify inside narrow
     RSA bands and report each group's RSA distribution.

Everything is computed with my own parser and my own Biopython SASA.

    .venv/bin/python scripts/a6_functional.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import a6_lib as L  # noqa: E402

RAW = Path("data/crystal_raw")
RES = Path("results")
EXPOSED, LIG_CUT, IFACE_CUT, LINK = 0.25, 4.5, 5.0, 8.0
# identical blacklist to theirs, so the only differences are the ones I test
ADDITIVES = {
    "HOH", "DOD", "GOL", "EDO", "PEG", "PG4", "1PE", "2PE", "P6G", "PGE",
    "MPD", "SO4", "PO4", "ACT", "ACY", "DMS", "TRS", "EPE", "MES", "IMD",
    "FMT", "CIT", "TAR", "MLI", "BME", "DTT", "NO3", "CO3", "AZI", "FLC",
    "NH4", "MOH", "IPA", "ETA", "BU3", "12P", "15P", "SIN", "SCN", "CAC",
    "UNX", "UNL", "PE4", "XPE", "7PE", "OLC", "LDA", "BOG", "C8E", "TLA",
}


def read_raw(path):
    """All chains, heavy atoms only, first altloc, first model; + HETATMs."""
    prot, het, order = {}, {}, []
    for line in Path(path).read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        tag = line[:6]
        if tag[:4] != "ATOM" and tag[:6] != "HETATM":
            continue
        name = line[12:16].strip()
        el = line[76:78].strip()
        if el == "H" or el == "D" or (not el and name[:1] == "H"):
            continue
        resn = line[17:20].strip()
        ch, key = line[21], (line[21], line[22:26].strip(), line[26])
        xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        if tag[:4] == "ATOM" and resn in L.MAXASA_TIEN:
            if key not in prot:
                prot[key] = dict(chain=ch, resname=resn, atoms={})
                order.append(key)
            prot[key]["atoms"].setdefault(name, xyz)
        else:
            if resn in L.MAXASA_TIEN:      # MSE etc. stay out of the ligand set
                continue
            het.setdefault(key, dict(resname=resn, xyz=[]))["xyz"].append(xyz)
    if not order:
        return None
    counts = {}
    for k in order:
        if "CA" in prot[k]["atoms"]:
            counts[prot[k]["chain"]] = counts.get(prot[k]["chain"], 0) + 1
    cid = next((c for c in dict.fromkeys(prot[k]["chain"] for k in order)
                if counts.get(c, 0) >= 32), None)
    if cid is None:
        return None
    keep = [k for k in order if prot[k]["chain"] == cid
            and "CA" in prot[k]["atoms"]]
    other = np.array([v for k in order if prot[k]["chain"] != cid
                      and "CA" in prot[k]["atoms"]
                      for v in prot[k]["atoms"].values()], float).reshape(-1, 3)
    lig = np.array([v for h in het.values()
                    if h["resname"] not in ADDITIVES and len(h["xyz"]) >= 6
                    for v in h["xyz"]], float).reshape(-1, 3)
    nlig = sum(1 for h in het.values()
               if h["resname"] not in ADDITIVES and len(h["xyz"]) >= 6)
    return dict(names=np.array([prot[k]["resname"] for k in keep], dtype=object),
                atoms=[prot[k]["atoms"] for k in keep], chain=cid,
                other=other, lig=lig, nlig=nlig, tag=Path(path).stem)


def annotate(st):
    L_ = len(st["names"])
    lig_near, iface = np.zeros(L_, bool), np.zeros(L_, bool)
    for i, at in enumerate(st["atoms"]):
        xyz = np.array(list(at.values()), float)
        if len(st["lig"]):
            lig_near[i] = bool((np.linalg.norm(
                xyz[:, None] - st["lig"][None], axis=-1) < LIG_CUT).any())
        if len(st["other"]):
            iface[i] = bool((np.linalg.norm(
                xyz[:, None] - st["other"][None], axis=-1) < IFACE_CUT).any())
    return lig_near, iface


def main() -> None:
    recs = []
    files = sorted(RAW.glob("*.pdb"))
    for i, p in enumerate(files):
        try:
            st = read_raw(p)
        except Exception:
            continue
        if st is None or not 40 <= len(st["names"]) <= 320:
            continue
        _, rsa = L.rsa_of(st)
        lig, iface = annotate(st)
        recs.append(dict(tag=st["tag"], names=st["names"], rsa=rsa,
                         cb=L.cb_points(st), lig=lig, iface=iface,
                         nlig=st["nlig"], multimer=bool(len(st["other"]))))
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(files)}, {len(recs)} usable", flush=True)
    print(f"\n{len(recs)} usable entries "
          f"({sum(r['multimer'] for r in recs)} multimeric, "
          f"{sum(r['nlig'] > 0 for r in recs)} with a relevant ligand)")

    tab = []
    for r in recs:
        h = np.isin(r["names"], list(L.HYD9))
        e = r["rsa"] >= EXPOSED
        f = r["lig"] | r["iface"]
        tab.append(dict(tag=r["tag"],
                        a=int((h & e & f).sum()), b=int((~h & e & f).sum()),
                        c=int((h & e & ~f).sum()), d=int((~h & e & ~f).sum()),
                        rsa_f=float(r["rsa"][e & f].mean()) if (e & f).any() else np.nan,
                        rsa_n=float(r["rsa"][e & ~f].mean()) if (e & ~f).any() else np.nan,
                        multimer=r["multimer"], nlig=r["nlig"]))
    T = pd.DataFrame(tab)
    T.to_parquet(RES / "a6_functional_tables.parquet", index=False)

    print("\n=== GATE C5 re-check on this population (known sign) ===")
    pb, pe = [], []
    for r in recs:
        h = np.isin(r["names"], list(L.HYD9))
        b, e = r["rsa"] < EXPOSED, r["rsa"] >= EXPOSED
        if b.sum() >= 5 and e.sum() >= 5:
            pb.append(h[b].mean()); pe.append(h[e].mean())
    print(f"  P(hyd|buried) {np.mean(pb):.4f}  vs  P(hyd|exposed) "
          f"{np.mean(pe):.4f}  -> {'PASS' if np.mean(pb) > np.mean(pe) else 'FAIL'}")

    # ---------------- A4 / A5: estimator and selection -------------------
    print("\n=== A4/A5: four estimators of the same odds ratio ===")
    sel = T[(T[['a', 'b', 'c', 'd']] > 0).all(1)]
    print(f"  proteins with all four cells non-empty: {len(sel)}/{len(T)}"
          f"   (dropped: {len(T) - len(sel)})")
    drop = T[~T.index.isin(sel.index)]
    print(f"  of the dropped, a==0 (NO functional exposed hydrophobic): "
          f"{int((drop.a == 0).sum())}; b==0: {int((drop.b == 0).sum())}; "
          f"c==0: {int((drop.c == 0).sum())}; d==0: {int((drop.d == 0).sum())}")

    def ci_of(fn, frame, seed=7):
        rg = np.random.default_rng(seed)
        idx = np.arange(len(frame))
        pt = fn(frame)
        b = np.array([fn(frame.iloc[rg.integers(0, len(idx), len(idx))])
                      for _ in range(4000)], float)
        b = b[np.isfinite(b)]
        return pt, *np.percentile(b, [2.5, 97.5])

    theirs = lambda F: float(np.mean((F.a * F.d) / (F.b * F.c)))          # noqa
    geo = lambda F: float(np.exp(np.mean(np.log((F.a * F.d) / (F.b * F.c)))))  # noqa

    def ha_geo(F):
        a, b, c, d = (F.a + .5, F.b + .5, F.c + .5, F.d + .5)
        return float(np.exp(np.mean(np.log((a * d) / (b * c)))))

    def mh(F):
        a, b, c, d = F.a.values, F.b.values, F.c.values, F.d.values
        n = a + b + c + d
        num = (a * d / n).sum(); den = (b * c / n).sum()
        return float(num / max(den, 1e-12))

    out = []
    for nm, fn, frame in (
            ("arithmetic mean of ORs, zero-cell proteins dropped (THEIRS)",
             theirs, sel),
            ("geometric mean of ORs, zero-cell proteins dropped", geo, sel),
            ("geometric mean, Haldane-Anscombe, ALL proteins", ha_geo, T),
            ("Mantel-Haenszel pooled OR, ALL proteins", mh, T),
            ("Mantel-Haenszel pooled OR, same subset as theirs", mh, sel)):
        m, lo, hi = ci_of(fn, frame)
        out.append(dict(estimator=nm, n=len(frame), est=m, lo=lo, hi=hi))
        print(f"  {m:6.3f} [{lo:.3f}, {hi:.3f}]  n={len(frame):3d}  {nm}")

    # ---------------- A6: the burial confound ----------------------------
    print("\n=== A6: are 'functional exposed' residues simply LESS exposed? ===")
    print(f"  mean RSA, exposed functional     = {T.rsa_f.mean():.4f}")
    print(f"  mean RSA, exposed non-functional = {T.rsa_n.mean():.4f}")
    dm, dlo, dhi = L.boot_mean((T.rsa_f - T.rsa_n).dropna().to_numpy())
    print(f"  paired difference = {dm:+.4f} [{dlo:+.4f}, {dhi:+.4f}]")

    print("\n  RSA-stratified pooled P(hydrophobic), functional vs not:")
    bands = [(0.25, 0.35), (0.35, 0.50), (0.50, 0.70), (0.70, 10.0)]
    strat = []
    for lo_, hi_ in bands:
        A = B = C = D = 0
        for r in recs:
            h = np.isin(r["names"], list(L.HYD9))
            m = (r["rsa"] >= lo_) & (r["rsa"] < hi_)
            f = r["lig"] | r["iface"]
            A += int((h & m & f).sum()); B += int((~h & m & f).sum())
            C += int((h & m & ~f).sum()); D += int((~h & m & ~f).sum())
        orb = (A * D) / max(B * C, 1)
        strat.append(dict(band=f"{lo_:.2f}-{hi_:.2f}", a=A, b=B, c=C, d=D,
                          p_func=A / max(A + B, 1), p_non=C / max(C + D, 1),
                          odds_ratio=orb))
        print(f"    RSA {lo_:.2f}-{hi_:.2f}: P(hyd|func) {A/max(A+B,1):.4f} "
              f"(n={A+B:5d})  P(hyd|non) {C/max(C+D,1):.4f} (n={C+D:5d})  "
              f"OR {orb:.3f}")
    SB = pd.DataFrame(strat)
    # Mantel-Haenszel across RSA strata = the burial-adjusted OR
    n = SB.a + SB.b + SB.c + SB.d
    mh_adj = float((SB.a * SB.d / n).sum() / (SB.b * SB.c / n).sum())
    crude_pool = None
    A = int(T.a.sum()); B = int(T.b.sum()); C = int(T.c.sum()); D = int(T.d.sum())
    crude_pool = (A * D) / (B * C)
    print(f"\n  CRUDE pooled OR (all exposed residues)      = {crude_pool:.3f}")
    print(f"  RSA-ADJUSTED Mantel-Haenszel OR over strata = {mh_adj:.3f}")
    print(f"  -> {100*(1-(mh_adj-1)/(crude_pool-1)):.0f}% of the excess odds "
          f"is explained by the RSA difference between the two groups")

    # protein-level bootstrap of the stratified OR, on precomputed cells
    cells = np.zeros((len(recs), len(bands), 4))
    for pi, r in enumerate(recs):
        h = np.isin(r["names"], list(L.HYD9))
        f = r["lig"] | r["iface"]
        for bi, (lo_, hi_) in enumerate(bands):
            m = (r["rsa"] >= lo_) & (r["rsa"] < hi_)
            cells[pi, bi] = [(h & m & f).sum(), (~h & m & f).sum(),
                             (h & m & ~f).sum(), (~h & m & ~f).sum()]
    rg = np.random.default_rng(11)
    bs = []
    for _ in range(4000):
        S = cells[rg.integers(0, len(recs), len(recs))].sum(0)   # (bands, 4)
        tot = S.sum(1)
        ok = tot > 0
        num = (S[ok, 0] * S[ok, 3] / tot[ok]).sum()
        den = (S[ok, 1] * S[ok, 2] / tot[ok]).sum()
        bs.append(num / max(den, 1e-12))
    print(f"  stratified OR bootstrap CI = [{np.percentile(bs,2.5):.3f}, "
          f"{np.percentile(bs,97.5):.3f}]")
    # and the CRUDE pooled OR on the same bootstrap, for a paired comparison
    rg = np.random.default_rng(11)
    bc = []
    for _ in range(4000):
        S = cells[rg.integers(0, len(recs), len(recs))].sum(0).sum(0)
        bc.append((S[0] * S[3]) / max(S[1] * S[2], 1e-12))
    print(f"  crude      OR bootstrap CI = [{np.percentile(bc,2.5):.3f}, "
          f"{np.percentile(bc,97.5):.3f}]  (same draws)")
    rat = np.array(bs) / np.array(bc)
    print(f"  stratified/crude ratio      = {np.mean(rat):.3f} "
          f"[{np.percentile(rat,2.5):.3f}, {np.percentile(rat,97.5):.3f}]")

    pd.DataFrame(out).to_parquet(RES / "a6_functional_or.parquet", index=False)
    SB.to_parquet(RES / "a6_functional_strata.parquet", index=False)
    print(f"\nwrote results/a6_functional_*.parquet")


if __name__ == "__main__" and "--patches" not in sys.argv:
    main()


# ------------------------------------------------------------------------
# Appended second stage (run with --patches): the patch-size claim.
#
# Section 4 reports "mean size, functional 5.88 vs non-functional 3.99" and
# uses it to justify >= 6 as the functional patch size. But a patch is called
# functional if ANY of its residues touches an annotation, so a larger patch
# has more chances to be called functional. The size difference may be
# INDUCED BY THE DEFINITION -- the same failure mode as the retracted
# rho = 0.821. Control: keep every patch and every protein's annotation RATE,
# but randomise WHICH exposed residues are annotated. Under the null the size
# difference must vanish; whatever the null produces is the induced part.
# ------------------------------------------------------------------------
def patch_function_audit():
    import numpy as np
    import pandas as pd
    recs = []
    files = sorted(RAW.glob("*.pdb"))
    for p in files:
        try:
            st = read_raw(p)
        except Exception:
            continue
        if st is None or not 40 <= len(st["names"]) <= 320:
            continue
        _, rsa = L.rsa_of(st)
        lig, iface = annotate(st)
        recs.append(dict(tag=st["tag"], names=st["names"], rsa=rsa,
                         cb=L.cb_points(st), func=lig | iface))
    print(f"{len(recs)} entries")

    def summarise(func_of):
        tot = fun = 0
        sf, sn = [], []
        for r in recs:
            h = np.isin(r["names"], list(L.HYD9))
            sel = h & (r["rsa"] >= EXPOSED)
            f = func_of(r)
            idx = np.flatnonzero(sel)
            if idx.size == 0:
                continue
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import connected_components
            P = r["cb"][idx]
            A = np.linalg.norm(P[:, None] - P[None], axis=-1) <= LINK
            n, lab = connected_components(csr_matrix(A), directed=False)
            for k in range(n):
                comp = idx[lab == k]
                if comp.size < 3:
                    continue
                tot += 1
                if f[comp].any():
                    fun += 1; sf.append(comp.size)
                else:
                    sn.append(comp.size)
        return tot, fun, float(np.mean(sf)) if sf else np.nan, \
            float(np.mean(sn)) if sn else np.nan

    t, f, mf, mn = summarise(lambda r: r["func"])
    print(f"\nOBSERVED: {t} patches >= 3; {f} touch an annotation "
          f"({100*f/max(t,1):.1f}%); mean size functional {mf:.2f} vs "
          f"non-functional {mn:.2f}; difference {mf-mn:+.2f}")

    print("\nNULL: same per-protein annotation RATE, random positions")
    nulls = []
    for s in range(30):
        rg = np.random.default_rng(s)

        def shuffled(r, rg=rg):
            out = np.zeros(len(r["func"]), bool)
            e = np.flatnonzero(r["rsa"] >= EXPOSED)
            k = int(r["func"][e].sum()) if e.size else 0
            if k:
                out[rg.choice(e, min(k, e.size), replace=False)] = True
            return out
        nulls.append(summarise(shuffled))
    N = pd.DataFrame(nulls, columns=["tot", "fun", "mf", "mn"])
    N["diff"] = N.mf - N.mn
    print(f"  share called functional: {100*N.fun.mean()/N.tot.mean():.1f}% "
          f"(observed {100*f/max(t,1):.1f}%)")
    print(f"  mean size functional {N.mf.mean():.2f} vs non-functional "
          f"{N.mn.mean():.2f}")
    print(f"  INDUCED size difference = {N['diff'].mean():+.2f} "
          f"[{N['diff'].quantile(.025):+.2f}, {N['diff'].quantile(.975):+.2f}]")
    print(f"  OBSERVED size difference = {mf-mn:+.2f}")
    frac = N['diff'].mean() / (mf - mn)
    print(f"  -> {100*frac:.0f}% of the observed size difference is induced by")
    print("     'a bigger patch has more chances to touch an annotation'")
    N.to_parquet(RES / "a6_patch_function_null.parquet", index=False)
    pd.DataFrame([dict(tot=t, fun=f, mf=mf, mn=mn)]).to_parquet(
        RES / "a6_patch_function_obs.parquet", index=False)


if __name__ == "__main__" and "--patches" in sys.argv:
    patch_function_audit()
