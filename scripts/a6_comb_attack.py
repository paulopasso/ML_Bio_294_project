#!/usr/bin/env python
"""AGENT 6: attack the MPNN-on-high-noise ("combination") positive result.

Four lines of attack, each with its own control:

A  JOIN VERIFICATION. `coord_joint_yield.py` joins a5_b4.parquet to
   a2_designability.parquet BY ORDER. Sequence redesign and FASPR packing
   leave the backbone untouched, so the correctly matched pair must share
   backbone geometry exactly. Test the permutation, not the assumption.
   mpnn_i labels cannot be checked that way (same backbone, two sequences),
   so they are checked against `identity_to_ld1`, which both files carry.

B  CLUSTERED STATISTICS. Two MPNN sequences per backbone are not two
   proteins. Amendment 9c's bug made CIs 1.6-1.8x too narrow this way.

C  IS THE IDENTITY-FREE PATCH GAIN PLACEMENT OR COMPOSITION?
   `a5_b4.py:205` is `sel_free = hyd & (nb <= nbr_cut)`: the BURIAL term is
   identity-free, the SELECTION term reads the sequence. So the metric is
   immune to repacking (verified: refiner none and faspr give bit-identical
   largest_patch_free) but NOT to relabelling -- and MPNN relabels 62% of
   residues here. The control is a within-protein sequence permutation:
   it holds composition and backbone exactly fixed and destroys only the
   correspondence between the two, so observed-minus-null is the placement
   signal and nothing else. Run per arm, so each arm is compared against
   its own parents' geometry -- which also answers the unpaired-parent
   objection without needing the parents to be comparable.

D  U3 APPLIED. The quoted yield is U1,U2,U4,U5 without U3.

    .venv/bin/python scripts/a6_comb_attack.py
"""
from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
warnings.filterwarnings("ignore")

import a6_lib as L  # noqa: E402

RES = HERE.parent / "results"
HYD3 = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "CYS"}
HYD1 = set("AVLIMFWPC")
LINK, NBRR = 8.0, 10.0
NSH = 400
KS = tuple(range(3, 11))

# atom37 indices, named not guessed
ATOM37 = ["N", "CA", "C", "CB", "O"]
iN, iCA, iC = 0, 1, 2


def vcb(X):
    """Ideal virtual CB from N/CA/C. My own transcription of the standard
    trRosetta construction -- not a call into a5_b4."""
    n, ca, c = X[:, iN], X[:, iCA], X[:, iC]
    b, cc = ca - n, c - ca
    a = np.cross(b, cc)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * cc + ca


def prep(X):
    """Backbone-only quantities: neighbour counts and the 8 A link graph."""
    cb = vcb(X)
    d = np.linalg.norm(cb[:, None] - cb[None], axis=-1)
    np.fill_diagonal(d, 9e9)
    nb = (d < NBRR).sum(1)
    adj = d <= LINK
    np.fill_diagonal(adj, True)
    return nb, csr_matrix(adj)


def largest(adj, sel):
    """Largest single-linkage cluster among selected residues."""
    i = np.flatnonzero(sel)
    if not len(i):
        return 0
    n, lab = connected_components(adj[i][:, i], directed=False)
    return int(np.bincount(lab).max())


def allk(adj, sel):
    i = np.flatnonzero(sel)
    if not len(i):
        return {k: 0 for k in KS}, 0
    n, lab = connected_components(adj[i][:, i], directed=False)
    sz = np.bincount(lab)
    return {k: int((sz >= k).sum()) for k in KS}, int(sz.max())


def bank_backbones():
    """Parent backbones straight from the generation bank.

    correction_samples.npz is keyed `{arm}_X` / `{arm}_aa` with 10 proteins
    per array, NOT the knob_samples `coords_{tag}` layout, so knob.load_bank
    returns an empty list on it -- which silently produced zero rows until a
    recovered burial cutoff of `nb <= 1` gave it away.
    """
    out = {}
    with np.load(RES / "correction_samples.npz", allow_pickle=True) as d:
        for k in d.files:
            if not k.endswith("_X"):
                continue
            arm = k[:-2]
            X, A = d[k], d[f"{arm}_aa"]
            for i in range(len(X)):
                out[f"{arm}_{i}"] = dict(X=X[i].astype(float),
                                         aa=A[i].astype(int))
    return out


def main() -> None:
    a5 = pd.read_parquet(RES / "a5_b4.parquet")
    a2 = pd.read_parquet(RES / "a2_designability.parquet")
    sq = pd.read_parquet(RES / "a2_mpnn_seqs.parquet")

    MAP = {"comb_i0": ("mpnn_highnoise", 0), "comb_i1": ("mpnn_highnoise", 1),
           "b4_i0": ("B4_mpnn", 0), "b4_i1": ("B4_mpnn", 1),
           "b0": ("B0_default", None), "high": ("highnoise_global_1.0", None)}

    def pair(a5arm):
        a2arm, mi = MAP[a5arm]
        s = a5[a5.arm == a5arm]
        s = s[s.refiner == "faspr"] if (s.refiner == "faspr").any() else s
        q = a2[a2.arm == a2arm]
        if mi is not None:
            q = q[q.mpnn_i == mi]
        return (s.reset_index(drop=True),
                q.sort_values(["seed", "index"]).reset_index(drop=True))

    print("=" * 78)
    print("A. JOIN VERIFICATION")
    print("=" * 78)
    jrows = []
    for a in MAP:
        s, q = pair(a)
        n = min(len(s), len(q))
        X = np.c_[s.ca_mean[:n], s.ca_sd[:n]]
        Y = np.c_[q.gen_ca_ca_mean[:n], q.gen_ca_ca_sd[:n]]
        sc = X.std(0)
        D = (((X / sc)[:, None] - (Y / sc)[None]) ** 2).sum(-1) ** .5
        am = D.argmin(1)
        ok = int((am == np.arange(n)).sum())
        dm = D[np.arange(n), np.arange(n)]
        d2 = np.sort(D, 1)[:, 1]
        drg = np.abs(s.rg[:n].values - q.gen_rg_norm[:n].values).max()
        print(f"  {a:9s} byorder==nearest {ok:2d}/{n}  matched d {dm.mean():.4f}"
              f"  2nd {d2.mean():.4f}  sep {d2.mean()/max(dm.mean(),1e-9):5.1f}x"
              f"  max|rg-rg_norm| {drg:.1e}  L equal {bool((s.L[:n].values==q.L[:n].values).all())}")
        jrows.append(dict(arm=a, n=n, nearest_ok=ok, d_matched=dm.mean(),
                          d_second=d2.mean(), max_drg=drg))
    print("\n  mpnn_i label agreement (identity_to_ld1, carried by both files):")
    for base, a2arm in (("comb", "mpnn_highnoise"), ("b4", "B4_mpnn")):
        s0, q0 = pair(f"{base}_i0")
        s1, q1 = pair(f"{base}_i1")
        for nm, (u, v) in (("straight", ((s0, q0), (s1, q1))),
                           ("crossed ", ((s0, q1), (s1, q0)))):
            e = np.r_[np.abs(u[0].identity_to_ld1.values - u[1].identity_to_ld1.values),
                      np.abs(v[0].identity_to_ld1.values - v[1].identity_to_ld1.values)]
            print(f"    {a2arm:15s} {nm}  mean|d| {e.mean():.5f}  "
                  f"exact {int((e<1e-9).sum())}/{len(e)}")
    pd.DataFrame(jrows).to_parquet(RES / "a6_join_audit.parquet", index=False)

    # ----------------------------------------------------------------- B
    print("\n" + "=" * 78)
    print("B. CLUSTERED STATISTICS on the usable-design yield")
    print("=" * 78)
    SAP_LO, SAP_HI, K = 0.143, 1.433, 6
    cells = {}
    for a in MAP:
        s, q = pair(a)
        n = min(len(s), len(q))
        u = ((q.scTM_indexed[:n].values >= 0.8) & (q.plddt_mean[:n].values >= 70)
             & (s.largest_patch_free[:n].values >= K)
             & (s.sap_max[:n].values >= SAP_LO)
             & (s.sap_max[:n].values <= SAP_HI))
        cells[a] = u
        print(f"  {a:9s} usable(U1,U2,U4,U5) {int(u.sum()):2d}/{n}")

    cb = cells["comb_i0"] | cells["comb_i1"]   # per-backbone: either sequence
    bb = cells["b4_i0"] | cells["b4_i1"]
    ca_ = cells["comb_i0"] & cells["comb_i1"]
    ba = cells["b4_i0"] & cells["b4_i1"]
    print(f"\n  per-BACKBONE (the independent unit, n=30 each):")
    print(f"    comb best-of-2 {int(cb.sum())}/30   b4 best-of-2 {int(bb.sum())}/30")
    print(f"    comb both-of-2 {int(ca_.sum())}/30   b4 both-of-2 {int(ba.sum())}/30")
    for nm, (x, y) in (("best-of-2", (cb, bb)), ("both-of-2", (ca_, ba)),
                       ("mpnn_i=0", (cells["comb_i0"], cells["b4_i0"])),
                       ("mpnn_i=1", (cells["comb_i1"], cells["b4_i1"]))):
        t = [[int(x.sum()), int((~x).sum())], [int(y.sum()), int((~y).sum())]]
        orr, p = stats.fisher_exact(t)
        print(f"    {nm:10s} {int(x.sum()):2d}/30 vs {int(y.sum()):2d}/30  "
              f"Fisher OR {orr:5.2f}  p = {p:.4f}")
    # the pooled 60-vs-60 the coordinator declined to quote, and why
    pool = np.r_[cells["comb_i0"], cells["comb_i1"]]
    poolb = np.r_[cells["b4_i0"], cells["b4_i1"]]
    orp, pp = stats.fisher_exact([[int(pool.sum()), int((~pool).sum())],
                                  [int(poolb.sum()), int((~poolb).sum())]])
    print(f"\n  pooled 60v60 (NOT independent) {int(pool.sum())}/60 vs "
          f"{int(poolb.sum())}/60  p = {pp:.4f}")
    rho = np.corrcoef(cells["comb_i0"].astype(float),
                      cells["comb_i1"].astype(float))[0, 1]
    rhob = np.corrcoef(cells["b4_i0"].astype(float),
                       cells["b4_i1"].astype(float))[0, 1]
    deff = 2 / (1 + rho) if rho > -1 else np.nan
    print(f"  within-backbone correlation of usability: comb {rho:+.3f}  "
          f"b4 {rhob:+.3f}  -> design effect {1+rho:.2f}, effective n per arm "
          f"{2*30/max(1+rho,1e-9):.0f} not 60")

    # cluster bootstrap on the yield difference, resampling BACKBONES
    rng = np.random.default_rng(7)
    def cboot(xa, xb, nb=4000):
        d = []
        for _ in range(nb):
            i = rng.integers(0, 30, 30)
            d.append(xa[i].mean() - xb[i].mean())
        return np.percentile(d, [2.5, 97.5])
    for nm, (x, y) in (("best-of-2", (cb, bb)), ("mpnn_i=0", (cells["comb_i0"], cells["b4_i0"]))):
        lo, hi = cboot(x.astype(float), y.astype(float))
        print(f"  cluster-bootstrap d(yield) {nm}: "
              f"{x.mean()-y.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")

    # ----------------------------------------------------------------- C
    print("\n" + "=" * 78)
    print("C. PLACEMENT OR COMPOSITION? within-protein permutation null")
    print("=" * 78)
    bank = bank_backbones()
    # recover the burial cutoff by matching Agent 5's nbr_exposed_frac
    tags_b0 = sorted(t for t in bank
                     if re.match(r"baseline(_s\d)?_\d+$", t))
    assert len(tags_b0) == 30, f"expected 30 default parents, got {len(tags_b0)}"
    nbs = [prep(bank[t]["X"])[0] for t in tags_b0]
    want = float(a5[a5.arm == "b0"].nbr_exposed_frac.mean())
    cut = min(range(1, 60), key=lambda c: abs(
        np.mean([(n <= c).mean() for n in nbs]) - want))
    print(f"  burial cutoff recovered from nbr_exposed_frac={want:.4f}: "
          f"nb <= {cut}\n")

    ARMS = {"comb": ("mpnn_highnoise", "noise_global_1.0"),
            "b4": ("B4_mpnn", "baseline")}
    rows = []
    for arm, (a2arm, pref) in ARMS.items():
        g = sq[sq.arm == a2arm]
        for _, r in g[g.mpnn_i.isin([0, 1])].iterrows():
            tag = (f"{pref}_{int(r['index'])}" if r["seed"] == 0
                   else f"{pref}_s{int(r['seed'])}_{int(r['index'])}")
            assert tag in bank, f"no parent backbone for {tag}"
            X = bank[tag]["X"]
            nb, adj = prep(X)
            exp = nb <= cut
            for lab, seq in (("mpnn", r["seq"]), ("ld1", r["native_seq"])):
                if lab == "ld1" and r["mpnn_i"] != 0:
                    continue
                h = np.array([c in HYD1 for c in seq])
                obs = largest(adj, h & exp)
                rs = np.random.default_rng(hash((tag, lab)) % 2**31)
                null = np.array([largest(adj, h[rs.permutation(len(h))] & exp)
                                 for _ in range(NSH)])
                rows.append(dict(arm=arm, lab=lab, tag=tag, seed=int(r["seed"]),
                                 mpnn_i=int(r["mpnn_i"]), obs=obs,
                                 null=null.mean(), null_sd=null.std(),
                                 excess=obs - null.mean(),
                                 pct=float((null >= obs).mean()),
                                 hyd_frac=float(h.mean()),
                                 n_exp_hyd=int((h & exp).sum()),
                                 identity=float(r["identity_to_ld1"])))
        print(f"  {arm}: {sum(1 for x in rows if x['arm']==arm)} rows", flush=True)

    # naturals, for the same null
    for ref, src in (("crystal", "data/crystal"), ("afdb", "data/structures")):
        # a5_b4.parquet renames naturals to synthetic tags (crystal_s0_0),
        # so real filenames cannot be recovered from it. Use my own
        # calibration population instead -- 90 of each, not 30.
        nt = pd.read_parquet(RES / "a6_u3_natural.parquet")
        tg = sorted(nt[nt.arm == ("crystal" if ref == "crystal"
                                  else "afdb")].tag)
        for t in tg:
            p = Path(src) / f"{t}.pdb"
            if not p.exists():
                continue
            st = L.read_pdb(p)
            if st is None:
                continue
            Xb = np.stack([[st["atoms"][i].get(a, [np.nan] * 3)
                            for a in ("N", "CA", "C")]
                           for i in range(len(st["atoms"]))])
            # Deposited structures have residues missing backbone atoms;
            # dropping the whole protein on the first one (my first version)
            # silently removed every natural from the comparison. Keep the
            # residues with a complete N/CA/C instead.
            keep = np.isfinite(Xb).all(axis=(1, 2))
            if keep.sum() < 40:
                continue
            Xb = Xb[keep]
            nb, adj = prep(Xb)
            exp = nb <= cut
            h = np.array([n in HYD3 for n in st["names"]])[keep]
            obs = largest(adj, h & exp)
            rs = np.random.default_rng(hash(t) % 2**31)
            null = np.array([largest(adj, h[rs.permutation(len(h))] & exp)
                             for _ in range(NSH)])
            rows.append(dict(arm=ref, lab="native", tag=t, seed=-1, mpnn_i=-1,
                             obs=obs, null=null.mean(), null_sd=null.std(),
                             excess=obs - null.mean(),
                             pct=float((null >= obs).mean()),
                             hyd_frac=float(h.mean()),
                             n_exp_hyd=int((h & exp).sum()), identity=np.nan))
        print(f"  {ref}: done", flush=True)

    P = pd.DataFrame(rows)
    P.to_parquet(RES / "a6_comb_placement.parquet", index=False)

    print(f"\n  {'arm/label':18s} {'n':>3s} {'hyd_frac':>9s} {'obs':>7s} "
          f"{'null':>7s} {'excess':>8s} {'excess CI':>18s} {'identity':>9s}")
    def pb(v, g, nb=4000):
        r = np.random.default_rng(3)
        u = np.unique(g)
        idx = {k: np.flatnonzero(g == k) for k in u}
        out = []
        for _ in range(nb):
            pick = r.choice(u, len(u), replace=True)
            out.append(np.concatenate([v[idx[k]] for k in pick]).mean())
        return np.percentile(out, [2.5, 97.5])
    for key, g in P.groupby(["arm", "lab"]):
        lo, hi = pb(g.excess.values, g.tag.values)
        print(f"  {key[0]+'/'+key[1]:18s} {len(g):3d} {g.hyd_frac.mean():9.4f} "
              f"{g.obs.mean():7.3f} {g.null.mean():7.3f} {g.excess.mean():+8.3f} "
              f"[{lo:+.3f}, {hi:+.3f}]".rjust(0) +
              f" {g.identity.mean():9.4f}")

    # the decisive contrast: comb's placement excess vs b4's
    ce = P[(P.arm == "comb") & (P.lab == "mpnn")]
    be = P[(P.arm == "b4") & (P.lab == "mpnn")]
    cl = P[(P.arm == "comb") & (P.lab == "ld1")]
    bl = P[(P.arm == "b4") & (P.lab == "ld1")]
    print(f"\n  raw obs gain comb-b4           {ce.obs.mean()-be.obs.mean():+.3f}")
    print(f"  composition-matched (excess)   {ce.excess.mean()-be.excess.mean():+.3f}")
    print(f"  null-only (composition x bb)   {ce.null.mean()-be.null.mean():+.3f}"
          f"   = {100*(ce.null.mean()-be.null.mean())/max(ce.obs.mean()-be.obs.mean(),1e-9):.0f}%"
          f" of the raw gain")
    print(f"  parents alone (LD1 seq):  high {cl.obs.mean():.3f} vs default "
          f"{bl.obs.mean():.3f}  (d {cl.obs.mean()-bl.obs.mean():+.3f})")
    print(f"  MPNN over LD1 on SAME parents: comb {ce.obs.mean()-cl.obs.mean():+.3f}"
          f"   b4 {be.obs.mean()-bl.obs.mean():+.3f}")

    print("\n  --- k-sweep on the identity-free patch (independent recompute) ---")
    print(f"  {'arm':10s} " + " ".join(f"k{k:<4d}" for k in KS))
    ks_rows = []
    for key, g in P.groupby(["arm", "lab"]):
        r = {f"k{k}": float((g.obs >= k).sum()) for k in KS}
        ks_rows.append(dict(arm=f"{key[0]}/{key[1]}", n=len(g), **r))
        print(f"  {key[0]+'/'+key[1]:10s} " +
              " ".join(f"{int((g.obs>=k).sum()):<5d}" for k in KS))
    pd.DataFrame(ks_rows).to_parquet(RES / "a6_comb_ksweep.parquet", index=False)

    print("\n  per-k comb-vs-b4 test (per-backbone best-of-2, n=30, McNemar-free"
          " unpaired Fisher since parents differ):")
    for k in KS:
        c = np.array([max(g.obs) for _, g in ce.groupby("tag")]) >= k
        b = np.array([max(g.obs) for _, g in be.groupby("tag")]) >= k
        orr, p = stats.fisher_exact([[int(c.sum()), int((~c).sum())],
                                     [int(b.sum()), int((~b).sum())]])
        print(f"    k={k:2d}  comb {int(c.sum()):2d}/{len(c)}  b4 "
              f"{int(b.sum()):2d}/{len(b)}   p = {p:.4f}"
              f"{'  *' if p < 0.05/len(KS) else ''}")

    # ----------------------------------------------------------------- D
    print("\n" + "=" * 78)
    print("D. U3 APPLIED to the yield")
    print("=" * 78)
    bd = json.loads((RES / "a6_u3_bounds.json").read_text())
    for which in ("u3_as_specified", "u3_joint_calibrated"):
        B = bd[which]
        col = {"ca_mean_nb": "ca_mean", "ca_sd_nb": "ca_sd",
               "clash_nosg": "clash", "clash30": "clash30",
               "rg_norm": "rg", "cn_mean_nb": "cn_mean"}
        print(f"\n  --- {which} ---")
        print(f"  {'arm':9s} {'U3':>7s} {'usable 1245':>12s} {'usable ALL':>11s}"
              f"  binding U3 terms")
        for a in MAP:
            s, q = pair(a)
            n = min(len(s), len(q))
            s = s[:n]
            bad = pd.Series(False, index=s.index)
            why = []
            for m, c in col.items():
                lo, hi = B[m]["lo"], B[m]["hi"]
                v = s[c]
                f = v.isna() | ((v < lo) if B[m]["sided"] == "both" else False) \
                    | (v > hi)
                if f.any():
                    why.append(f"{m} {100*f.mean():.0f}%")
                bad = bad | f
            u3 = ~bad
            tot = cells[a] & u3.values
            print(f"  {a:9s} {u3.mean():7.3f} {int(cells[a].sum()):8d}/{n} "
                  f"{int(tot.sum()):8d}/{n}  {', '.join(why) if why else '-'}")
    print("\nwrote results/a6_comb_placement.parquet, a6_comb_ksweep.parquet, "
          "a6_join_audit.parquet")


if __name__ == "__main__":
    main()
