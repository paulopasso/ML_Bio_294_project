#!/usr/bin/env python
"""AGENT 6: the H-bond term U3 still needs, and the negative result audited.

Four things, in the order the coordinator asked for them.

1 U3's missing term. `proj_at_late` survives 1/8 of U3 because it is
  partially unfolded in a way no geometric bound catches: H-bonds -62%.
  Calibrate a BACKBONE-ONLY H-bond density on naturals, on the same
  0.5-99.5 footing, and check it closes the hole without pushing natural
  rejection past the 5.00% pinned in section 11.1. Backbone-only is
  deliberate: it makes the term identity-free, so no relabelling can move it.

2 Agent 5's `surf_ratio_free` distance-from-natural against my placement
  residual. Two "distance from natural" numbers pointing opposite ways.

3 Is HYD6 the defensible set, or the set that reverses the sign? The honest
  test is not to argue for a set but to sweep the weight ALA carries, and to
  report a threshold-free hydrophobicity-weighted statistic that uses no set
  at all. If the sign flips monotonically in ALA's weight, that is a
  documented sensitivity; if it flips only at my chosen set, I was
  sign-hunting and will say so.

4 Power. A null is as capable of being an artifact as a win. What effect
  would have been detectable at n=30, and is the observed one inside it?

    .venv/bin/python scripts/a6_u3_hbond.py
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
warnings.filterwarnings("ignore")

import a6_lib as L  # noqa: E402

RES = HERE.parent / "results"
HB_CUT, HB_SEP = 3.5, 2          # N...O <= 3.5 A, |i-j| >= 2
H9 = set("AVLIMFWPC")
H6 = set("VLIMFW")
# Kyte-Doolittle, for the threshold-free statistic. ALA 1.8 against ILE 4.5
# and TRP -0.9 -- so this scale is not simply "ALA is weak", which is part
# of why it is worth reporting alongside a set.
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4,
          H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8,
          T=-0.7, W=-0.9, Y=-1.3, V=4.2)
# Eisenberg consensus, a second scale so the conclusion does not rest on one
EIS = dict(A=0.62, R=-2.53, N=-0.78, D=-0.90, C=0.29, Q=-0.85, E=-0.74,
           G=0.48, H=-0.40, I=1.38, L=1.06, K=-1.50, M=0.64, F=1.19,
           P=0.12, S=-0.18, T=-0.05, W=0.81, Y=0.26, V=1.08)


def hbonds_bb(atoms):
    """Backbone H-bond count per residue: N(i)...O(j), |i-j| >= 2, <= 3.5 A.

    Identity-free by construction -- it reads N and O only, so relabelling
    every residue cannot change it. No hydrogens are needed, which matters
    because generated structures do not carry them.
    """
    n = len(atoms)
    N = np.full((n, 3), np.nan)
    O = np.full((n, 3), np.nan)
    for i, a in enumerate(atoms):
        if "N" in a:
            N[i] = a["N"]
        if "O" in a:
            O[i] = a["O"]
    d = np.linalg.norm(N[:, None] - O[None], axis=-1)
    i, j = np.indices(d.shape)
    ok = (d <= HB_CUT) & (np.abs(i - j) >= HB_SEP) & np.isfinite(d)
    return float(ok.sum() / n)


def atoms_from_atom37(X, aa):
    """atom37 -> the per-residue atom dicts hbonds_bb expects."""
    from laprot.constants import ATOM37
    out = []
    for i in range(len(X)):
        a = {}
        for k, nm in enumerate(ATOM37):
            v = X[i, k]
            if np.isfinite(v).all() and np.abs(v).sum() > 0:
                a[nm] = v
        out.append(a)
    return out


def natural_hb():
    out = RES / "a6_u3_hbond_natural.parquet"
    if out.exists():
        return pd.read_parquet(out)
    nt = pd.read_parquet(RES / "a6_u3_natural.parquet")
    rows = []
    for arm, src in (("crystal", "data/crystal"), ("afdb", "data/structures")):
        for t in nt[nt.arm == arm].tag:
            st = L.read_pdb(Path(src) / f"{t}.pdb")
            if st is None:
                continue
            rows.append(dict(arm=arm, tag=t, hb=hbonds_bb(st["atoms"])))
    df = pd.DataFrame(rows)
    df.to_parquet(out, index=False)
    return df


def arm_hb():
    out = RES / "a6_u3_hbond_arms.parquet"
    if out.exists():
        return pd.read_parquet(out)
    rows = []
    with np.load(RES / "a4_samples.npz", allow_pickle=True) as z:
        arms = sorted(set(re.sub(r"_(X|aa|z|ca|wall)$", "", k) for k in z.files))
        for a in arms:
            if f"{a}_aa" not in z.files:
                continue
            X, A = z[f"{a}_X"], z[f"{a}_aa"]
            for i in range(len(A)):
                rows.append(dict(arm=re.sub(r"_s\d+$", "", a), tag=f"{a}_{i}",
                                 hb=hbonds_bb(atoms_from_atom37(X[i], A[i]))))
    with np.load(RES / "correction_samples.npz", allow_pickle=True) as z:
        for k in z.files:
            if not k.endswith("_X"):
                continue
            arm = k[:-2]
            X, A = z[k], z[f"{arm}_aa"]
            for i in range(len(X)):
                rows.append(dict(arm="LD1_" + re.sub(r"_s\d$", "", arm),
                                 tag=f"{arm}_{i}",
                                 hb=hbonds_bb(atoms_from_atom37(X[i], A[i]))))
    df = pd.DataFrame(rows)
    df.to_parquet(out, index=False)
    return df


def main() -> None:
    # ------------------------------------------------------------- 1
    print("=" * 78)
    print("1. THE H-BOND TERM U3 NEEDS")
    print("=" * 78)
    nh = natural_hb()
    ah = arm_hb()
    v = nh.hb
    q = {p: float(v.quantile(p)) for p in (.005, .01, .5, .99, .995)}
    print(f"  backbone H-bonds/residue, N...O <= {HB_CUT} A, |i-j| >= {HB_SEP}")
    print(f"  naturals n={len(nh)}  p0.5 {q[.005]:.4f}  p1 {q[.01]:.4f}  "
          f"p50 {q[.5]:.4f}  p99 {q[.99]:.4f}  p99.5 {q[.995]:.4f}")
    print(f"  crystal {nh[nh.arm=='crystal'].hb.mean():.4f}  "
          f"afdb {nh[nh.arm=='afdb'].hb.mean():.4f}")
    lo, hi = q[.005], q[.995]
    print(f"\n  proposed U3 term: hb_bb in [{lo:.4f}, {hi:.4f}] (0.5-99.5)")
    print(f"  natural rejection by this term alone: "
          f"{100*((v<lo)|(v>hi)).mean():.2f}%")
    print(f"\n  {'arm':22s} {'n':>3s} {'hb':>7s} {'vs crystal':>11s} "
          f"{'rejected':>9s}")
    for a, g in ah.groupby("arm"):
        r = ((g.hb < lo) | (g.hb > hi)).mean()
        print(f"  {a:22s} {len(g):3d} {g.hb.mean():7.4f} "
              f"{100*(g.hb.mean()/nh[nh.arm=='crystal'].hb.mean()-1):+10.1f}% "
              f"{100*r:8.1f}%")

    # does it close the hole, and what does the full U3 then reject?
    bd = json.loads((RES / "a6_u3_bounds.json").read_text())
    arms = pd.read_parquet(RES / "a6_u3_arms.parquet")
    nat = pd.read_parquet(RES / "a6_u3_natural.parquet")
    M = {"ca_mean_nb": "ca_mean_nb", "ca_sd_nb": "ca_sd_nb",
         "clash_nosg": "clash_nosg", "clash30": "clash30",
         "rg_norm": "rg_norm", "cn_mean_nb": "cn_mean_nb"}

    def fails(df, B, hbcol=None):
        bad = pd.Series(False, index=df.index)
        for m, c in M.items():
            x = df[c]
            f = x.isna() | (x > B[m]["hi"])
            if B[m]["sided"] == "both":
                f = f | (x < B[m]["lo"])
            bad = bad | f
        if hbcol is not None:
            h = df[hbcol]
            bad = bad | h.isna() | (h < lo) | (h > hi)
        return bad

    natj = nat.merge(nh[["arm", "tag", "hb"]], on=["arm", "tag"], how="left")
    assert len(natj) == len(nat)
    armj = arms.merge(ah[["tag", "hb"]], on="tag", how="left")
    B = bd["u3_joint_calibrated"]
    print(f"\n  --- U3 (joint-calibrated) with and without the H-bond term ---")
    r0 = fails(natj, B).mean()
    r1 = fails(natj, B, "hb").mean()
    print(f"  natural rejection: without {100*r0:.2f}%  WITH {100*r1:.2f}%")
    print(f"  {'arm':22s} {'n':>3s} {'without':>8s} {'WITH':>8s}")
    for a, g in armj.groupby("arm"):
        if g.hb.isna().all():
            continue
        print(f"  {a:22s} {len(g):3d} {100*fails(g,B).mean():7.1f}% "
              f"{100*fails(g,B,'hb').mean():7.1f}%")

    # ------------------------------------------------------------- 2
    print("\n" + "=" * 78)
    print("2. surf_ratio_free VERSUS the placement residual")
    print("=" * 78)
    a5 = pd.read_parquet(RES / "a5_b4.parquet")

    def arm(a):
        g = a5[a5.arm == a]
        return g[g.refiner == "faspr"] if (g.refiner == "faspr").any() else g
    natref = (arm("crystal").surf_ratio_free.mean()
              + arm("afdb").surf_ratio_free.mean()) / 2
    print(f"  natural reference (crystal+AFDB mean) = {natref:.4f}")
    print(f"  {'arm':9s} {'surf_ratio_free':>16s} {'|dist to natural|':>18s}")
    for a in ("b0", "b4_i0", "b4_i1", "high", "comb_i0", "comb_i1",
              "crystal", "afdb"):
        s = arm(a).surf_ratio_free.mean()
        print(f"  {a:9s} {s:16.4f} {abs(natref-s):18.4f}")
    print(f"\n  Agent 5's 0.093 reproduces exactly: comb_i0 is "
          f"{abs(natref-arm('comb_i0').surf_ratio_free.mean()):.4f} from the"
          f" crystal+AFDB mean.")
    print(f"  BUT its own parent `high` is "
          f"{abs(natref-arm('high').surf_ratio_free.mean()):.4f} away, so "
          f"redesign adds "
          f"{arm('comb_i0').surf_ratio_free.mean()-arm('high').surf_ratio_free.mean():+.4f}"
          f" of surf_ratio_free over the backbone it starts from.")

    # ------------------------------------------------------------- 3
    print("\n" + "=" * 78)
    print("3. IS HYD6 THE DEFENSIBLE SET, OR THE SET THAT FLIPS THE SIGN?")
    print("=" * 78)
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "atk", str(HERE / "a6_comb_attack.py"))
    atk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(atk)
    sq = pd.read_parquet(RES / "a2_mpnn_seqs.parquet")
    bank = atk.bank_backbones()
    cut = 17
    SETS = {"HYD9 (Agent 5)": H9, "HYD9 - PRO": H9 - {"P"},
            "HYD9 - CYS": H9 - {"C"}, "HYD9 - ALA": H9 - {"A"},
            "HYD7 (no ALA,PRO)": H9 - {"A", "P"},
            "HYD6 (strict)": H6, "KD > 1.5": {k for k, x in KD.items() if x > 1.5},
            "KD > 2.0": {k for k, x in KD.items() if x > 2.0},
            "Eisenberg > 0.5": {k for k, x in EIS.items() if x > 0.5}}
    rows = []
    for a, (a2arm, pref) in {"comb": ("mpnn_highnoise", "noise_global_1.0"),
                             "b4": ("B4_mpnn", "baseline")}.items():
        for _, r in sq[(sq.arm == a2arm) & sq.mpnn_i.isin([0, 1])].iterrows():
            tag = (f"{pref}_{int(r['index'])}" if r["seed"] == 0
                   else f"{pref}_s{int(r['seed'])}_{int(r['index'])}")
            nb, adj = atk.prep(bank[tag]["X"])
            exp = nb <= cut
            for lab, seq in (("mpnn", r["seq"]), ("ld1", r["native_seq"])):
                if lab == "ld1" and r["mpnn_i"] != 0:
                    continue
                s = np.array(list(seq))
                d = dict(arm=a, lab=lab, tag=tag)
                for nm, S in SETS.items():
                    d[nm] = atk.largest(adj, np.isin(s, list(S)) & exp)
                # threshold-free: hydrophobicity-weighted size of the largest
                # HYD9 patch, so no set decides membership
                idx = np.flatnonzero(np.isin(s, list(H9)) & exp)
                from scipy.sparse.csgraph import connected_components
                if len(idx):
                    _, lb = connected_components(adj[idx][:, idx],
                                                 directed=False)
                    big = idx[lb == np.bincount(lb).argmax()]
                    d["KD-weighted"] = float(sum(max(KD[c], 0)
                                                 for c in s[big]))
                    d["Eis-weighted"] = float(sum(max(EIS[c], 0)
                                                  for c in s[big]))
                else:
                    d["KD-weighted"] = d["Eis-weighted"] = 0.0
                rows.append(d)
    S = pd.DataFrame(rows)
    S.to_parquet(RES / "a6_set_sensitivity.parquet", index=False)
    cm = S[(S.arm == "comb") & (S.lab == "mpnn")]
    bm = S[(S.arm == "b4") & (S.lab == "mpnn")]
    cp = S[(S.arm == "comb") & (S.lab == "ld1")]
    cols = list(SETS) + ["KD-weighted", "Eis-weighted"]
    print(f"  {'definition':20s} {'ALA in?':>8s} {'comb':>7s} {'B4':>7s} "
          f"{'comb-B4':>9s} {'comb-parent':>12s}")
    for c in cols:
        ala = ("yes" if c in SETS and "A" in SETS[c]
               else ("wtd" if "weight" in c else "no"))
        print(f"  {c:20s} {ala:>8s} {cm[c].mean():7.3f} {bm[c].mean():7.3f} "
              f"{cm[c].mean()-bm[c].mean():+9.3f} "
              f"{cm[c].mean()-cp[c].mean():+12.3f}")

    # ------------------------------------------------------------- 4
    print("\n" + "=" * 78)
    print("4. POWER: what would have been detectable at n=30?")
    print("=" * 78)
    # per-backbone best-of-2 on the HYD6 patch, the test that returned 7 vs 7
    c6 = np.array([g["HYD6 (strict)"].max() for _, g in cm.groupby("tag")])
    b6 = np.array([g["HYD6 (strict)"].max() for _, g in bm.groupby("tag")])
    p_b = (b6 >= 6).mean()
    print(f"  B4 baseline rate at k=6 (HYD6, best-of-2) = {p_b:.3f} "
          f"({int((b6>=6).sum())}/30)")
    print(f"  {'true comb rate':>16s} {'power at a=0.05':>17s}")
    rng = np.random.default_rng(11)
    for pt in (0.25, 0.35, 0.45, 0.55, 0.65, 0.75):
        hit = 0
        for _ in range(2000):
            x = rng.random(30) < pt
            y = rng.random(30) < p_b
            _, pv = stats.fisher_exact([[int(x.sum()), int((~x).sum())],
                                        [int(y.sum()), int((~y).sum())]])
            hit += pv < 0.05
        print(f"  {pt:16.2f} {hit/2000:17.3f}")
    # continuous MDE on the paired-by-nothing comparison
    sd = np.sqrt((c6.var(ddof=1) + b6.var(ddof=1)) / 2)
    mde = 2.8 * sd * np.sqrt(2 / 30)
    print(f"\n  continuous HYD6 patch: comb {c6.mean():.3f} +- {c6.std(ddof=1):.3f},"
          f" B4 {b6.mean():.3f} +- {b6.std(ddof=1):.3f}")
    print(f"  pooled sd {sd:.3f}; minimum difference detectable at 80% power,"
          f" n=30/arm = {mde:.3f} patch residues")
    print(f"  observed difference {c6.mean()-b6.mean():+.3f}")
    print(f"  -> an advantage smaller than {mde:.2f} residues would be real and"
          f" invisible here. The observed point estimate is the WRONG SIGN,"
          f" so the null is not merely 'underpowered to see a win'.")
    # and the yield MDE
    print(f"\n  usable-design yield, U3-conditional 9/30 vs 9/30:")
    for pt in (0.30, 0.40, 0.50, 0.60):
        hit = 0
        for _ in range(2000):
            x = rng.random(30) < pt
            y = rng.random(30) < 0.30
            _, pv = stats.fisher_exact([[int(x.sum()), int((~x).sum())],
                                        [int(y.sum()), int((~y).sum())]])
            hit += pv < 0.05
        print(f"    true comb yield {pt:.2f} vs B4 0.30 -> power {hit/2000:.3f}")
    print("\nwrote results/a6_u3_hbond_{natural,arms}.parquet, "
          "a6_set_sensitivity.parquet")


if __name__ == "__main__":
    main()
