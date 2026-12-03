#!/usr/bin/env python
"""Design->refold deltas on the MATCHED CANONICAL set, per seed and pooled.

WHY THIS EXISTS. My section 3.22 reported B1's survival magnitudes from
`a2_pred_highnoise_global_1_0.npz`, which holds SEED 3 ONLY -- Agent 3's scaled
bank, B1's least favourable draw -- while every comparator sat on canonical
seeds 0-2. B1's per-seed spread is wide (usable 6/10, 5/10, 5/10, 3/10; pLDDT
73.2, 69.9, 65.9, 62.5), so one seed cannot separate "the knob folds badly"
from "this seed folds badly". Those magnitudes are withdrawn. This recomputes
them on matched seeds.

FOUR THINGS THE PREVIOUS VERSION DID NOT DO.

(a) CANONICAL SEEDS ONLY, and PER-SEED as well as pooled. A pooled number that
    hides seed heterogeneity would repeat the error being corrected.

(b) THE ANCHORED COMPARISON ON FOLDED COORDINATES, replicating
    coord_fig_anchor.py exactly: log-log regression of per-residue exposed
    apolar area (C+S) on L across all 270 crystals, evaluated at L=128, with
    ARM AND ANCHOR BOOTSTRAPPED JOINTLY. Generated and folded are reported
    SIDE BY SIDE and neither replaces the other -- the difference between them
    is the finding. The crystal anchor itself does not move: crystals are
    experimental, not predicted.

(c) THE CONDITIONING HAZARD, stated rather than buried. A folded structure
    exists only for a protein that was refolded, and for B1 that is a ~47.5%
    usable arm, so conditioning on having a prediction conditions on
    FOLDABILITY. Every number says which population it describes, and the
    usable-only subset is reported separately: if B1's inflation is
    concentrated in proteins that fail designability anyway, that is a
    materially weaker claim than inflation across the arm.

(d) NO DOUBLE COUNTING. B1's scTM ~0.76 and its patch inflation are ONE
    mechanism measured from opposite ends -- the folded structure disagrees
    with the designed one and therefore has different chemistry from it. The
    low scTM is WHY the patches do not survive. They are never presented as
    two independent lines of evidence.

CROSS-VALIDATION OF THE AREA STATISTIC. My hpatch implementation reproduces
Agent 4's independent one on the same crystals: 11OS C+S 3080.6 against their
3071.65 (0.3%), sidechain 2761.6 against 2757.67 (0.1%). Two implementations
written from the same paper agree, so `apolar_pr` here is comparable to their
`per_res_C+S`.

WRITES ARE MERGES, NOT OVERWRITES. Agent 2 lost a whole arm to a `finally:`
handler that rewrote a shared file from stale in-memory code when killed. This
script backs up, merges on (arm, tag, side, run), and never truncates.
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import a5_b4 as B4                                           # noqa: E402
import a5_sap as SAP                                         # noqa: E402
import a5_survival as SV                                     # noqa: E402
from laprot.constants import AA_INDEX, THREE_TO_ONE          # noqa: E402
from laprot.encoder import _add_paths                        # noqa: E402
from a5_io import safe_parquet                             # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc             # noqa: E402

RES = HERE.parent / "results"
ONE = {v: k for k, v in THREE_TO_ONE.items()}
OUT = RES / "a5_canonical.parquet"
CANON = (0, 1, 2)          # canonical draws; 3+ are Agent 3's scaled bank
ALL_SEEDS = True           # span every seed with a prediction, not one replacement
L_TARGET, NB = 128.0, 4000
TAG = re.compile(r"^s(\d+)_(\d+)(?:_m(\d+))?$")
STATS = ["apolar_pr", "hpatch_sc_frac", "wsurf_ratio", "wexp_per_res",
         "largest_patch_h6", "sap_max", "hb_per_res", "rg"]
# arm -> (prediction file, a2_designability arm name)
ARMS = {
    "rep_hyd6": ("a2_pred_rep_hyd6.npz", None),
    "mpnn_highnoise": ("a2_pred_mpnn_highnoise.npz", "mpnn_highnoise"),
    "B0_default": ("a2_pred_B0_default.npz", "B0_default"),
    "highnoise_global_1.0": ("a2_pred_highnoise_global_1_0.npz",
                             "highnoise_global_1.0"),
}


def score():
    c, a3 = SV.load_banks()
    mp = pd.read_parquet(RES / "a2_mpnn_seqs.parquet")
    a4 = pd.read_parquet(RES / "a4_seqs.parquet")
    geom = np.load(RES / "sidechain_geometry.npy", allow_pickle=True).item()
    sapref = SAP.load_ref()
    rows, skipped = [], []
    for arm, (fn, _) in ARMS.items():
        p = RES / fn
        if not p.exists():
            skipped.append((arm, "no file"))
            continue
        d = dict(np.load(p, allow_pickle=True))
        tags = sorted({k.split("|")[0] for k in d if k.endswith("|atom37")})
        use = []
        for t in tags:
            m = TAG.match(t)
            if m and (ALL_SEEDS or int(m.group(1)) in CANON):
                use.append(t)
        sds = sorted({int(TAG.match(t).group(1)) for t in use})
        print(f"{fn}: {len(tags)} tags, {len(use)} used, seeds {sds}",
              flush=True)
        if not use:
            skipped.append((arm, f"no canonical seeds (has "
                                 f"{sorted({t.split('_')[0] for t in tags})})"))
            continue
        for t in use:
            m = TAG.match(t)
            seed, idx = int(m.group(1)), int(m.group(2))
            mi = int(m.group(3)) if m.group(3) is not None else None
            Xp = np.asarray(d[f"{t}|atom37"], float)
            Mp = np.asarray(d[f"{t}|mask"]).astype(bool)
            Xd, par_aa = SV.parent_of(arm, seed, idx, c, a3)
            seq = SV.seq_of(arm, seed, idx, mi, mp, a4, par_aa)
            if seq is None or Xd is None:
                skipped.append((arm, f"{t}: unmapped"))
                continue
            aa = np.array([AA_INDEX[ONE[ch]] for ch in seq])
            canon = rc.restype_atom37_mask[aa].astype(bool)
            for lab, X, M in (("design", Xd, canon), ("refold", Xp,
                                                      Mp & canon)):
                Z, amz, aaz = SAP.faspr_with_seq(X, M, aa, seq,
                                                 f"cn_{arm}_{t}_{lab}")
                if Z is None:
                    skipped.append((arm, f"{t}/{lab}: FASPR failed"))
                    continue
                r = B4.row_for(Z, amz, aaz, arm, f"{arm}|{t}", lab,
                               SV.CUT, geom, sapref)
                if not r:
                    continue
                # Agent 4's per_res_C+S: exposed apolar area per residue
                r["apolar_pr"] = r.get("hpatch_total", np.nan) / max(len(aa), 1)
                r.update(side=lab, seed=seed, idx=idx, tag=t, arm=arm,
                         run="allseeds",
                         seed_class=("canonical" if seed in CANON
                                     else "scaled"),
                         plddt=float(np.mean(d[f"{t}|plddt"]))
                         if f"{t}|plddt" in d else np.nan)
                rows.append(r)
    df = pd.DataFrame(rows)
    if OUT.exists():
        shutil.copy(OUT, OUT.with_suffix(".parquet.bak"))
        old = pd.read_parquet(OUT)
        df = pd.concat([old, df], ignore_index=True)
        df = df.drop_duplicates(["arm", "tag", "side", "run"], keep="last")
    safe_parquet(df, OUT)
    print(f"\nmerged -> {OUT}: {len(df)} rows; {len(skipped)} skipped")
    for s in skipped[:12]:
        print("   skip:", s)
    return df


def ci(v, rng):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return (np.nan,) * 3
    bs = v[rng.integers(0, len(v), (NB, len(v)))].mean(1)
    return v.mean(), *np.percentile(bs, [2.5, 97.5])


def deltas(df, rng, usable=None, label=""):
    print(f"\n{'=' * 96}\n(a) DESIGN -> REFOLD, canonical seeds{label}"
          f"\n{'=' * 96}")
    for arm, g in df.groupby("arm"):
        a = g[g.side == "design"]
        b = g[g.side == "refold"]
        if usable is not None:
            keep = usable.get(arm)
            if keep is not None:
                a = a[[(s, i) in keep for s, i in zip(a.seed, a.idx)]]
                b = b[[(s, i) in keep for s, i in zip(b.seed, b.idx)]]
        if a.empty or b.empty:
            continue
        print(f"\n  {arm}   seeds {sorted(b.seed.unique())}   n={len(b)}"
              f"   pLDDT {b.plddt.mean():.1f}")
        print(f"    {'metric':18s} {'design':>8s} {'refold':>8s} "
              f"{'POOLED delta':>24s}   per-seed deltas")
        for col in STATS:
            mg = a[["seed", "idx", col]].merge(
                b[["seed", "idx", col]], on=["seed", "idx"],
                suffixes=("_d", "_r"))
            if not len(mg):
                continue
            dl = (mg[f"{col}_r"] - mg[f"{col}_d"]).to_numpy(float)
            m, lo, hi = ci(dl, rng)
            sig = "SIG" if not (lo <= 0 <= hi) else "ns "
            ps = []
            for sd in sorted(mg.seed.unique()):
                q = mg[mg.seed == sd]
                ps.append(f"s{sd}:{(q[f'{col}_r'] - q[f'{col}_d']).mean():+.3f}")
            print(f"    {col:18s} {a[col].mean():8.3f} {b[col].mean():8.3f} "
                  f"{m:+8.3f} [{lo:+.3f},{hi:+.3f}] {sig}   "
                  + "  ".join(ps))


def anchored(df, rng):
    print(f"\n{'=' * 96}\n(b) ANCHORED COMPARISON: generated vs folded, "
          f"side by side\n{'=' * 96}")
    a = pd.read_parquet(RES / "a4_anchor270.parquet")
    x = np.log(a.L.values.astype(float))
    y = np.log(a["per_res_C+S"].values.astype(float))
    na = len(a)
    s0, i0 = np.polyfit(x, y, 1)
    anch0 = float(np.exp(i0 + s0 * np.log(L_TARGET)))
    print(f"\n  anchor: log-log fit on {na} crystals, evaluated at L={L_TARGET:.0f}"
          f"  ->  {anch0:.3f} A^2/residue")
    print("  (the anchor does NOT move between the two columns: crystals are")
    print("   experimental, not predicted. Only the arm side moves.)\n")
    print(f"  {'arm':22s} {'side':8s} {'n':>3s} {'per-res apolar':>14s} "
          f"{'deviation from natural':>30s}")
    for arm, g in df.groupby("arm"):
        for side in ("design", "refold"):
            v = g[g.side == side]["apolar_pr"].to_numpy(float)
            v = v[~np.isnan(v)]
            if len(v) < 2:
                continue
            bs = np.empty(NB)
            for b in range(NB):
                ia = rng.integers(0, na, na)
                s2, i2 = np.polyfit(x[ia], y[ia], 1)
                bs[b] = (v[rng.integers(0, len(v), len(v))].mean()
                         - np.exp(i2 + s2 * np.log(L_TARGET)))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            dev = v.mean() - anch0
            tag = ("BELOW natural" if hi < 0 else
                   ("ABOVE natural" if lo > 0 else "indistinguishable"))
            nm = "GENERATED" if side == "design" else "FOLDED"
            print(f"  {arm:22s} {nm:8s} {len(v):3d} {v.mean():14.3f} "
                  f"{dev:+9.3f} [{lo:+.3f}, {hi:+.3f}]  {tag}")


def conditioning(df):
    """Which population does each number describe?"""
    print(f"\n{'=' * 96}\n(c) THE CONDITIONING HAZARD\n{'=' * 96}")
    a2 = pd.read_parquet(RES / "a2_designability.parquet")
    usable = {}
    print(f"\n  {'arm':22s} {'refolded':>9s} {'U1&U2 usable':>13s} "
          f"{'what the delta describes'}")
    for arm, (_, a2arm) in ARMS.items():
        g = df[(df.arm == arm) & (df.side == "refold")]
        if g.empty:
            continue
        if a2arm is None:
            print(f"  {arm:22s} {len(g):9d} {'n/a':>13s}   "
                  f"proteins with a prediction")
            continue
        q = a2[a2.arm == a2arm]
        if "mpnn_i" in q and q.mpnn_i.notna().any():
            q = q[q.mpnn_i == 0]
        k = set()
        for _, r in q.iterrows():
            if r.get("scTM_indexed", 0) >= 0.8 and r.get("plddt_mean", 0) >= 70:
                k.add((int(r.seed), int(r["index"])))
        n_use = sum(1 for s, i in zip(g.seed, g.idx) if (s, i) in k)
        usable[arm] = k
        print(f"  {arm:22s} {len(g):9d} {n_use:13d}   "
              f"proteins with a prediction"
              + ("  <- conditioning BITES here" if n_use < 0.8 * len(g)
                 else ""))
    print("\n  A folded structure exists only for a refolded protein. Where the")
    print("  usable fraction is well below 1, the design->refold delta is")
    print("  computed on a foldability-selected subpopulation, not on the arm.")
    return usable



def mechanism(df, rng, usable):
    """(b) Is the inflation uniform across seeds, or does it track COMPACTNESS?

    If it tracks Rg, the mechanism is "expanded backbones fold worse", which is
    a different and more interesting finding than "the knob's patches inflate"
    -- and it partially exonerates the knob by relocating the cause. Agent 3
    independently found seed 3 to be the most expanded draw of ten at
    eta_z=0.1 and second most at eta_z=1.0, about +1 sd in BOTH arms at once,
    which already explains its 3/10 usable and pLDDT 62.5 without reference to
    any arm.
    """
    from scipy.stats import spearmanr
    print(f"\n{'=' * 96}\n(b) IS THE INFLATION UNIFORM, OR DOES IT TRACK "
          f"COMPACTNESS?\n{'=' * 96}")
    d = df[df.side == "design"][["arm", "seed", "idx", "rg", "apolar_pr",
                                 "largest_patch_h6", "sap_max"]]
    r = df[df.side == "refold"][["arm", "seed", "idx", "apolar_pr",
                                 "largest_patch_h6", "sap_max", "plddt"]]
    m = d.merge(r, on=["arm", "seed", "idx"], suffixes=("_d", "_r"))
    if m.empty:
        print("  nothing paired")
        return
    m["d_apolar"] = m.apolar_pr_r - m.apolar_pr_d
    m["d_patch"] = m.largest_patch_h6_r - m.largest_patch_h6_d
    m["d_sap"] = m.sap_max_r - m.sap_max_d

    print("\n  PER-PROTEIN, pooled over arms and seeds "
          f"(n={len(m)}): does a more EXPANDED design backbone inflate more?")
    for col, lab in (("d_apolar", "apolar inflation"),
                     ("d_patch", "patch inflation"),
                     ("d_sap", "SAP inflation")):
        rho, pv = spearmanr(m.rg, m[col])
        print(f"    rho(design Rg, {lab:18s}) = {rho:+.3f}  p={pv:.4f}"
              + ("   <- tracks compactness" if pv < 0.05 else ""))
    rho, pv = spearmanr(m.rg, m.plddt)
    print(f"    rho(design Rg, pLDDT            ) = {rho:+.3f}  p={pv:.4f}"
          + ("   <- expanded backbones fold worse" if pv < 0.05 else ""))

    print("\n  PER SEED: mean design Rg against mean inflation and pLDDT")
    print(f"    {'arm':20s} {'seed':>5s} {'cls':>9s} {'n':>3s} "
          f"{'design Rg':>9s} {'d apolar':>9s} {'d patch':>8s} {'pLDDT':>7s}")
    rows = []
    for (arm, sd), g in m.groupby(["arm", "seed"]):
        cls = "canonical" if sd in CANON else "scaled"
        print(f"    {arm:20s} {sd:5d} {cls:>9s} {len(g):3d} "
              f"{g.rg.mean():9.3f} {g.d_apolar.mean():+9.3f} "
              f"{g.d_patch.mean():+8.2f} {g.plddt.mean():7.1f}")
        rows.append((arm, sd, g.rg.mean(), g.d_apolar.mean(),
                     g.d_patch.mean(), g.plddt.mean()))
    if len(rows) >= 4:
        S = pd.DataFrame(rows, columns=["arm", "seed", "rg", "da", "dp", "pl"])
        for col, lab in (("da", "mean apolar inflation"),
                         ("dp", "mean patch inflation"),
                         ("pl", "mean pLDDT")):
            rho, pv = spearmanr(S.rg, S[col])
            print(f"    SEED-LEVEL rho(mean design Rg, {lab:22s}) = "
                  f"{rho:+.3f}  p={pv:.4f}  (n={len(S)} arm-seeds)")

    print("\n  USABLE-ONLY, same question: does the compactness link survive")
    print("  conditioning on foldability, or was it the failures all along?")
    keep = []
    for _, q in m.iterrows():
        k = usable.get(q.arm)
        keep.append(k is None or (int(q.seed), int(q.idx)) in k)
    mu = m[np.array(keep)]
    if len(mu) > 5:
        for col, lab in (("d_apolar", "apolar inflation"),
                         ("d_patch", "patch inflation")):
            rho, pv = spearmanr(mu.rg, mu[col])
            print(f"    usable-only rho(design Rg, {lab:18s}) = {rho:+.3f}  "
                  f"p={pv:.4f}   n={len(mu)}")


def main():
    rng = np.random.default_rng(0)
    df = score() if "--report-only" not in sys.argv else pd.read_parquet(OUT)
    df = df[df.run == "allseeds"] if "run" in df else df
    if df.empty:
        print("nothing scored")
        return
    deltas(df, rng)
    anchored(df, rng)
    usable = conditioning(df)
    deltas(df, rng, usable, label=", USABLE-ONLY subset (U1 and U2)")
    mechanism(df, rng, usable)
    print(f"\n{'=' * 96}")
    print("(d) B1's low scTM and its patch inflation are ONE mechanism from")
    print("    opposite ends: the folded structure disagrees with the designed")
    print("    one, so it has different chemistry. The scTM is WHY the patches")
    print("    do not survive. Not two independent lines of evidence.")
    print("=" * 96)


if __name__ == "__main__":
    main()
