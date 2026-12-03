#!/usr/bin/env python
"""PATCH SURVIVAL THROUGH FOLDING, and the position-specific test for rep_hyd6.

The brief's wording is the whole point: "Preserving a patch on the intended
backbone does not establish that it survives folding." Every chemistry number
in this project, mine included, is computed on the backbone the sequence was
designed FOR. scTM does not protect against a local failure -- it is CA-level
global agreement, and Agent 2's scRMSD is CA-only at 0.91 A mean, so
side-chain placement is unconstrained by anything in their table. A structure
can score scTM 0.97 and still bury every residue we counted as exposed.

HOW THIS IS READ, which is not "did the patch get bigger". Section 3.21
established that more exposed hydrophobic clustering is never better -- a
permuted sequence beats its own parent at three of four grid points -- so the
target is a SUPPRESSED level, not a maximum. Survival is therefore reported as
FIDELITY TO THE INTENDED PLACEMENT, not magnitude retained. A patch that
survives and GROWS is moving in the permuted-null direction, which is failure
dressed as success.

THE rep_hyd6 TEST IS SHARPER THAN THE GENERIC ONE. For rep_hyd6 we know WHICH
positions were protected, so the claim can be falsified at exactly the
residues that carry it. A whole-structure average over 128 positions would
dilute a complete failure at the ~13 that matter. Protected set derived as
`HYD6 & (nbr <= 17)` on the parent backbone, per a4_repair.py, and VALIDATED
against Agent 4's own `n_protected` column: 30/30 exact at cut 17 (and 0/30 at
16, 4/30 at 18, so the derivation is pinned, not fitted).

Agent 4 already noted that HYD6 retention on the DESIGN backbone is 100% by
construction and is a correctness check rather than evidence. Nothing here
relies on that. The questions asked are about the PREDICTED structure, where
nothing is guaranteed:
  1. are the protected positions still EXPOSED after folding?
  2. are they still in the same SPATIAL RELATIONSHIP to one another?
  3. are they still CLUSTERED together, and is it the same cluster?
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import a5_b4 as B4                                           # noqa: E402
import a5_sap as SAP                                         # noqa: E402
from laprot.constants import AA_INDEX, THREE_TO_ONE          # noqa: E402
from laprot.encoder import _add_paths                        # noqa: E402
from a5_io import safe_parquet                             # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc             # noqa: E402

RES = HERE.parent / "results"
ONE = {v: k for k, v in THREE_TO_ONE.items()}
HYD6 = set("VLIMFW")
CUT, LINK = 17, 8.0
TAG = re.compile(r"^s(\d+)_(\d+)(?:_m(\d+))?$")
NDRAW = 4000

# arm -> (prediction file, how to find the intended backbone, how to find seq)
ARMS = {
    "rep_hyd6": "a2_pred_rep_hyd6.npz",
    "mpnn_highnoise": "a2_pred_mpnn_highnoise.npz",
    "B0_default": "a2_pred_B0_default.npz",
    "highnoise_global_1.0": "a2_pred_highnoise_global_1_0.npz",
}


def load_banks():
    c = dict(np.load(RES / "correction_samples.npz", allow_pickle=True))
    try:
        a3 = dict(np.load(RES / "a3_samples.npz", allow_pickle=True))
    except FileNotFoundError:
        a3 = {}
    return c, a3


def parent_of(arm, seed, idx, c, a3):
    """The INTENDED backbone and LD1's own sequence there. None if unmapped."""
    suf = {0: "", 1: "_s1", 2: "_s2"}.get(seed)
    if arm in ("rep_hyd6", "mpnn_highnoise", "highnoise_global_1.0"):
        if suf is not None and f"noise_global_1.0{suf}_X" in c:
            X = c[f"noise_global_1.0{suf}_X"][idx]
            aa = np.clip(c[f"noise_global_1.0{suf}_aa"][idx], 0, 20)
            return np.asarray(X, float), aa
        k = f"bb0.1_lat1_SCALED|L128|s{seed}"
        if f"{k}|X" in a3:
            return (np.asarray(a3[f"{k}|X"][idx], float),
                    np.clip(a3[f"{k}|aa"][idx], 0, 20))
    if arm == "B0_default":
        if suf is not None and f"baseline{suf}_X" in c:
            return (np.asarray(c[f"baseline{suf}_X"][idx], float),
                    np.clip(c[f"baseline{suf}_aa"][idx], 0, 20))
        k = f"bb0.1_lat0.1_SCALED|L128|s{seed}"
        if f"{k}|X" in a3:
            return (np.asarray(a3[f"{k}|X"][idx], float),
                    np.clip(a3[f"{k}|aa"][idx], 0, 20))
    return None, None


def seq_of(arm, seed, idx, mi, mp, a4, par_aa):
    if arm == "rep_hyd6":
        q = a4[(a4.arm == "rep_hyd6") & (a4.seed == seed)
               & (a4["index"] == idx)]
        return str(q.iloc[0].seq) if len(q) else None
    if arm == "mpnn_highnoise":
        q = mp[(mp.arm == "mpnn_highnoise") & (mp.seed == seed)
               & (mp["index"] == idx) & (mp.mpnn_i == (mi or 0))]
        return str(q.iloc[0].seq) if len(q) else None
    if par_aa is None:
        return None
    return "".join(THREE_TO_ONE[B4.AA3[int(a)]] for a in par_aa)


def cluster(cb, sel, link=LINK):
    """Single-linkage components among selected positions; returns labels."""
    idx = np.flatnonzero(sel)
    if not len(idx):
        return idx, np.zeros(0, int)
    d = np.linalg.norm(cb[idx][:, None] - cb[idx][None], axis=-1) <= link
    lab = -np.ones(len(idx), int)
    cur = 0
    for a in range(len(idx)):
        if lab[a] >= 0:
            continue
        stack = [a]
        while stack:
            k = stack.pop()
            if lab[k] >= 0:
                continue
            lab[k] = cur
            stack.extend(np.flatnonzero(d[k] & (lab < 0)))
        cur += 1
    return idx, lab


def biggest(cb, sel):
    idx, lab = cluster(cb, sel)
    if not len(idx):
        return set(), 0
    best, bn = None, -1
    for u in np.unique(lab):
        m = idx[lab == u]
        if len(m) > bn:
            best, bn = set(m.tolist()), len(m)
    return best, bn


def ci(v, rng):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return np.nan, np.nan, np.nan
    bs = v[rng.integers(0, len(v), (NDRAW, len(v)))].mean(1)
    return v.mean(), *np.percentile(bs, [2.5, 97.5])


def main():
    print(__doc__)
    c, a3 = load_banks()
    mp = pd.read_parquet(RES / "a2_mpnn_seqs.parquet")
    a4 = pd.read_parquet(RES / "a4_seqs.parquet")
    geom = np.load(RES / "sidechain_geometry.npy", allow_pickle=True).item()
    sapref = SAP.load_ref()
    rng = np.random.default_rng(0)
    rows, pos_rows, skipped = [], [], []

    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    for arm, fn in ARMS.items():
        if only and arm not in only:
            continue
        p = RES / fn
        if not p.exists():
            skipped.append((arm, "no file"))
            continue
        d = dict(np.load(p, allow_pickle=True))
        tags = sorted({k.split("|")[0] for k in d
                       if k.endswith("|atom37")})
        print(f"\n{fn}: {len(tags)} tags", flush=True)
        for t in tags:
            m = TAG.match(t)
            if not m:
                skipped.append((arm, f"{t} unparseable"))
                continue
            seed, idx = int(m.group(1)), int(m.group(2))
            mi = int(m.group(3)) if m.group(3) is not None else None
            Xp = np.asarray(d[f"{t}|atom37"], float)
            Mp = np.asarray(d[f"{t}|mask"]).astype(bool)
            Xd, par_aa = parent_of(arm, seed, idx, c, a3)
            seq = seq_of(arm, seed, idx, mi, mp, a4, par_aa)
            if seq is None or Xd is None:
                skipped.append((arm, f"{t}: parent/seq unmapped"))
                continue
            aa = np.array([AA_INDEX[ONE[ch]] for ch in seq])
            canon = rc.restype_atom37_mask[aa].astype(bool)
            Mp2 = Mp & canon

            # ---- whole-structure, design vs predicted, same sequence -----
            for lab, X, M in (("design", Xd, canon), ("refold", Xp, Mp2)):
                Z, amz, aaz = SAP.faspr_with_seq(X, M, aa, seq,
                                                 f"sv_{arm}_{t}_{lab}")
                if Z is None:
                    skipped.append((arm, f"{t}/{lab}: FASPR failed"))
                    continue
                r = B4.row_for(Z, amz, aaz, arm, f"{arm}|{t}", lab,
                               CUT, geom, sapref)
                if r:
                    r.update(side=lab, parent_seed=seed, parent_index=idx,
                             tag=t, plddt=float(np.mean(d[f"{t}|plddt"]))
                             if f"{t}|plddt" in d else np.nan)
                    rows.append(r)

            # ---- POSITION-SPECIFIC, rep_hyd6 only ------------------------
            if arm != "rep_hyd6":
                continue
            pseq = "".join(THREE_TO_ONE[B4.AA3[int(x)]] for x in par_aa)
            nb_d, cb_d = B4.nbr_counts(Xd)
            P = np.flatnonzero(np.array([ch in HYD6 for ch in pseq])
                               & (nb_d <= CUT))
            if not len(P):
                continue
            nb_p, cb_p = B4.nbr_counts(Xp)
            selP = np.zeros(len(aa), bool)
            selP[P] = True
            # 1. still exposed?
            still = float((nb_p[P] <= CUT).mean())
            # 2. same spatial relationship? compare the P x P distance matrix
            dd = np.linalg.norm(cb_d[P][:, None] - cb_d[P][None], axis=-1)
            dp = np.linalg.norm(cb_p[P][:, None] - cb_p[P][None], axis=-1)
            iu = np.triu_indices(len(P), 1)
            if len(iu[0]) >= 3:
                rho = float(np.corrcoef(dd[iu], dp[iu])[0, 1])
                mad = float(np.median(np.abs(dd[iu] - dp[iu])))
                near_d = dd[iu] <= LINK
                kept_near = (float((dp[iu][near_d] <= LINK).mean())
                             if near_d.sum() else np.nan)
            else:
                rho = mad = kept_near = np.nan
            # 3. still clustered, and the same cluster?
            sd, nd = biggest(cb_d, selP)
            sp, npc = biggest(cb_p, selP)
            jac = (len(sd & sp) / len(sd | sp)) if (sd or sp) else np.nan
            pos_rows.append(dict(
                tag=t, seed=seed, index=idx, n_protected=int(len(P)),
                frac_still_exposed=still,
                nbr_design=float(nb_d[P].mean()),
                nbr_refold=float(nb_p[P].mean()),
                dist_rho=rho, dist_mad=mad, frac_pairs_kept_near=kept_near,
                clust_design=nd, clust_refold=npc,
                clust_jaccard=jac,
                plddt_at_P=float(np.mean(d[f"{t}|plddt"][P]))
                if f"{t}|plddt" in d else np.nan))

    def _merge(new, path, keys):
        """Never truncate a shared artifact: an arm-filtered run writes only
        the arms it scored, so rows for every other arm must be carried
        forward. Overwriting here is the shape of bug that cost Agent 2 a
        whole arm."""
        path = RES / path
        if path.exists():
            try:
                old = pd.read_parquet(path)
                new = pd.concat([old, new], ignore_index=True)
                new = new.drop_duplicates(keys, keep="last")
            except Exception as e:
                print(f"  WARNING: could not merge {path.name}: {e}; "
                      f"writing scored rows only")
        safe_parquet(new, path)
        return new

    df = pd.DataFrame(rows)
    if len(df):
        df = _merge(df, "a5_survival.parquet", ["arm", "tag", "side"])
    pos = pd.DataFrame(pos_rows)
    if len(pos):
        pos = _merge(pos, "a5_survival_positions.parquet", ["tag"])
    print(f"\nwrote a5_survival.parquet ({len(df)} rows), "
          f"a5_survival_positions.parquet ({len(pos)} rows); "
          f"{len(skipped)} skipped")
    for s in skipped[:10]:
        print("  skip:", s)

    # =================== THE rep_hyd6 POSITION TEST ===================
    if len(pos):
        print("\n" + "=" * 92)
        print("THE TEST: do rep_hyd6's PROTECTED positions survive folding?")
        print("=" * 92)
        print(f"\n  n = {len(pos)} proteins, "
              f"{pos.n_protected.sum()} protected positions total "
              f"(mean {pos.n_protected.mean():.1f} each)")
        print("\n  By construction every protected position is exposed "
              "(nbr <= 17) on the\n  DESIGN backbone. Nothing guarantees that "
              "in the prediction.\n")
        for col, lab, fmt in (
                ("frac_still_exposed", "fraction still exposed after folding", "{:.3f}"),
                ("nbr_design", "mean nbr count, design backbone", "{:.2f}"),
                ("nbr_refold", "mean nbr count, refold", "{:.2f}"),
                ("dist_rho", "corr of protected-pair distances", "{:.3f}"),
                ("dist_mad", "median |delta| of those distances (A)", "{:.2f}"),
                ("frac_pairs_kept_near", "fraction of near pairs still near", "{:.3f}"),
                ("clust_design", "largest protected cluster, design", "{:.2f}"),
                ("clust_refold", "largest protected cluster, refold", "{:.2f}"),
                ("clust_jaccard", "Jaccard of that cluster's membership", "{:.3f}"),
                ("plddt_at_P", "pLDDT at protected positions", "{:.1f}")):
            m, lo, hi = ci(pos[col], rng)
            print(f"    {lab:42s} {fmt.format(m):>7s}  "
                  f"[{fmt.format(lo)}, {fmt.format(hi)}]")
        print("\n  PER SEED (amendment 59d: per-seed is the standing format,")
        print("  and my earlier rep_hyd6 numbers were seed 0 alone):")
        print(f"    {'seed':>4s} {'n':>3s} {'still exp':>9s} {'dist rho':>8s} "
              f"{'mad':>6s} {'near kept':>9s} {'jaccard':>7s} {'pLDDT':>6s}")
        for sd, g in pos.groupby("seed"):
            print(f"    {sd:4d} {len(g):3d} {g.frac_still_exposed.mean():9.3f} "
                  f"{g.dist_rho.mean():8.3f} {g.dist_mad.mean():6.2f} "
                  f"{g.frac_pairs_kept_near.mean():9.3f} "
                  f"{g.clust_jaccard.mean():7.3f} {g.plddt_at_P.mean():6.1f}")
        if pos.seed.nunique() > 1:
            print("\n    seed-level spread (sd of the per-seed means):")
            for col in ("frac_still_exposed", "dist_rho", "clust_jaccard"):
                bys = pos.groupby("seed")[col].mean()
                print(f"      {col:22s} {bys.std(ddof=1):.3f}  "
                      f"range {bys.min():.3f} to {bys.max():.3f}")

        print("\n  Per protein:")
        print("    " + pos[["tag", "n_protected", "frac_still_exposed",
                            "dist_rho", "clust_design", "clust_refold",
                            "clust_jaccard"]].to_string(index=False)
              .replace("\n", "\n    "))

    # =================== WHOLE-STRUCTURE SURVIVAL =====================
    if len(df):
        print("\n" + "=" * 92)
        print("WHOLE-STRUCTURE SURVIVAL, design vs refold, same sequence "
              "(composition fixed)")
        print("=" * 92)
        cols = ["hpatch_sc_frac", "wsurf_ratio", "wexp_per_res",
                "largest_patch_h6", "sap_max", "hb_per_res", "rg"]
        for arm, g in df.groupby("arm"):
            a = g[g.side == "design"]
            b = g[g.side == "refold"]
            if a.empty or b.empty:
                continue
            print(f"\n  {arm}  (n design {len(a)}, refold {len(b)})")
            print(f"    {'metric':20s} {'design':>9s} {'refold':>9s} "
                  f"{'paired delta':>22s}")
            for col in cols:
                mg = a[["parent_seed", "parent_index", col]].merge(
                    b[["parent_seed", "parent_index", col]],
                    on=["parent_seed", "parent_index"], suffixes=("_d", "_r"))
                if not len(mg):
                    continue
                dl = (mg[f"{col}_r"] - mg[f"{col}_d"]).to_numpy(float)
                m, lo, hi = ci(dl, rng)
                sig = "SIG" if not (lo <= 0 <= hi) else "ns "
                print(f"    {col:20s} {a[col].mean():9.3f} "
                      f"{b[col].mean():9.3f} {m:+9.3f} "
                      f"[{lo:+.3f},{hi:+.3f}] {sig}")
        print("\n  Read these as FIDELITY, not magnitude: a metric that GROWS")
        print("  through folding is moving toward the permuted null, which is")
        print("  not success. Suppression is the natural state.")


if __name__ == "__main__":
    main()
