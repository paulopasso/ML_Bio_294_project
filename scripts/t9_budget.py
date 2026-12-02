#!/usr/bin/env python
"""T9: the budget --- scatter decomposition, fiber dimension, payload accounting.

The central test of the fibered hypothesis is step 2: does within-type
effective dimensionality track how many chi angles the type possesses? A
positive slope with GLY/ALA at the floor and LYS/ARG at the ceiling confirms
fibering; a flat relationship refutes it, and the VAL/MET anomaly then needs a
different explanation. The regression is accompanied by a permutation test
rather than an asymptotic p-value, because there are at most twenty points.

Everything is computed in the canonical frame, from `cache/canon`. Part A
measured a global-frame rotamer probe at chance and global-frame direction
cosines as low as -0.49, so a global-frame number here would be a control
rather than a result; one is computed anyway, labelled as such, because the gap
between the two is the cheapest demonstration that the frame matters.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from laprot.circular import to_sincos
from latentrot import budget as B
from latentrot.constants import N_CHI_TOTAL
from latentrot.io import write_table


def load_canon(cache: str, frame: str = "canon") -> pd.DataFrame:
    """Flatten the per-chain canonical cache into one residue-level frame."""
    key = "z_canon" if frame == "canon" else "z"
    rows = []
    Z = []
    for f in sorted(Path(cache).glob("*.npz")):
        d = np.load(f, allow_pickle=True)
        z = d[key]
        L = len(d["resname"])
        ok = np.isfinite(z).all(1)
        if not ok.any():
            continue
        pdb, chain = f.stem.rsplit("_", 1)
        Z.append(z[ok])
        rows.append(pd.DataFrame(dict(
            pdb_id=pdb, chain=chain, resi=np.flatnonzero(ok),
            native_aa=d["resname"][ok], resseq=d["resseq"][ok],
            phi=d["phi"][ok], psi=d["psi"][ok],
            ca_tau=d["ca_tau"][ok], ca_dihedral=d["ca_dihedral"][ok],
            ss_dssp=d["ss3"][ok].astype(str), ss8=d["ss8"][ok].astype(str),
            sasa_rel=d["rsa"][ok], bfactor_mean=d["bfactor"][ok],
            native_rotamer=d["rotamer"][ok].astype(str),
            native_bin=d["rot_bin"][ok].astype(str),
            chi1=d["chi"][ok, 0], chi2=d["chi"][ok, 1],
            nb_prev=d["nb_prev"][ok].astype(str),
            nb_next=d["nb_next"][ok].astype(str),
            chain_len=int(d["chain_len"]),
        )))
    if not rows:
        raise SystemExit(f"no canonical latents in {cache}; run tb_canon_encode.py")
    df = pd.concat(rows, ignore_index=True)
    return df, np.vstack(Z)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="cache/canon")
    p.add_argument("--controls", default="results/controls_all.parquet")
    p.add_argument("--sweeps", nargs="*",
                   default=["results/sweep.parquet", "results/sweep_VAL.parquet",
                            "results/sweep_MET.parquet"])
    p.add_argument("--min-n", type=int, default=30)
    p.add_argument("--n-perm", type=int, default=10000)
    p.add_argument("--n-bins", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/budget.parquet")
    p.add_argument("--meta", default="results/budget_meta.json")
    a = p.parse_args()

    df, Z = load_canon(a.cache, "canon")
    groups = (df.pdb_id + "_" + df.chain).to_numpy()
    types = df.native_aa.to_numpy()
    print(f"{len(df)} residues, {len(set(groups))} chains, "
          f"{len(set(types))} types, latent dim {Z.shape[1]}")
    cfg = dict(seed=a.seed, cache=a.cache, frame="canonical", n=int(len(df)),
               n_chains=int(len(set(groups))), min_n=a.min_n,
               n_perm=a.n_perm, n_bins=a.n_bins,
               note="T9 budget; canonical frame unless a key says global")
    meta = dict(config=cfg)

    # ------------------------------------------------------------- step 1
    print("\n=== step 1: scatter decomposition")
    sc = B.scatter(Z, types)
    meta["scatter_canonical"] = sc
    print(f"  between: PR={sc['spectrum_between']['participation_ratio']:.2f} "
          f"n95={sc['spectrum_between']['n_components_95']} "
          f"trace_frac={sc['frac_between']:.3f}")
    print(f"  within : PR={sc['spectrum_within']['participation_ratio']:.2f} "
          f"n95={sc['spectrum_within']['n_components_95']} "
          f"trace_frac={sc['frac_within']:.3f}")
    print(f"  nominal remainder 8 - rank(S_b) = {sc['nominal_remainder']}")
    print(f"  {sc['subspace_overlap_note']}")

    # the labelled global-frame control
    df_g, Zg = load_canon(a.cache, "global")
    meta["scatter_global_CONTROL"] = B.scatter(Zg, df_g.native_aa.to_numpy())

    # ------------------------------------------------------------- step 2
    print("\n=== step 2: fiber dimension vs chi count  [central test]")
    fib = B.fiber_dimension(Z, types, min_n=a.min_n)
    meta["fiber"] = fib
    for aa in sorted(fib, key=lambda k: (N_CHI_TOTAL.get(k, 9), k)):
        v = fib[aa]
        if v.get("underpowered") and "fiber_dim" not in v:
            print(f"  {aa}  n={v['n']:5d}  UNDERPOWERED, excluded")
            continue
        print(f"  {aa}  n={v['n']:5d}  chi={v['n_chi']}  "
              f"fiber_dim={v['fiber_dim']:.3f}  var={v['total_variance']:.3f}"
              + ("   [underpowered]" if v.get("underpowered") else ""))
    reg = B.chi_count_regression(fib, "fiber_dim", n_perm=a.n_perm, seed=a.seed)
    meta["chi_count_regression"] = reg

    # Chain-level bootstrap of the slope. The permutation test says the slope
    # is not zero; it says nothing about how precisely it is pinned down, and
    # residues within a chain share a fold and an orientation, so a
    # residue-level interval would be far too narrow. Resampling CHAINS and
    # recomputing every type's fiber dimension from scratch propagates that
    # correlation into the interval, which is the guardrail Part A used and
    # the same 2,000 replicates.
    print("  chain-level bootstrap of the slope (2,000 replicates)...")
    chain_keys = np.unique(groups)
    idx_by_chain = {c: np.flatnonzero(groups == c) for c in chain_keys}
    rb = np.random.default_rng(a.seed)
    slopes, r2s = [], []
    for _ in range(2000):
        pick = rb.integers(0, len(chain_keys), len(chain_keys))
        sel = np.concatenate([idx_by_chain[chain_keys[j]] for j in pick])
        f = B.fiber_dimension(Z[sel], types[sel], min_n=a.min_n)
        r = B.chi_count_regression(f, "fiber_dim", n_perm=0, seed=a.seed)
        if "slope" in r:
            slopes.append(r["slope"])
            r2s.append(r["r2"])
    reg["bootstrap"] = dict(
        n_boot=len(slopes),
        slope_lo=float(np.percentile(slopes, 2.5)),
        slope_hi=float(np.percentile(slopes, 97.5)),
        slope_sd=float(np.std(slopes)),
        r2_lo=float(np.percentile(r2s, 2.5)),
        r2_hi=float(np.percentile(r2s, 97.5)),
        frac_positive=float(np.mean(np.array(slopes) > 0)),
    )
    print(f"    slope 95% CI [{reg['bootstrap']['slope_lo']:+.4f}, "
          f"{reg['bootstrap']['slope_hi']:+.4f}], "
          f"{reg['bootstrap']['frac_positive']:.3f} of replicates positive")
    reg_var = B.chi_count_regression(fib, "total_variance", n_perm=a.n_perm,
                                     seed=a.seed)
    meta["chi_count_regression_variance"] = reg_var
    print(f"\n  slope={reg['slope']:+.4f}  r2={reg['r2']:.3f}  "
          f"spearman={reg['spearman']:+.3f}  perm_p={reg['perm_p']:.4f}  "
          f"(n={reg['n']} types, PRO excluded)")
    print(f"  floor (0 chi): {reg['floor_types']}")
    print(f"  ceiling (4 chi): {reg['ceiling_types']}")
    print(f"  PRO, reported separately: {reg['pro']}")
    print(f"  VERDICT: {reg['verdict']}")

    # ------------------------------------------------------------- step 3
    print("\n=== step 3: payload accounting")
    # Two variants, because the plan's wording and a valid cross-type
    # comparison pull in different directions.
    #
    # `rotamer_class` is the plan's literal reading: regress on the rotamer
    # class, then add phi/psi, SASA and DSSP. But a Dunbrack-style class needs
    # a library entry, and this project deliberately gives none to
    # ASN/ASP/HIS/PHE/TYR/TRP, whose chi2 is about a bond that is not
    # three-fold, so a staggered p/t/m bin would be the wrong scheme rather
    # than a missing one. Those six types therefore enter the first variant
    # with NO conformation block at all, and their low explained fraction is
    # bookkeeping, not a finding. Comparing them against LEU on that basis
    # would be an artefact.
    #
    # `chi_continuous` fixes it by using sin/cos of chi1 and chi2 directly.
    # Continuous angles need no library and no binning decision, so the block
    # is defined identically for every type that has those angles and the
    # cross-type comparison means something. It is also the stricter test:
    # a class indicator can only separate a handful of groups, while sin/cos
    # carries the whole angle.
    def build(sub, variant):
        blocks = {}
        if variant == "rotamer_class":
            rot = sub.native_rotamer.to_numpy()
            if len(set(rot) - {"", "nan"}) > 1:
                blocks["rotamer"] = B.onehot(rot)
        else:
            cols, have = [], False
            for c in ("chi1", "chi2"):
                v = sub[c].to_numpy()
                if np.isfinite(v).mean() > 0.5:
                    cols.append(to_sincos(np.nan_to_num(v)))
                    cols.append(np.isfinite(v)[:, None].astype(float))
                    have = True
            if have:
                blocks["chi"] = np.hstack(cols)
        blocks["phi_psi"] = np.hstack([to_sincos(np.nan_to_num(sub.phi.to_numpy())),
                                       to_sincos(np.nan_to_num(sub.psi.to_numpy()))])
        blocks["sasa"] = np.nan_to_num(sub.sasa_rel.to_numpy())[:, None]
        blocks["dssp"] = B.onehot(sub.ss_dssp.to_numpy())
        order = [k for k in ("rotamer", "chi", "phi_psi", "sasa", "dssp")
                 if k in blocks]
        return blocks, order

    pay = {}
    for variant in ("rotamer_class", "chi_continuous"):
        print(f"  -- variant: {variant}")
        pay[variant] = {}
        for aa in sorted(set(types)):
            m = types == aa
            if m.sum() < 200:
                continue
            blocks, order = build(df[m], variant)
            pay[variant][aa] = B.payload_accounting(Z[m], groups[m], blocks,
                                                    order=order)
            last = pay[variant][aa]["cumulative"][-1]
            has_conf = order[0] in ("rotamer", "chi")
            print(f"    {aa}  n={int(m.sum()):5d}  "
                  f"explained={last['payload_r2']:.3f}  "
                  f"residual={last['residual']:.3f}  "
                  + ("" if has_conf else "[NO conformation block] ")
                  + "  ".join(f"{r['block']}:{r['marginal']:+.3f}"
                              for r in pay[variant][aa]["cumulative"]))
    meta["payload"] = pay
    meta["payload_note"] = (
        "Two variants. `rotamer_class` follows the plan's wording but leaves "
        "ASN/ASP/HIS/PHE/TYR/TRP without a conformation block, because this "
        "project gives those types no rotamer library (their chi2 bond is not "
        "three-fold, so a staggered bin would be the wrong scheme, not a "
        "missing one); their residual in that variant is bookkeeping and must "
        "not be compared across types. `chi_continuous` uses sin/cos of chi1 "
        "and chi2, is defined identically for every type, and is the variant "
        "the cross-type statements rest on.")

    # ------------------------------------------------------------- step 4
    print("\n=== step 4: confusion geometry")
    cd = B.centroid_distances(Z, types, min_n=a.min_n)
    meta["centroid_distances"] = cd
    meta["scale_correlations"] = B.correlate_with_scales(cd)
    print("  spearman of centroid distance against:")
    for k, v in meta["scale_correlations"]["spearman"].items():
        print(f"    {k:26s} {v:+.3f}")

    # the empirical confusion matrix: which type a broken edit decodes as.
    # Part A measured this for the three types it steered, so the agreement
    # below is over three sources and that is stated rather than implied.
    conf = {}
    src_tables = []
    cp = Path(a.controls)
    if cp.exists():
        c = pd.read_parquet(cp)
        src_tables.append(("T5 random perturbation", c[c.condition == "random"]))
    for s in a.sweeps:
        if Path(s).exists():
            t = pd.read_parquet(s)
            src_tables.append((f"T3/T6 steering {Path(s).stem}",
                               t[t.frame == "canonical"]))
    detail = {}
    for name, t in src_tables:
        if not len(t):
            continue
        broken = t[~t.identity_kept]
        for aa, g in broken.groupby("native_aa"):
            cc = g.decoded_aa.value_counts().to_dict()
            conf.setdefault(aa, {})
            for k, v in cc.items():
                conf[aa][k] = conf[aa].get(k, 0) + int(v)
            detail.setdefault(aa, {})[name] = {k: int(v) for k, v in cc.items()}
    meta["confusion_observed"] = conf
    meta["confusion_sources"] = detail
    nn = B.nearest_neighbour_agreement(cd, conf, top_k=3)
    meta["confusion_agreement"] = nn
    for r in nn["rows"]:
        print(f"  {r['source']}: nearest={r['nearest']} observed={r['observed']} "
              f"top1={r['top1']} top3={r['topk']} "
              f"(observed top-1 ranks {r['rank_of_observed_top1']} of "
              f"{r['n_candidates']})")
    print(f"  top-1 agreement {nn['top1_agreement']:.3f} "
          f"(chance {nn['chance_top1']:.3f}), top-3 {nn['topk_agreement']:.3f} "
          f"(chance {nn['chance_topk']:.3f}), over "
          f"{nn['n_types_with_confusion_data']} types with data")

    # ------------------------------------------------------------- step 5
    print("\n=== step 5: dimension-wise mutual information")
    rot_all = df.native_rotamer.to_numpy()
    attr = B.dimension_attribution(Z, types, rot_all, n_bins=a.n_bins)
    meta["dimension_attribution"] = attr
    rows = []
    for r in attr["rows"]:
        mi_i = r["identity"]["mi_bits"]
        mi_r = r["rotamer"]["mi_bits"]
        print(f"  dim {r['dim']}: MI(identity)={mi_i:.4f} bits "
              f"(norm {r['identity']['normalised']:.3f})   "
              f"MI(rotamer)={mi_r:.4f} bits "
              f"(norm {r['rotamer']['normalised']:.3f})   "
              f"ratio={r['rotamer_over_identity']:.2f}")
        rows.append(dict(pdb_id="ALL", chain="ALL", resi=-1,
                         condition="dimension_attribution",
                         direction_id="none", step=0.0, alpha=0.0,
                         seed=a.seed, frame="canonical",
                         latent_dim=int(r["dim"]),
                         mi_identity=float(mi_i), mi_rotamer=float(mi_r)))

    # ------------------------------------------------------------- the table
    for aa, v in fib.items():
        if "fiber_dim" not in v:
            continue
        rows.append(dict(
            pdb_id="ALL", chain="ALL", resi=-1, native_aa=aa,
            condition="fiber_dimension", direction_id="none", step=0.0,
            alpha=0.0, seed=a.seed, frame="canonical",
            fiber_dim=float(v["fiber_dim"]),
            fiber_dim_95=int(v["fiber_dim_95"]),
            total_variance=float(v["total_variance"]),
            n_chi=int(v["n_chi"]),
            between_rank=int(sc["spectrum_between"]["n_components_95"]),
        ))
    for variant, per_aa in pay.items():
        for aa, v in per_aa.items():
            last = v["cumulative"][-1]
            rows.append(dict(
                pdb_id="ALL", chain="ALL", resi=-1, native_aa=aa,
                condition=f"payload_{variant}", direction_id="none", step=0.0,
                alpha=0.0, seed=a.seed, frame="canonical",
                payload_r2=(float(last["payload_r2"])
                            if last["payload_r2"] is not None else np.nan),
                n_chi=int(N_CHI_TOTAL.get(aa, -1)),
            ))
    out = pd.DataFrame(rows)
    write_table(out, a.out, cfg)
    Path(a.meta).write_text(json.dumps(meta, indent=1, default=str))
    print(f"\nwrote {a.out}: {len(out)} rows")
    print(f"wrote {a.meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
