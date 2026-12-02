#!/usr/bin/env python
"""T12 steps 2-5: pool the shards and run the analyses that need the whole table.

The per-shard script measures displacements; this one answers the four
questions that need every residue at once --- can a probe read the arbitrary
ordering label off the latent, does the decoder reproduce that ordering, how
much of the budget does it cost, and does any of Part A's reported rotamer
changes turn out to have been a degenerate relabel rather than a real
conformational change.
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

from latentrot import payload as P
from latentrot import symmetry as SY
from latentrot.constants import SYMMETRIC_SWAPS, SWAP_PERIODIC_CHI
from latentrot.io import write_table

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t9_budget import load_canon  # noqa: E402


def boot_ci(x, groups, stat=np.median, n_boot: int = 2000, seed: int = 0):
    """Chain-level bootstrap CI."""
    x = np.asarray(x, dtype=float)
    g = np.asarray(groups)
    keys = np.unique(g)
    idx = {k: np.flatnonzero(g == k) for k in keys}
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        sel = np.concatenate([idx[keys[j]] for j in pick])
        out[b] = stat(x[sel])
    return float(stat(x)), float(np.percentile(out, 2.5)), \
        float(np.percentile(out, 97.5))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--glob", default="results/symmetry_*.parquet")
    p.add_argument("--cache", default="cache/canon")
    p.add_argument("--sweeps", nargs="*", default=[
        "results/sweep.parquet", "results/sweep_VAL.parquet",
        "results/sweep_MET.parquet"])
    p.add_argument("--n-perm", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/symmetry.parquet")
    p.add_argument("--meta", default="results/symmetry_meta.json")
    a = p.parse_args()

    parts = [pd.read_parquet(f) for f in sorted(Path().glob(a.glob))
             if "meta" not in f.name]
    if not parts:
        raise SystemExit(f"no shards matching {a.glob}")
    df = pd.concat(parts, ignore_index=True)
    cfg = dict(seed=a.seed, n_shards=len(parts), n_rows=int(len(df)),
               note="T12 pooled; canonical frame headline")
    write_table(df, a.out, cfg)
    print(f"pooled {len(parts)} shards -> {a.out}: {len(df)} rows")
    meta = dict(config=cfg)

    # -------------------------------------------------------------- step 1
    print("\n=== step 1: swap displacement, with every control")
    sw = df[df.condition == "swap"].copy()
    sw["chain_key"] = sw.pdb_id + "_" + sw.chain
    rows = []
    for (kind, aa), g in sw.groupby(["swap_kind", "native_aa"]):
        m, lo, hi = boot_ci(g.swap_displacement, g.chain_key, seed=a.seed)
        rows.append(dict(swap_kind=kind, native_aa=aa, n=int(len(g)),
                         median=m, lo=lo, hi=hi,
                         mean=float(g.swap_displacement.mean()),
                         cosine=float(g.swap_cosine.mean())))
        print(f"  {kind:22s} {aa}  n={len(g):4d}  median={m:.4f} "
              f"[{lo:.4f}, {hi:.4f}]  cos={rows[-1]['cosine']:+.3f}")
    meta["by_kind_type"] = rows
    bykind = {}
    for kind, g in sw.groupby("swap_kind"):
        m, lo, hi = boot_ci(g.swap_displacement,
                            (g.pdb_id + "_" + g.chain), seed=a.seed)
        bykind[kind] = dict(n=int(len(g)), median=m, lo=lo, hi=hi)
    meta["by_kind"] = bykind
    print("\n  pooled by kind:")
    for k, v in bykind.items():
        print(f"    {k:22s} n={v['n']:5d}  median={v['median']:.4f} "
              f"[{v['lo']:.4f}, {v['hi']:.4f}]")
    for cond in ("swap_offtarget_CONTROL", "swap_global_CONTROL"):
        g = df[df.condition == cond]
        if len(g):
            meta[cond] = {k: dict(n=int(len(h)),
                                  median=float(h.swap_displacement.median()),
                                  mean=float(h.swap_displacement.mean()),
                                  max=float(h.swap_displacement.max()))
                          for k, h in g.groupby("swap_kind")}
            print(f"  {cond}: "
                  + "  ".join(f"{k}={v['median']:.5f}"
                              for k, v in meta[cond].items()))

    # -------------------------------------------------------------- step 2
    print("\n=== step 2: can a probe read the arbitrary ordering label?")
    cdf, Z = load_canon(a.cache, "canon")
    key = cdf.pdb_id + "|" + cdf.chain + "|" + cdf.resi.astype(str)
    lut = {k: i for i, k in enumerate(key)}
    probe = {}
    for aa in SYMMETRIC_SWAPS:
        g = sw[(sw.native_aa == aa) & sw.ordering_label.isin(["pos", "neg"])]
        if len(g) < 60:
            probe[aa] = dict(n=int(len(g)), error="too few")
            continue
        ix = [lut.get(f"{r.pdb_id}|{r.chain}|{r.resi}") for _, r in g.iterrows()]
        keep = [j for j, v in enumerate(ix) if v is not None]
        if len(keep) < 60:
            probe[aa] = dict(n=len(keep), error="not in canonical cache")
            continue
        X = Z[[ix[j] for j in keep]]
        y = g.ordering_label.to_numpy()[keep]
        grp = (g.pdb_id + "_" + g.chain).to_numpy()[keep]
        r = P.categorical_probe(X, y, grp, seed=a.seed)
        r["shuffled"] = P.shuffled_control(
            lambda A, b, c: P.categorical_probe(A, b, c, seed=a.seed),
            X, y, grp, n_perm=a.n_perm, seed=a.seed)
        probe[aa] = r
        print(f"  {aa}: n={r['n']:4d}  bal_acc={r['balanced_accuracy']:.3f}  "
              f"majority={r['majority_balanced_accuracy']:.3f}  "
              f"shuffled={r['shuffled'].get('balanced_accuracy_mean', float('nan')):.3f}")
    meta["ordering_probe"] = probe

    # -------------------------------------------------------------- step 3
    print("\n=== step 3: does the decoder reproduce the input ordering?")
    od = df[df.condition == "decoder_ordering"].copy()
    beh = {}
    for aa, g in od.groupby("native_aa"):
        lab = g.ordering_label.str.split(">", expand=True)
        if lab.shape[1] < 3:
            continue
        lab.columns = ["in", "out", "out_sw"]
        lab = lab[(lab["in"] != "") & (lab["out"] != "")]
        if not len(lab):
            continue
        beh[aa] = dict(
            n=int(len(lab)),
            reproduces_input=float((lab["in"] == lab["out"]).mean()),
            flips_when_input_flips=float(
                (lab["out_sw"] != lab["out"]).mean()),
            emits_constant=float(lab["out"].value_counts(normalize=True).max()),
            input_balance=float(lab["in"].value_counts(normalize=True).max()),
        )
        print(f"  {aa}: n={beh[aa]['n']:4d}  reproduces input="
              f"{beh[aa]['reproduces_input']:.3f}  "
              f"flips when input flips={beh[aa]['flips_when_input_flips']:.3f}  "
              f"(input balance {beh[aa]['input_balance']:.2f}, "
              f"most common output {beh[aa]['emits_constant']:.2f})")
    meta["decoder_ordering"] = beh

    # -------------------------------------------------------------- step 4
    print("\n=== step 4: what does the ordering cost?")
    cost = {}
    bj = Path("results/budget_meta.json")
    fib = json.loads(bj.read_text()).get("fiber", {}) if bj.exists() else {}
    for aa in SYMMETRIC_SWAPS:
        g = sw[(sw.native_aa == aa) & sw.ordering_label.isin(["pos", "neg"])]
        if len(g) < 60:
            continue
        ix = [lut.get(f"{r.pdb_id}|{r.chain}|{r.resi}") for _, r in g.iterrows()]
        keep = [j for j, v in enumerate(ix) if v is not None]
        if len(keep) < 60:
            continue
        X = Z[[ix[j] for j in keep]]
        y = g.ordering_label.to_numpy()[keep]
        # the swap-sensitive direction: difference of the two orderings' means
        d = X[y == "pos"].mean(0) - X[y == "neg"].mean(0)
        va = SY.variance_along(Z[cdf.native_aa.to_numpy() == aa], d)
        # `va` carries its own `n` (the size of the population the variance
        # was estimated on, every residue of this type). The caller's count is
        # a different thing --- the swap rows that carried an ordering label
        # --- so the two are named apart rather than collided.
        va_n = va.pop("n", None)
        if "fraction" not in va:
            cost[aa] = dict(n_labelled=len(keep), n_population=va_n, **va)
            print(f"  {aa}: {va.get('error', 'no variance estimate')}")
            continue
        fd = fib.get(aa, {}).get("fiber_dim")
        cost[aa] = dict(
            n_labelled=len(keep), n_population=va_n, **va, fiber_dim=fd,
            # the share of the type's fiber that the ordering direction
            # occupies, expressed in dimensions so it can be read against
            # T9's fiber_dim on the same scale
            dims_equivalent=(float(va["fraction"] * fd) if fd else None),
        )
        tail = (f"; fiber_dim={fd:.2f}, so ≈{va['fraction'] * fd:.3f} "
                f"of one dimension" if fd else "")
        print(f"  {aa}: variance along the ordering direction = "
              f"{va['fraction']:.4f} of the within-type total "
              f"(isotropic expectation {va['isotropic_expectation']:.4f})"
              + tail)
    meta["ordering_cost"] = cost

    # ------------------------------------------------------------- step 4b
    # T9 left PHE and TYR unexplained: two chi, yet fiber dimensions below the
    # chi-less floor. Step 4 suggests why, but the ordering direction is fitted
    # on the same latents whose variance it then measures, so the share it
    # reports is inflated by construction. Two checks remove that circularity.
    #
    #   1. PC1 of the within-type cloud is computed with no reference to any
    #      ordering label at all. If the ordering direction is collinear with
    #      PC1, then PC1's share -- an unfitted quantity -- carries the claim.
    #   2. The direction is refitted on half the labelled rows and its variance
    #      share measured on residues of that type that were never labelled.
    #
    # The participation ratio obeys PR <= 1 / f1^2 for a top eigenvalue share
    # f1, so a large f1 is not merely associated with a small fiber dimension,
    # it bounds it.
    print("\n=== step 4b: is the ordering direction the principal axis?")
    rng4 = np.random.default_rng(a.seed)
    pc = {}
    for aa in SYMMETRIC_SWAPS:
        g = sw[(sw.native_aa == aa) & sw.ordering_label.isin(["pos", "neg"])]
        if len(g) < 60:
            continue
        ix = [lut.get(f"{r.pdb_id}|{r.chain}|{r.resi}") for _, r in g.iterrows()]
        keep = [j for j, v in enumerate(ix) if v is not None]
        if len(keep) < 60:
            continue
        X = Z[[ix[j] for j in keep]]
        y = g.ordering_label.to_numpy()[keep]
        rows_aa = np.flatnonzero(cdf.native_aa.to_numpy() == aa)
        Zt = Z[rows_aa]
        C = np.cov(Zt, rowvar=False, bias=True)
        ev, evec = np.linalg.eigh(C)
        pc1, pc1_share = evec[:, -1], float(ev[-1] / ev.sum())
        d = X[y == "pos"].mean(0) - X[y == "neg"].mean(0)
        d = d / np.linalg.norm(d)
        perm = rng4.permutation(len(keep))
        h = perm[:len(perm) // 2]
        dh = X[h][y[h] == "pos"].mean(0) - X[h][y[h] == "neg"].mean(0)
        dh = dh / np.linalg.norm(dh)
        used = {ix[j] for j in keep}
        unlab = np.array([i not in used for i in rows_aa])
        Zo = Zt[unlab] if unlab.sum() > 50 else Zt
        f_out = float(np.var((Zo - Zo.mean(0)) @ dh)
                      / np.trace(np.cov(Zo, rowvar=False, bias=True)))
        fd = fib.get(aa, {}).get("fiber_dim")
        pc[aa] = dict(n_labelled=len(keep), n_heldout=int(len(Zo)),
                      cos_with_pc1=abs(float(d @ pc1)), pc1_share=pc1_share,
                      fraction_heldout=f_out, fiber_dim=fd,
                      pr_upper_bound=float(1.0 / pc1_share ** 2),
                      isotropic_expectation=1.0 / Z.shape[1])
        print(f"  {aa}: |cos(ordering dir, PC1)|={pc[aa]['cos_with_pc1']:.3f}  "
              f"PC1 share={pc1_share:.3f}  held-out share={f_out:.3f}  "
              f"fiber_dim={fd:.2f}  PR bound from PC1 alone "
              f"<= {pc[aa]['pr_upper_bound']:.2f}"
              if fd else f"  {aa}: PC1 share={pc1_share:.3f}")
    meta["ordering_principal_axis"] = pc

    # -------------------------------------------------------------- step 5
    print("\n=== step 5: does any Part A rate need correcting?")
    # Part A steered LEU, VAL and MET. None of them is in SYMMETRIC_SWAPS and
    # none has an entry in SWAP_PERIODIC_CHI, so no relabelling of theirs
    # leaves the molecule unchanged and no reported rotamer change can have
    # been a degenerate relabel. That is derived from the tables rather than
    # asserted, and then checked row by row against the actual sweeps.
    corr = dict(symmetric_types=sorted(SYMMETRIC_SWAPS),
                periodic_chi_types=sorted(SWAP_PERIODIC_CHI),
                part_a_steered=[], affected=[], n_checked=0, n_relabels=0)
    for s in a.sweeps:
        if not Path(s).exists():
            continue
        t = pd.read_parquet(s)
        t = t[(t.frame == "canonical") & (t.condition == "edit")]
        for aa, g in t.groupby("native_aa"):
            corr["part_a_steered"].append(aa)
            changed = g[(g.decoded_rotamer != g.native_rotamer)
                        & (g.decoded_rotamer != "") & (g.alpha != 0)]
            corr["n_checked"] += int(len(changed))
            if aa in SWAP_PERIODIC_CHI:
                corr["affected"].append(aa)
                n = sum(SY.degenerate_equivalent(
                    aa, r.native_rotamer, r.decoded_rotamer,
                    [r.chi1_native, r.chi2_native, np.nan, np.nan],
                    [r.chi1, r.chi2, np.nan, np.nan])
                    for _, r in changed.iterrows())
                corr["n_relabels"] += int(n)
    corr["part_a_steered"] = sorted(set(corr["part_a_steered"]))
    corr["correction_needed"] = bool(corr["n_relabels"] > 0)
    meta["part_a_correction"] = corr
    print(f"  Part A steered: {corr['part_a_steered']}")
    print(f"  of those, types with a degenerate chi: "
          f"{corr['affected'] or 'none'}")
    print(f"  rotamer changes checked: {corr['n_checked']:,}; "
          f"degenerate relabels found: {corr['n_relabels']}")
    print(f"  correction to Part A needed: {corr['correction_needed']}")

    Path(a.meta).write_text(json.dumps(meta, indent=1, default=str))
    print(f"\nwrote {a.meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
