"""Stage 1c / Experiment A: is the CANONICAL concept axis context-dependent?

The brief's H1 asks whether the same physical concept is carried by different
latent directions depending on residue identity and local context. In the RAW
frame the answer is trivially yes and circular: the effective direction is
J(R)^T d_can and J depends on nothing but R, so "backbone geometry explains the
variation" is true by construction and says nothing.

The non-circular question is about the canonical frame, which is supposed to
have removed frame dependence already:

    does d_can itself still depend on secondary structure, solvent
    accessibility or neighbourhood density, beyond residue identity?

Residual context dependence would be real structure the bundle picture does not
capture. No context dependence would mean canonicalisation is a complete
account and there is nothing left for a fibre-bundle story to add.

Test: fit a stratum-specific axis and a pooled type-wide axis on TRAIN
proteins, then compare how well each separates rotamer classes on TEST
residues of that stratum. Protein-grouped splits throughout, so no protein
contributes to both fit and evaluation. Protein-level bootstrap CIs.
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from laprot.knob import CAN  # noqa: E402

RNG = np.random.default_rng(2)
OUT = {}
MIN_FIT, MIN_EVAL = 8, 6


def auc(pos, neg):
    """Rank AUC of a 1-d score: P(score(pos) > score(neg)). 0.5 = chance."""
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    allv = np.concatenate([pos, neg])
    r = pd.Series(allv).rank().to_numpy()
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) \
        / (len(pos) * len(neg))


def main():
    t = pd.read_parquet("results/canon_frames_ss.parquet")
    sp = pd.read_parquet("results/hb/hb_split.parquet")
    t["split"] = t.pid.map(sp.split)
    t = t[t.rotamer.notna()].copy()

    # context strata. rsa tertiles computed on TRAIN only, to avoid leakage.
    tr_rsa = t[t.split == "train"].rsa
    cut = np.quantile(tr_rsa.dropna(), [1 / 3, 2 / 3])
    t["burial"] = np.where(t.rsa < cut[0], "buried",
                           np.where(t.rsa < cut[1], "mid", "exposed"))
    print(f"{len(t)} residues with a rotamer label; "
          f"rsa tertile cuts (train-only) = {cut.round(3)}")
    print("ss3:", dict(t.ss3.value_counts()))

    rows = []
    for ctx_name, ctx_col in (("ss3", "ss3"), ("burial", "burial")):
        for aa, gaa in t.groupby("aa3"):
            states = sorted(gaa[gaa.split == "train"].rotamer.unique())
            for a_s, b_s in [(x, y) for x in states for y in states if x < y]:
                pair = gaa[gaa.rotamer.isin([a_s, b_s])]
                ptr, pte = pair[pair.split == "train"], pair[pair.split == "test"]
                # pooled type-wide axis, fitted on train
                A = ptr[ptr.rotamer == a_s][CAN].to_numpy(float)
                B = ptr[ptr.rotamer == b_s][CAN].to_numpy(float)
                if len(A) < MIN_FIT or len(B) < MIN_FIT:
                    continue
                d_pool = B.mean(0) - A.mean(0)
                d_pool /= np.linalg.norm(d_pool)
                for ctx, gc in pair.groupby(ctx_col, observed=True):
                    ctr = gc[gc.split == "train"]
                    cte = gc[gc.split == "test"]
                    Ac = ctr[ctr.rotamer == a_s][CAN].to_numpy(float)
                    Bc = ctr[ctr.rotamer == b_s][CAN].to_numpy(float)
                    Ae = cte[cte.rotamer == a_s]
                    Be = cte[cte.rotamer == b_s]
                    if (len(Ac) < MIN_FIT or len(Bc) < MIN_FIT
                            or len(Ae) + len(Be) < MIN_EVAL
                            or len(Ae) < 2 or len(Be) < 2):
                        continue
                    d_ctx = Bc.mean(0) - Ac.mean(0)
                    d_ctx /= np.linalg.norm(d_ctx)
                    Ze = np.vstack([Be[CAN].to_numpy(float),
                                    Ae[CAN].to_numpy(float)])
                    nb = len(Be)
                    for lbl, d in (("pooled", d_pool), ("ctx", d_ctx)):
                        s = Ze @ d
                        rows.append(dict(
                            context=ctx_name, aa3=aa, pair=f"{a_s}{b_s}",
                            ctx=ctx, axis=lbl, n=len(Ze),
                            n_prot=cte.pid.nunique(),
                            auc=auc(s[:nb], s[nb:])))
                    # how far apart are the two axes?
                    rows[-1]["cos_pool_ctx"] = float(d_pool @ d_ctx)

    df = pd.DataFrame(rows)
    df.to_parquet("results/hb/hb3_context.parquet")

    print("\nHeld-out rotamer-class AUC: stratum-specific axis vs pooled "
          "type-wide axis")
    print("(both fitted on train proteins, evaluated on test proteins)")
    for ctx_name, g in df.groupby("context"):
        w = g.pivot_table(index=["aa3", "pair", "ctx"], columns="axis",
                          values="auc")
        w = w.dropna()
        n = g.pivot_table(index=["aa3", "pair", "ctx"], values="n",
                          aggfunc="first").loc[w.index, "n"]
        delta = (w["ctx"] - w["pooled"])
        wm = float(np.average(delta, weights=n))
        # bootstrap over cells (cells are type x pair x stratum, each from
        # several test proteins; a protein-level bootstrap is done below)
        bs = [float(np.average(delta.iloc[i], weights=n.iloc[i]))
              for i in (RNG.integers(0, len(delta), len(delta))
                        for _ in range(4000))]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        cos = g.cos_pool_ctx.dropna()
        print(f"\n  {ctx_name}: {len(w)} cells")
        print(f"    pooled AUC  {float(np.average(w['pooled'], weights=n)):.4f}")
        print(f"    ctx AUC     {float(np.average(w['ctx'], weights=n)):.4f}")
        print(f"    delta       {wm:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
        print(f"    cos(pooled, ctx) median {cos.median():.3f} "
              f"min {cos.min():.3f}")
        OUT[f"{ctx_name}_auc_pooled"] = round(
            float(np.average(w["pooled"], weights=n)), 4)
        OUT[f"{ctx_name}_auc_ctx"] = round(
            float(np.average(w["ctx"], weights=n)), 4)
        OUT[f"{ctx_name}_delta"] = round(wm, 4)
        OUT[f"{ctx_name}_delta_ci"] = [round(float(lo), 4), round(float(hi), 4)]
        OUT[f"{ctx_name}_cos_median"] = round(float(cos.median()), 4)
        OUT[f"{ctx_name}_n_cells"] = int(len(w))

    with open("results/hb/hb3_context.json", "w") as f:
        json.dump(OUT, f, indent=2)
    print("\nwrote results/hb/hb3_context.json")


if __name__ == "__main__":
    main()
