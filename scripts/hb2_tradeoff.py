"""Stage 1b: the exact gain/alignment trade-off, and whether conditioning
explains it.

Two questions the pre-registration needs answered before any decode:

  1. The alpha family trades *gain* (canonical displacement per unit raw norm)
     against *alignment* (angle between the achieved displacement and the
     concept axis). alpha=1 is exactly aligned by construction; alpha=0
     maximises gain by Cauchy-Schwarz. Quantify both, so P3/P4 become a
     prediction about which one the decoder cares about.

  2. P7 found a heavy conditioning tail (median kappa 5 but p95 72). If the
     alpha effect lives only in that tail it is a numerical artefact, not a
     metric effect. Stratify by kappa and find out.
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from laprot.knob import RAW, CAN, FrameMap  # noqa: E402

RC = [f"R{a}{b}" for a in range(3) for b in range(3)]
ALPHAS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
RNG = np.random.default_rng(1)
OUT = {}


def frac_power(G, a):
    w, V = np.linalg.eigh(G)
    return (V * np.maximum(w, 1e-12) ** (-a)) @ V.T


def main():
    t = pd.read_parquet("results/canon_frames.parquet")
    sp = pd.read_parquet("results/hb/hb_split.parquet")
    t["split"] = t.pid.map(sp.split)
    tr = t[t.split == "train"]
    fm = FrameMap(tr[RAW].to_numpy(float), tr[RC].to_numpy(float),
                  tr[CAN].to_numpy(float), alpha=1.0)

    te = t[t.split == "test"]
    Rte = te[RC].to_numpy(float)
    Js = np.stack([fm.jac(r) for r in Rte])
    sv = np.linalg.svd(Js, compute_uv=False)
    kappa = sv[:, 0] / sv[:, -1]

    # concept axes: within-type rotamer class-mean differences, fitted on train
    axes = []
    for aa, g in tr.groupby("aa3"):
        st = sorted(g.rotamer.dropna().unique())
        for a_s, b_s in [(x, y) for x in st for y in st if x < y]:
            A = g[g.rotamer == a_s][CAN].to_numpy(float)
            B = g[g.rotamer == b_s][CAN].to_numpy(float)
            if len(A) < 5 or len(B) < 5:
                continue
            d = B.mean(0) - A.mean(0)
            axes.append(d / np.linalg.norm(d))
    axes = np.stack(axes)
    OUT["n_concept_axes"] = len(axes)
    print(f"{len(axes)} within-type concept axes, {len(Js)} test residues")

    rows = []
    for ji, (J, kp) in enumerate(zip(Js, kappa)):
        G = J.T @ J
        Gp = {a: frac_power(G, a) for a in ALPHAS}
        for ai, d in enumerate(axes):
            Jtd = J.T @ d
            for a in ALPHAS:
                v = Gp[a] @ Jtd
                nv = np.linalg.norm(v)
                if nv == 0:
                    continue
                v = v / nv
                Jv = J @ v
                gain = float(d @ Jv)                 # per unit raw norm
                cos = gain / (np.linalg.norm(Jv) + 1e-15)
                # raw norm needed to achieve a FIXED canonical displacement
                # of 1 along d  ->  this is the matched-canonical-norm budget
                cost = 1.0 / (abs(gain) + 1e-15)
                rows.append(dict(res=ji, axis=ai, alpha=a, kappa=kp,
                                 gain=gain, cos=cos, raw_cost=cost))
    df = pd.DataFrame(rows)
    df.to_parquet("results/hb/hb2_tradeoff.parquet")

    print("\n(a) gain / alignment trade-off, all test residues x axes")
    agg = df.groupby("alpha").agg(
        gain=("gain", "mean"), cos=("cos", "mean"),
        raw_cost=("raw_cost", "median")).reset_index()
    print(agg.to_string(index=False))
    OUT["gain"] = {f"{r.alpha:g}": round(float(r.gain), 4)
                   for r in agg.itertuples()}
    OUT["cos_alignment"] = {f"{r.alpha:g}": round(float(r.cos), 4)
                            for r in agg.itertuples()}
    OUT["raw_cost_matched_canon"] = {f"{r.alpha:g}": round(float(r.raw_cost), 4)
                                     for r in agg.itertuples()}

    print("\n(b) stratified by conditioning of J(R) -- is the alpha effect")
    print("    only in the ill-conditioned tail?")
    q = np.quantile(kappa, [0, .25, .5, .75, .9, 1.0])
    df["kbin"] = pd.cut(df.kappa, bins=np.unique(q), include_lowest=True)
    piv = df.pivot_table(index="kbin", columns="alpha", values="gain",
                         aggfunc="mean", observed=True)
    piv["ratio_a0_a1"] = piv[0.0] / piv[1.0]
    piv["n_res"] = df.groupby("kbin", observed=True).res.nunique()
    print(piv.round(4).to_string())
    OUT["gain_ratio_a0_over_a1_by_kappa"] = {
        str(i): round(float(v), 4) for i, v in piv.ratio_a0_a1.items()}

    lo = df[df.kappa <= np.quantile(kappa, .5)]
    OUT["gain_ratio_wellcond_half"] = round(
        float(lo[lo.alpha == 0].gain.mean() / lo[lo.alpha == 1].gain.mean()), 4)
    print(f"\n    gain ratio a0/a1 on the well-conditioned half "
          f"(kappa <= {np.quantile(kappa, .5):.2f}): "
          f"{OUT['gain_ratio_wellcond_half']}")

    # alignment is exactly 1 at alpha=1 by construction -- verify, since a
    # deviation would mean J is not invertible in practice
    OUT["cos_at_a1_min"] = round(float(df[df.alpha == 1].cos.min()), 6)
    print(f"    min alignment at alpha=1 = {OUT['cos_at_a1_min']} "
          f"(1.0 expected exactly; J^+ hits the axis by construction)")

    with open("results/hb/hb2_tradeoff.json", "w") as f:
        json.dump(OUT, f, indent=2, default=str)
    print("\nwrote results/hb/hb2_tradeoff.json")


if __name__ == "__main__":
    main()
