"""Stage 1: what the fitted frame map's geometry is, with zero decodes.

Tests pre-registered P1 (flatness/holonomy), P2 (J^T = G J^+), P5 (class
separation vs alpha) and P7 (conditioning / effective rank).

Everything here is linear algebra on `results/canon_frames.parquet` and the
ridge-fitted bilinear map; nothing is decoded, so none of it is evidence about
decoded structure. P5 in particular is partly circular by construction and is
used only to triage.
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from laprot.knob import RAW, CAN, FrameMap  # noqa: E402

RC = [f"R{a}{b}" for a in range(3) for b in range(3)]
ALPHAS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
RNG = np.random.default_rng(0)
OUT = {}


def frac_power(G, a):
    """G^-a for symmetric positive-definite G, via eigendecomposition."""
    w, V = np.linalg.eigh(G)
    w = np.maximum(w, 1e-12)
    return (V * w ** (-a)) @ V.T


def main():
    t = pd.read_parquet("results/canon_frames.parquet")
    print(f"{len(t)} residues, {t.pid.nunique()} proteins, "
          f"{t.aa3.nunique()} residue types")

    # ---- protein-grouped split, fixed here and reused by every later stage ---
    pids = np.sort(t.pid.unique())
    RNG.shuffle(pids)
    n = len(pids)
    split = {p: "train" for p in pids[: int(0.6 * n)]}
    split.update({p: "val" for p in pids[int(0.6 * n): int(0.8 * n)]})
    split.update({p: "test" for p in pids[int(0.8 * n):]})
    t["split"] = t.pid.map(split)
    pd.Series(split).rename("split").to_frame().to_parquet(
        "results/hb/hb_split.parquet")
    print("split proteins:", {k: int((t.split == k).sum()) for k in
                              ("train", "val", "test")}, "residues")

    tr = t[t.split == "train"]
    fm = FrameMap(tr[RAW].to_numpy(float), tr[RC].to_numpy(float),
                  tr[CAN].to_numpy(float), alpha=1.0)

    # held-out R^2 of the map itself, for the record
    for s in ("train", "val", "test"):
        d = t[t.split == s]
        pred = fm(d[RAW].to_numpy(float), d[RC].to_numpy(float))
        zc = d[CAN].to_numpy(float)
        r2 = 1 - ((zc - pred) ** 2).sum() / ((zc - zc.mean(0)) ** 2).sum()
        OUT[f"map_r2_{s}"] = round(float(r2), 4)
    print("frame-map R^2:", {k: v for k, v in OUT.items() if "map_r2" in k})

    # ------------------------------------------------ P7: conditioning / rank
    Rs = t[RC].to_numpy(float)
    Js = np.stack([fm.jac(r) for r in Rs])            # (N, 8, 8)
    sv = np.linalg.svd(Js, compute_uv=False)          # (N, 8)
    kappa = sv[:, 0] / sv[:, -1]
    # effective rank = exp(entropy of normalised spectrum)
    p = sv / sv.sum(1, keepdims=True)
    erank = np.exp(-(p * np.log(p + 1e-300)).sum(1))
    OUT["P7_kappa_median"] = round(float(np.median(kappa)), 3)
    OUT["P7_kappa_p95"] = round(float(np.percentile(kappa, 95)), 3)
    OUT["P7_kappa_max"] = round(float(kappa.max()), 3)
    OUT["P7_erank_median"] = round(float(np.median(erank)), 3)
    OUT["P7_erank_min"] = round(float(erank.min()), 3)
    OUT["P7_smin_median"] = round(float(np.median(sv[:, -1])), 4)
    OUT["P7_min_abs_det"] = round(float(np.abs(np.linalg.det(Js)).min()), 6)
    print(f"P7  kappa(J): median {OUT['P7_kappa_median']}, "
          f"p95 {OUT['P7_kappa_p95']}, max {OUT['P7_kappa_max']}")
    print(f"P7  effective rank: median {OUT['P7_erank_median']}, "
          f"min {OUT['P7_erank_min']} (of 8)")

    # how much does J actually vary with R? (is the frame doing anything)
    Jm = Js.mean(0)
    rel_var = np.linalg.norm(Js - Jm, axis=(1, 2)) / np.linalg.norm(Jm)
    OUT["J_rel_variation_median"] = round(float(np.median(rel_var)), 4)
    print(f"    ‖J(R)-mean J‖/‖mean J‖: median "
          f"{OUT['J_rel_variation_median']}")

    # ------------------------------------- P2: J^T d == G J^+ d, and P1: loops
    idx = RNG.choice(len(Js), 400, replace=False)
    p2 = []
    for i in idx:
        J = Js[i]
        d = RNG.normal(size=8)
        G = J.T @ J
        p2.append(np.linalg.norm(J.T @ d - G @ (np.linalg.pinv(J) @ d))
                  / np.linalg.norm(J.T @ d))
    OUT["P2_max_rel_err"] = float(f"{max(p2):.3e}")
    print(f"P2  max rel ‖J^T d - G J^+ d‖ = {OUT['P2_max_rel_err']}")

    # P1: holonomy of P_{i->j} = J_j^{-1} J_i around random closed loops
    hol = []
    comp = []
    for _ in range(400):
        k = RNG.integers(3, 7)                        # loop length
        loop = RNG.choice(len(Js), k, replace=False)
        H = np.eye(8)
        for a, b in zip(loop, np.roll(loop, -1)):     # closes the loop
            H = np.linalg.solve(Js[b], Js[a]) @ H
        hol.append(np.linalg.norm(H - np.eye(8)) / np.sqrt(8))
        # composition: P_{i->k} vs P_{j->k} P_{i->j}
        i, j, kk = loop[0], loop[1], loop[2]
        direct = np.linalg.solve(Js[kk], Js[i])
        chain = np.linalg.solve(Js[kk], Js[j]) @ np.linalg.solve(Js[j], Js[i])
        comp.append(np.linalg.norm(direct - chain) / np.linalg.norm(direct))
    OUT["P1_max_holonomy_dev"] = float(f"{max(hol):.3e}")
    OUT["P1_max_composition_err"] = float(f"{max(comp):.3e}")
    print(f"P1  max holonomy ‖H-I‖/sqrt(8) over 400 loops = "
          f"{OUT['P1_max_holonomy_dev']}")
    print(f"P1  max composition error = {OUT['P1_max_composition_err']}")

    # is the connection metric-compatible (unitary), as HilbNets assume?
    uni = []
    for i in idx[:200]:
        for j in idx[200:400][:1]:
            P = np.linalg.solve(Js[j], Js[i])
            uni.append(np.linalg.norm(P.T @ P - np.eye(8)) / np.sqrt(8))
    OUT["unitarity_dev_median"] = round(float(np.median(uni)), 4)
    print(f"    median ‖PᵀP - I‖/sqrt(8) = {OUT['unitarity_dev_median']} "
          f"(0 would mean HilbNets' unitary assumption holds)")

    # ------------------------- P5: class separation vs alpha, in canon space
    # d_can = within-type difference of rotamer class means, fitted on TRAIN.
    rows = []
    for aa, g in t.groupby("aa3"):
        gtr = g[g.split == "train"]
        states = sorted(gtr.rotamer.dropna().unique())
        if len(states) < 2:
            continue
        for a_s, b_s in [(x, y) for x in states for y in states if x < y]:
            A = gtr[gtr.rotamer == a_s][CAN].to_numpy(float)
            B = gtr[gtr.rotamer == b_s][CAN].to_numpy(float)
            if len(A) < 5 or len(B) < 5:
                continue
            d_can = B.mean(0) - A.mean(0)
            d_can /= np.linalg.norm(d_can)
            # evaluate separation on TEST residues of this type
            gte = t[(t.aa3 == aa) & (t.split == "test")]
            Ate = gte[gte.rotamer == a_s]
            Bte = gte[gte.rotamer == b_s]
            if len(Ate) < 3 or len(Bte) < 3:
                continue
            gte2 = pd.concat([Ate, Bte])
            Zr = gte2[RAW].to_numpy(float)
            lab = (gte2.rotamer == b_s).to_numpy()      # True = class B
            for lbl, arm in [("raw", None)] + [(f"a{a:g}", a) for a in ALPHAS]:
                # (1) gain: canonical-axis displacement per unit RAW norm.
                #     Class-independent by construction -- v depends only on
                #     J(R) and d_can, never on the residue's own class.
                # (2) sep: how well v discriminates the two rotamer classes
                #     in RAW space, in pooled-sd units (the repo's sigma).
                gains, projs = [], []
                for (_, r), zr in zip(gte2.iterrows(), Zr):
                    J = fm.jac(r[RC].to_numpy(float))
                    if arm is None:
                        v = d_can.copy()                # raw: no pullback
                    else:
                        v = frac_power(J.T @ J, arm) @ (J.T @ d_can)
                    v /= np.linalg.norm(v)
                    gains.append(float(d_can @ (J @ v)))
                    projs.append(float(v @ zr))
                projs = np.array(projs)
                pa, pb = projs[~lab], projs[lab]
                sd = np.sqrt(((len(pa) - 1) * pa.var(ddof=1)
                              + (len(pb) - 1) * pb.var(ddof=1))
                             / max(len(pa) + len(pb) - 2, 1))
                rows.append(dict(aa3=aa, a=a_s, b=b_s, arm=lbl,
                                 n=len(gte2),
                                 gain=float(np.mean(gains)),
                                 sep=float(abs(pb.mean() - pa.mean())
                                           / (sd + 1e-12))))
    sep = pd.DataFrame(rows)
    sep.to_parquet("results/hb/hb1_separation.parquet")
    agg = (sep.groupby("arm")
              .apply(lambda g: pd.Series(
                  dict(gain=np.average(g.gain, weights=g.n),
                       sep=np.average(g.sep, weights=g.n))),
                  include_groups=False)
              .reset_index())
    order = ["raw"] + [f"a{a:g}" for a in ALPHAS]
    agg = agg.set_index("arm").loc[order].reset_index()
    print("\nP5  test residues, direction fitted on train proteins only")
    print("    gain = canonical-axis displacement per unit RAW latent norm")
    print("    sep  = rotamer class separation along v, in RAW space (sigma)")
    print(agg.to_string(index=False))
    OUT["P5_gain"] = {r.arm: round(float(r.gain), 4) for r in agg.itertuples()}
    OUT["P5_sep"] = {r.arm: round(float(r.sep), 4) for r in agg.itertuples()}
    OUT["P5_n_cells"] = int(sep.groupby(["aa3", "a", "b"]).ngroups)

    with open("results/hb/hb1_algebra.json", "w") as f:
        json.dump(OUT, f, indent=2)
    print("\nwrote results/hb/hb1_algebra.json")


if __name__ == "__main__":
    main()
