"""Phase B, free part: can we manipulate kappa WITHOUT changing the map's
accuracy?

FINDINGS §3 attributed ~85% of the J^T-over-J^+ gap to conditioning, but that
was OBSERVATIONAL -- it stratified by kappa, it did not move it. Phase B moves
it. This script runs the part that needs no decodes, because it decides whether
the causal test is identifiable at all:

  B-H2 is the confound. Flooring the singular values changes kappa, but it also
  changes how well the map predicts z_can. If every gap change tracks held-out
  R^2 rather than kappa, conditioning and accuracy are not separable with this
  map and no amount of decoding will separate them.

Arms: orig | floor_s (post-hoc SVD flooring, singular vectors untouched) |
refit_c (ridge path, conditioning constrained at fit time).

The decode-free proxy for the gap is the GAIN RATIO gain(J^T)/gain(J^+), which
in the previous round tracked the decoded hit-rate ordering closely (FINDINGS
§3). It is a proxy and is labelled as one.
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from laprot.knob import RAW, CAN, FrameMap  # noqa: E402

RC = [f"R{a}{b}" for a in range(3) for b in range(3)]
FLOORS = [0.02, 0.05, 0.1, 0.2, 0.5]
RIDGES = [1.0, 10.0, 100.0, 1000.0]
RNG = np.random.default_rng(21)
OUT = {}


def floor_jac(J, s):
    """Floor singular values at s * sigma_max; singular vectors unchanged."""
    U, S, Vt = np.linalg.svd(J)
    return (U * np.maximum(S, s * S[0])) @ Vt


def gain_stats(Js, axes):
    """gain(J^T) and gain(J^+) per unit raw norm, averaged over axes."""
    gT, gP, kap = [], [], []
    for J in Js:
        G = J.T @ J
        Gi = np.linalg.inv(G)
        sv = np.linalg.svd(J, compute_uv=False)
        kap.append(sv[0] / sv[-1])
        for d in axes:
            Jtd = J.T @ d
            v = Jtd / np.linalg.norm(Jtd)
            gT.append(abs(float(d @ (J @ v))))
            vp = Gi @ Jtd
            n = np.linalg.norm(vp)
            if n > 0:
                gP.append(abs(float(d @ (J @ (vp / n)))))
    return float(np.mean(gT)), float(np.mean(gP)), float(np.median(kap))


def r2(fm, t, Js=None):
    """Held-out R^2 of the map on test proteins. If Js given, use those
    Jacobians in place of the map's own (to score a floored map)."""
    te = t[t.split == "test"]
    zr = te[RAW].to_numpy(float)
    zc = te[CAN].to_numpy(float)
    rm = te[RC].to_numpy(float)
    if Js is None:
        pred = fm(zr, rm)
    else:
        # reconstruct the affine part the map applies, then substitute J:
        # z_can = J(R) z_raw + b(R); recover b(R) as fm(0, R).
        b = fm(np.zeros_like(zr), rm)
        pred = np.einsum("nij,nj->ni", Js, zr) + b
    return 1 - ((zc - pred) ** 2).sum() / ((zc - zc.mean(0)) ** 2).sum()


def main():
    t = pd.read_parquet("results/canon_frames.parquet")
    sp = pd.read_parquet("results/hb/hb_split.parquet")
    t["split"] = t.pid.map(sp.split)
    tr = t[t.split == "train"]
    te = t[t.split == "test"]

    fm = FrameMap(tr[RAW].to_numpy(float), tr[RC].to_numpy(float),
                  tr[CAN].to_numpy(float), alpha=1.0)
    Rte = te[RC].to_numpy(float)
    Js0 = np.stack([fm.jac(r) for r in Rte])

    # concept axes from train, as everywhere else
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
    print(f"{len(Js0)} test residues, {len(axes)} concept axes")

    rows = []
    gT, gP, kap = gain_stats(Js0, axes)
    rows.append(dict(arm="orig", knob=np.nan, kappa_med=kap,
                     gain_JT=gT, gain_Jp=gP, ratio=gT / gP,
                     r2=r2(fm, t)))

    print("\n(a) POST-HOC SPECTRAL FLOORING (singular vectors unchanged)")
    for s in FLOORS:
        Js = np.stack([floor_jac(J, s) for J in Js0])
        gT, gP, kap = gain_stats(Js, axes)
        rows.append(dict(arm="floor", knob=s, kappa_med=kap, gain_JT=gT,
                         gain_Jp=gP, ratio=gT / gP, r2=r2(fm, t, Js)))

    print("\n(b) RIDGE PATH (conditioning constrained at fit time)")
    for a in RIDGES:
        fma = FrameMap(tr[RAW].to_numpy(float), tr[RC].to_numpy(float),
                       tr[CAN].to_numpy(float), alpha=a)
        Js = np.stack([fma.jac(r) for r in Rte])
        gT, gP, kap = gain_stats(Js, axes)
        rows.append(dict(arm="refit", knob=a, kappa_med=kap, gain_JT=gT,
                         gain_Jp=gP, ratio=gT / gP, r2=r2(fma, t)))

    df = pd.DataFrame(rows)
    df.to_parquet("results/hb/hb9_conditioning.parquet")
    print("\n=== Phase B free part: does kappa move without moving R^2? ===")
    print("ratio = gain(J^T)/gain(J^+): the decode-free proxy for the gap.")
    print("A CAUSAL conditioning story needs ratio -> 1 as kappa falls,")
    print("with R^2 roughly FLAT. If R^2 moves with it, the two are")
    print("inseparable with this map.\n")
    print(df.round(4).to_string(index=False))

    OUT["table"] = df.round(4).to_dict("records")
    # correlations across the floor arm only (where R^2 should be most stable)
    fl = df[df.arm == "floor"]
    OUT["floor_kappa_range"] = [round(float(fl.kappa_med.min()), 3),
                                round(float(fl.kappa_med.max()), 3)]
    OUT["floor_ratio_range"] = [round(float(fl.ratio.min()), 3),
                                round(float(fl.ratio.max()), 3)]
    OUT["floor_r2_range"] = [round(float(fl.r2.min()), 4),
                             round(float(fl.r2.max()), 4)]
    OUT["orig_ratio"] = round(float(df[df.arm == "orig"].ratio.iloc[0]), 4)
    OUT["orig_r2"] = round(float(df[df.arm == "orig"].r2.iloc[0]), 4)
    OUT["orig_kappa"] = round(float(df[df.arm == "orig"].kappa_med.iloc[0]), 3)

    print(f"\nflooring moves median kappa {OUT['floor_kappa_range'][1]:.2f} "
          f"-> {OUT['floor_kappa_range'][0]:.2f} "
          f"(orig {OUT['orig_kappa']:.2f})")
    print(f"  and the gap proxy {OUT['floor_ratio_range'][1]:.3f} -> "
          f"{OUT['floor_ratio_range'][0]:.3f} (orig {OUT['orig_ratio']:.3f})")
    print(f"  while held-out R^2 goes {OUT['floor_r2_range'][1]:.4f} -> "
          f"{OUT['floor_r2_range'][0]:.4f} (orig {OUT['orig_r2']:.4f})")

    json.dump(OUT, open("results/hb/hb9_conditioning.json", "w"), indent=2)
    print("\nwrote results/hb/hb9_conditioning.json")


if __name__ == "__main__":
    main()
