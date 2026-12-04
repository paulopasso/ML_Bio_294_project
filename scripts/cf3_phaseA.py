"""Phase A: what does the J^T chemistry intervention actually damage?

A1  re-measure the H-bond change under the validated angular definition and
    decompose it: bb-bb / bb-sc / sc-sc, buried/exposed, targeted/untargeted,
    lost/formed, with geometry (distance and angle) not only counts.
A2  objective-independent structural quality.
A3  unintended backbone movement, and the hybrid that isolates it.

All of this is re-analysis of results/cf/cf1_structures.npz. No new decodes.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

import cf_hbond as H                                           # noqa: E402
from a4_projection import contacts, geom as covalent_geom      # noqa: E402
from a4_placement import hyd_rsa                               # noqa: E402
from exp_correction_noise import measure                       # noqa: E402
from laprot.constants import ATOM37_INDEX as A37               # noqa: E402
from laprot.encoder import _add_paths                          # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc                # noqa: E402

iN, iCA, iC, iO = (A37[a] for a in ("N", "CA", "C", "O"))
BB = [iN, iCA, iC, iO]
RNG = np.random.default_rng(71)
ARMS = ["p0", "jt5", "jt10", "jt20", "jt30", "jt40", "rand30", "hybrid"]
OUT = {}


def boot(x, n=4000):
    x = np.asarray(x, float)
    b = np.array([x[RNG.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return b.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def rep(x, label, unit=""):
    m, lo, hi = boot(x)
    print(f"    {label}: {m:+.4f}{unit} 95% CI [{lo:+.4f}, {hi:+.4f}]")
    return dict(mean=round(float(m), 4), lo=round(float(lo), 4),
                hi=round(float(hi), 4))


def main():
    d = dict(np.load("results/cf/cf1_structures.npz", allow_pickle=True))
    n = int(d["n"])
    import audit_structural as AS
    sg = np.load("results/sidechain_geometry.npy", allow_pickle=True).item()

    print("=== Phase A: the anatomy of the damage ===")
    print(f"{n} proteins (the Agent 4 / hb11 bank, hinoise_s0). "
          f"Unit of inference: the protein.")
    print(f"8 proteins is a small number of independent clusters and every "
          f"interval below reflects it.\n")

    # which residues did the intervention actually move? (targeted set)
    rows, bonds_by = [], {}
    sc_idx = [k for k in range(37) if k not in BB]

    def moved(b, arm, thresh=0.25):
        X0, X = d[f"p0_{b}_X"], d[f"{arm}_{b}_X"]
        aa = d[f"{arm}_{b}_aa"]
        am = rc.restype_atom37_mask[np.clip(aa, 0, 19)].astype(bool)
        mv = np.linalg.norm(X[:, sc_idx] - X0[:, sc_idx], axis=-1)
        msk = am[:, sc_idx]
        disp = np.where(msk.any(1),
                        (mv * msk).sum(1) / np.maximum(msk.sum(1), 1), 0)
        return set(np.flatnonzero(disp > thresh).tolist())

    # FIXED reference partition: the residues jt30 moves. Shared by every arm
    # so that targeted/untargeted means the same thing in every comparison.
    TGT = {b: moved(b, "jt30") for b in range(n)}

    for b in range(n):
        X0 = d[f"p0_{b}_X"]
        for arm in ARMS:
            X = d[f"{arm}_{b}_X"]
            aa = d[f"{arm}_{b}_aa"]
            am = rc.restype_atom37_mask[np.clip(aa, 0, 19)].astype(bool)
            rsa = AS.sasa_rsa(X, am, aa, f"cf3_{arm}_{b}")
            sc, msk = sc_idx, am[:, sc_idx]
            tgt = TGT[b]

            bl = H.hbonds(X, am, aa, rsa=rsa)
            bonds_by[(arm, b)] = H.bond_set(bl)
            s = H.summarise(bl, len(aa), targeted=tgt)

            cg = covalent_geom(torch.tensor(X, dtype=torch.float32),
                               torch.tensor(am), len(aa))
            lg = contacts(X, am, aa, f"cf3l_{arm}_{b}")
            hr = hyd_rsa(X, aa)
            ms = {k: v for k, v in (measure(X, aa) or {}).items()
                  if np.isscalar(v) and k in ("surf_ratio", "largest_patch",
                                              "n_patches_ge3", "mean_rsa")}
            # backbone movement
            bbr = float(np.sqrt(((X[:, BB] - X0[:, BB]) ** 2).sum(-1).mean()))
            car = float(np.sqrt(((X[:, iCA] - X0[:, iCA]) ** 2).sum(-1).mean()))
            nor = float(np.sqrt(((X[:, [iN, iC, iO]]
                                  - X0[:, [iN, iC, iO]]) ** 2)
                                .sum(-1).mean()))
            scr = float(np.sqrt((((X[:, sc] - X0[:, sc]) ** 2).sum(-1)
                                 * msk).sum() / max(msk.sum(), 1)))
            rows.append(dict(arm=arm, prot=b, n_targeted=len(tgt), **s,
                             legacy_hb=lg["n_hbond"],
                             unsat=lg["n_unsat_buried"],
                             salt=lg["n_saltbridge"],
                             clash=cg["clash"], cn_bad=cg["cn_bad"],
                             cn_sd=cg["cn_sd"], **hr, **ms,
                             rmsd_bb=bbr, rmsd_ca=car, rmsd_nco=nor,
                             rmsd_sc=scr))
    t = pd.DataFrame(rows)
    t.to_parquet("results/cf/cf3_phaseA.parquet")

    # ---- A1: the re-measurement ----------------------------------------
    print("(A1) the headline, re-measured\n")
    piv = t.pivot_table(index="arm", values=["hb_total", "hb_bb-bb",
                                             "hb_bb-sc", "hb_sc-sc",
                                             "legacy_hb", "surf_ratio"],
                        sort=False).reindex(ARMS)
    base = piv.loc["p0"]
    pct = ((piv / base - 1) * 100).round(1)
    pct["surf_gain"] = (piv.surf_ratio - base.surf_ratio).round(4)
    print("percent change from p0 (surf_gain is absolute):")
    print(pct[["hb_total", "hb_bb-bb", "hb_bb-sc", "hb_sc-sc", "legacy_hb",
               "surf_gain"]].to_string())

    j30 = t[t.arm == "jt30"].set_index("prot").sort_index()
    p0 = t[t.arm == "p0"].set_index("prot").sort_index()
    print("\n  at Agent 4's operating point (jt30), paired over proteins:")
    recs = {}
    for k, lab in [("legacy_hb", "LEGACY side-chain contact metric"),
                   ("hb_total", "angular H-bonds, TOTAL"),
                   ("hb_bb-bb", "  of which backbone-backbone"),
                   ("hb_bb-sc", "  of which backbone-side-chain"),
                   ("hb_sc-sc", "  of which side-chain-side-chain")]:
        v = (j30[k] - p0[k]) / p0[k] * 100
        recs[k] = rep(v.to_numpy(), f"{lab:<36s}", "%")
    OUT["A1_pct_change_jt30"] = recs

    leg = recs["legacy_hb"]["mean"]
    tot = recs["hb_total"]["mean"]
    print(f"\n    the legacy metric says {leg:+.1f}%; the validated "
          f"definition says {tot:+.1f}%")
    verdict = ("A-H1 SUPPORTED" if abs(tot) < 20 and abs(leg) >= 25
               else "A-H1 NOT SUPPORTED")
    print(f"    pre-registered test (|total| < 20% while legacy >= 25%): "
          f"{verdict}")
    OUT["A_H1_verdict"] = verdict

    # buried/exposed and targeted/untargeted
    print("\n  where the losses fall (jt30 vs p0, % change):")
    for k in ("hb_buried", "hb_exposed", "hb_targeted", "hb_untargeted"):
        v = (j30[k] - p0[k]) / p0[k].replace(0, np.nan) * 100
        recs[k] = rep(v.dropna().to_numpy(), f"{k:<36s}", "%")
    print(f"    residues the intervention actually moved: "
          f"{j30.n_targeted.mean():.1f} of {len(d['p0_0_aa'])} "
          f"(side-chain displacement > 0.25 A)")
    OUT["A1_localisation"] = {k: recs[k] for k in
                              ("hb_buried", "hb_exposed", "hb_targeted",
                               "hb_untargeted")}
    OUT["A1_n_targeted"] = round(float(j30.n_targeted.mean()), 2)

    # lost vs formed
    print("\n  lost vs newly formed bonds (set arithmetic, jt30 vs p0):")
    lost, formed = [], []
    for b in range(n):
        a0, a1 = bonds_by[("p0", b)], bonds_by[("jt30", b)]
        lost.append(len(a0 - a1) / max(len(a0), 1) * 100)
        formed.append(len(a1 - a0) / max(len(a0), 1) * 100)
    OUT["A1_lost_pct"] = rep(lost, "bonds lost (% of original)      ", "%")
    OUT["A1_formed_pct"] = rep(formed, "bonds newly formed (% of orig.) ", "%")

    print("\n  geometry of the surviving bonds (not just counts):")
    for k in ("hb_mean_dist", "hb_mean_angle"):
        print(f"    {k}: p0 {p0[k].mean():.3f} -> jt30 {j30[k].mean():.3f}")
    OUT["A1_geometry"] = dict(
        p0_dist=round(float(p0.hb_mean_dist.mean()), 3),
        jt30_dist=round(float(j30.hb_mean_dist.mean()), 3),
        p0_angle=round(float(p0.hb_mean_angle.mean()), 2),
        jt30_angle=round(float(j30.hb_mean_angle.mean()), 2))

    # ---- A2: objective-independent quality ------------------------------
    print("\n(A2) objective-independent structural quality")
    q = t.pivot_table(index="arm", values=["clash", "cn_bad", "cn_sd",
                                           "unsat", "salt", "exp_hyd_sasa",
                                           "largest_patch"],
                      sort=False).reindex(ARMS)
    print(q.round(4).to_string())
    print("\n  jt30 vs p0, paired:")
    a2 = {}
    for k in ("clash", "cn_bad", "unsat", "salt"):
        a2[k] = rep((j30[k] - p0[k]).to_numpy(), f"{k:<36s}")
    OUT["A2"] = a2
    indep_ok = (abs(a2["clash"]["mean"]) < 0.01 and
                abs(a2["cn_bad"]["mean"]) < 0.05)
    print(f"\n    A-H2 (damage concentrated in objective-adjacent terms): "
          f"{'SUPPORTED' if indep_ok else 'NOT SUPPORTED'}")
    OUT["A_H2_verdict"] = "SUPPORTED" if indep_ok else "NOT SUPPORTED"

    # ---- A3: backbone movement ------------------------------------------
    print("\n(A3) does the backbone move? Ca is pinned; N/C/O are decoded.")
    r = t.pivot_table(index="arm", values=["rmsd_ca", "rmsd_nco", "rmsd_bb",
                                           "rmsd_sc"], sort=False).reindex(ARMS)
    print(r.round(4).to_string())
    print(f"\n    Ca RMSD at jt30 = {j30.rmsd_ca.mean():.2e} A "
          f"(pinned, must be ~0)")
    print(f"    N/C/O RMSD at jt30 = {j30.rmsd_nco.mean():.4f} A "
          f"(decoded, free to move)")
    print(f"    side-chain RMSD at jt30 = {j30.rmsd_sc.mean():.4f} A")
    OUT["A3_rmsd"] = dict(ca=float(f"{j30.rmsd_ca.mean():.3e}"),
                          nco=round(float(j30.rmsd_nco.mean()), 4),
                          sc=round(float(j30.rmsd_sc.mean()), 4))

    hy = t[t.arm == "hybrid"].set_index("prot").sort_index()
    print("\n    the hybrid (jt30 side chains on p0's backbone) isolates it:")
    for k, lab in [("hb_total", "total angular H-bonds"),
                   ("hb_bb-bb", "backbone-backbone"),
                   ("surf_ratio", "surf_ratio (the objective)")]:
        dj = (j30[k] - p0[k]).mean()
        dh = (hy[k] - p0[k]).mean()
        frac = (1 - dh / dj) * 100 if abs(dj) > 1e-9 else np.nan
        print(f"      {lab:<30s} jt30 {dj:+.4f}   hybrid {dh:+.4f}   "
              f"backbone's share {frac:.0f}%")
        OUT.setdefault("A3_hybrid", {})[k] = dict(
            jt30=round(float(dj), 4), hybrid=round(float(dh), 4),
            backbone_share_pct=(round(float(frac), 1)
                                if np.isfinite(frac) else None))
    print(f"      hybrid peptide-bond violations: "
          f"{int(d['hybrid_bad_bonds'])} (diagnostic only, not a valid protein)")

    json.dump(OUT, open("results/cf/cf3_phaseA.json", "w"), indent=2,
              default=str)
    print("\nwrote results/cf/cf3_phaseA.json")


if __name__ == "__main__":
    main()
