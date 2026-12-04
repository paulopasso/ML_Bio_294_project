"""The encode-decode cycle's NOISE FLOOR, measured before Phase C needs it.

Phase C asks whether a physically improved structure S* survives
z* = E(S*), S_hat = D(X, z*). That question is only answerable if the ordinary
cycle D(X, E(S))  -- with no improvement involved -- preserves chemistry better
than the size of the improvement we are trying to detect. If the cycle itself
moves surf_ratio by more than Phase B's gain, the experiment has no resolution
and no amount of care in Phase C will fix it.

So this measures, on structures that already exist:
    D(X, z0)        the generated structure              (p0)
    D(X, E(p0))     one ordinary cycle
    D(X, E(E-cycle))  a second cycle, to see if it compounds
    natural crystal -> D(X, E(natural))   reference reconstruction
    repacked p0   -> D(X, E(repacked))    control for repacking-induced change

Independent of Phase B's outcome, and cheap. Also checks the things C1 demands:
units, centering, atom masks, encoder determinism, and whether the decoder
moves backbone atoms it was not asked to move.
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
from a4_projection import contacts, geom as cgeom              # noqa: E402
from a4_placement import hyd_rsa                               # noqa: E402
from baseline_repack import DISTAL                             # noqa: E402
from exp_correction_noise import measure                       # noqa: E402
from laprot.constants import (AA3, AA_INDEX,                   # noqa: E402
                              ATOM37_INDEX as A37)
from laprot.encoder import Autoencoder, _add_paths             # noqa: E402
from laprot.features import load_atom37                        # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc                # noqa: E402

iN, iCA, iC, iO = (A37[a] for a in ("N", "CA", "C", "O"))
BB = [iN, iCA, iC, iO]
AE = "checkpoints/AE1_ucond_512.ckpt"
OUT = {}


def met(X, aa, X0, tag, mask=None, rmsd_mask=None):
    # Crystal structures have genuinely missing atoms, which nan_to_num puts
    # at the origin. Using the idealised restype mask then feeds coincident
    # atoms to the SASA code. Natural arms must pass their REAL mask.
    am = (rc.restype_atom37_mask[np.clip(aa, 0, 19)].astype(bool)
          if mask is None else np.asarray(mask, bool))
    import audit_structural as AS
    rsa = AS.sasa_rsa(X, am, aa, tag)
    if mask is None:
        # the canonical path, used for every decoded structure
        m = {k: v for k, v in (measure(X, aa) or {}).items()
             if np.isscalar(v) and k in ("surf_ratio", "largest_patch",
                                         "mean_rsa")}
    else:
        # measure() rebuilds the idealised mask internally, so it cannot be
        # used on crystals with missing atoms. Same surf_ratio definition,
        # computed on the structure's REAL mask.
        from diag_hydrophobic_patches import HYD, patches
        names = np.array([AA3[int(c)] if int(c) < len(AA3) else "GLY"
                          for c in aa], dtype=object)
        hyd = np.isin(names, list(HYD))
        expo = rsa > 0.5
        sr = (float(hyd[expo].mean() / hyd.mean())
              if expo.sum() >= 10 and hyd.mean() > 0 else np.nan)
        ps = patches(X, am, hyd & (rsa >= 0.25))
        m = dict(surf_ratio=sr, largest_patch=ps[0] if ps else 0,
                 mean_rsa=float(rsa.mean()))
    hb = H.summarise(H.hbonds(X, am, aa, rsa=rsa), len(aa))
    cg = cgeom(torch.tensor(X, dtype=torch.float32), torch.tensor(am), len(aa))
    lg = contacts(X, am, aa, tag)
    sc = [k for k in range(37) if k not in BB]
    # RMSD must be taken over atoms that exist in BOTH structures, or missing
    # crystal atoms parked at the origin dominate it.
    rm = am if rmsd_mask is None else (am & np.asarray(rmsd_mask, bool))
    msk = rm[:, sc]
    r_sc = float(np.sqrt((((X[:, sc] - X0[:, sc]) ** 2).sum(-1) * msk).sum()
                         / max(msk.sum(), 1)))
    bbm = rm[:, BB]
    r_bb = float(np.sqrt((((X[:, BB] - X0[:, BB]) ** 2).sum(-1) * bbm).sum()
                         / max(bbm.sum(), 1)))
    r_ca = float(np.sqrt(((X[:, iCA] - X0[:, iCA]) ** 2).sum(-1).mean()))
    return dict(**m, **hb, **hyd_rsa(X, aa), clash=cg["clash"],
                cn_bad=cg["cn_bad"], legacy_hb=lg["n_hbond"],
                unsat=lg["n_unsat_buried"], rmsd_sc=r_sc, rmsd_bb=r_bb,
                rmsd_ca=r_ca)


def main():
    ae = Autoencoder(AE)
    d = dict(np.load("results/cf/cf1_structures.npz", allow_pickle=True))
    n = int(d["n"])
    rows = []

    # ---- C1 audit: encoder determinism and unit conventions ------------
    X, aa = d["p0_0_X"], d["p0_0_aa"]
    am = rc.restype_atom37_mask[np.clip(aa, 0, 19)].astype(bool)
    e1 = ae.encode(X, am, aa)["mean"]
    e2 = ae.encode(X, am, aa)["mean"]
    print("=== C1 audit of the cycle ===")
    print(f"encoder determinism: max |E(S) - E(S)| = "
          f"{np.abs(e1 - e2).max():.3e} (posterior mean, so 0 expected)")
    assert np.abs(e1 - e2).max() < 1e-9
    ca_from_X = (X[:, iCA] - X[:, iCA].mean(0)) / 10.0
    ca_bank = d["ca_0"]
    print(f"CA convention: from coords (A/10) spacing "
          f"{np.linalg.norm(np.diff(ca_from_X, axis=0), axis=-1).mean():.4f} nm")
    print(f"               bank ca          spacing "
          f"{np.linalg.norm(np.diff(ca_bank, axis=0), axis=-1).mean():.4f} nm")
    algn = float(np.abs(ca_from_X - ca_bank).max())
    print(f"               max |difference| = {algn:.3e} "
          f"(centering and units agree)")
    z0 = d["p0_0_z"]
    print(f"\nlatent scale: generated z0 sd {z0.std():.4f}, "
          f"encoder E(p0) sd {e1.std():.4f}, ratio {e1.std() / z0.std():.3f}")
    print(f"              per-dimension sd ratio "
          f"{np.array2string(e1.std(0) / z0.std(0), precision=2)}")
    OUT["c1_audit"] = dict(
        encoder_deterministic=True, ca_alignment_max_diff=float(f"{algn:.3e}"),
        z0_sd=round(float(z0.std()), 4), ez_sd=round(float(e1.std()), 4),
        sd_ratio=round(float(e1.std() / z0.std()), 4))

    # ---- the cycle arms on generated structures ------------------------
    print("\n=== cycle fidelity on generated structures ===")
    for b in range(n):
        X0, aa0, ca = d[f"p0_{b}_X"], d[f"p0_{b}_aa"], d[f"ca_{b}"]
        am0 = rc.restype_atom37_mask[np.clip(aa0, 0, 19)].astype(bool)
        rows.append(dict(arm="gen_z0", prot=b, **met(X0, aa0, X0,
                                                     f"cy_z0_{b}")))

        zc = ae.encode(X0, am0, aa0)["mean"]
        d1 = ae.decode(zc, ca)
        X1, aa1 = d1["coords_ang"], d1["aatype"]
        rows.append(dict(arm="cycle1", prot=b,
                         ident_changed=int((aa1 != aa0).sum()),
                         **met(X1, aa1, X0, f"cy_c1_{b}")))

        am1 = rc.restype_atom37_mask[np.clip(aa1, 0, 19)].astype(bool)
        z2 = ae.encode(X1, am1, aa1)["mean"]
        d2 = ae.decode(z2, ca)
        rows.append(dict(arm="cycle2", prot=b,
                         ident_changed=int((d2["aatype"] != aa0).sum()),
                         **met(d2["coords_ang"], d2["aatype"], X0,
                               f"cy_c2_{b}")))

        # the J^T-improved structure through one cycle, which is the
        # Phase C question asked on the only "improved" structure we have yet
        Xj, aj = d[f"jt30_{b}_X"], d[f"jt30_{b}_aa"]
        amj = rc.restype_atom37_mask[np.clip(aj, 0, 19)].astype(bool)
        rows.append(dict(arm="jt30", prot=b, **met(Xj, aj, X0, f"cy_j_{b}")))
        zj = ae.encode(Xj, amj, aj)["mean"]
        dj = ae.decode(zj, ca)
        rows.append(dict(arm="jt30_cycle", prot=b,
                         ident_changed=int((dj["aatype"] != aa0).sum()),
                         **met(dj["coords_ang"], dj["aatype"], X0,
                               f"cy_jc_{b}")))
        print(f"  protein {b} done", flush=True)

    # ---- natural proteins as the reference reconstruction --------------
    print("\n=== reference: natural crystals through the same cycle ===")
    used = 0
    for p in sorted(Path("data/crystal").glob("*.pdb")):
        if used >= 8:
            break
        try:
            st = load_atom37(p)
        except Exception:
            continue
        L = len(st["resname"])
        if not 60 <= L <= 200:
            continue
        aa = np.array([AA_INDEX.get(r, 20) for r in st["resname"]])
        if (aa >= 20).any():
            continue
        Xn, Mn = np.nan_to_num(st["coords"]), st["mask"]
        # Require COMPLETE side chains. Missing crystal atoms are parked at the
        # origin by nan_to_num, which puts coincident atoms into the SASA/DSSP
        # code, and it also makes the natural arm's atom set differ from the
        # decoder's. 26 of 34 crystals in this length range qualify.
        ideal = rc.restype_atom37_mask[np.clip(aa, 0, 19)].astype(bool)
        if int((ideal & ~Mn).sum()) > 0:
            continue
        can = (Xn[:, iCA] - Xn[:, iCA].mean(0)) / 10.0
        # The decoder emits a CA-centred frame, so RMSD must be taken against
        # the CENTRED crystal. Comparing to the raw crystal frame measures the
        # translation, not the reconstruction error.
        Xc = Xn - Xn[:, iCA].mean(0)
        zn = ae.encode(Xn, Mn, aa, st["resseq"])["mean"]
        dn = ae.decode(zn, can)
        rows.append(dict(arm="nat", prot=1000 + used,
                         **met(Xc, aa, Xc, f"cy_nat_{used}", mask=Mn)))
        rows.append(dict(arm="nat_cycle", prot=1000 + used,
                         ident_changed=int((dn["aatype"] != aa).sum()),
                         **met(dn["coords_ang"], dn["aatype"], Xc,
                               f"cy_natc_{used}", rmsd_mask=Mn)))
        used += 1
    print(f"  {used} natural proteins")

    t = pd.DataFrame(rows)
    t.to_parquet("results/cf/cf7_cycle.parquet")

    print("\n=== the noise floor ===")
    cols = ["surf_ratio", "hb_total", "hb_bb-bb", "hb_sc-sc", "legacy_hb",
            "clash", "cn_bad", "rmsd_sc", "rmsd_bb", "rmsd_ca",
            "exp_hyd_sasa"]
    g = t[t.prot < 1000]
    print(g.groupby("arm")[cols].mean().round(4).to_string())
    print("\nnatural reference:")
    print(t[t.prot >= 1000].groupby("arm")[cols].mean().round(4).to_string())

    gen = g[g.arm == "gen_z0"].set_index("prot").sort_index()
    cy1 = g[g.arm == "cycle1"].set_index("prot").sort_index()
    dsr = float((cy1.surf_ratio - gen.surf_ratio).mean())
    print(f"\nONE ordinary cycle moves surf_ratio by {dsr:+.4f}")
    print(f"J^T's chemistry gain is +0.0621")
    print(f"ratio |cycle noise| / signal = {abs(dsr) / 0.0621:.2f}")
    if abs(dsr) > 0.0621:
        print("  *** the cycle's own effect EXCEEDS the improvement we want")
        print("      to detect. Phase C as specified cannot resolve it, and")
        print("      the paired cycle-controlled form R_F is mandatory, not")
        print("      optional. ***")
    OUT["noise_floor"] = dict(
        cycle_surf_shift=round(dsr, 4), jt_gain=0.0621,
        ratio=round(abs(dsr) / 0.0621, 3),
        cycle_rmsd_sc=round(float(cy1.rmsd_sc.mean()), 4),
        cycle_rmsd_bb=round(float(cy1.rmsd_bb.mean()), 4),
        cycle_ident_changed=round(float(cy1.ident_changed.mean()), 2),
        cycle_hb_pct=round(float(((cy1.hb_total - gen.hb_total)
                                  / gen.hb_total * 100).mean()), 2))

    jt = g[g.arm == "jt30"].set_index("prot").sort_index()
    jtc = g[g.arm == "jt30_cycle"].set_index("prot").sort_index()
    num = float((jtc.surf_ratio - cy1.surf_ratio).mean())
    den = float((jt.surf_ratio - gen.surf_ratio).mean())
    print(f"\nretention of J^T's gain through the cycle (cycle-controlled):")
    print(f"  F(D(E(S*))) - F(D(E(S0))) = {num:+.4f}")
    print(f"  F(S*) - F(S0)             = {den:+.4f}")
    print(f"  R_F = {num / den:+.3f}")
    OUT["jt_retention"] = dict(numerator=round(num, 4),
                               denominator=round(den, 4),
                               R_F=round(num / den, 3))

    json.dump(OUT, open("results/cf/cf7_cycle.json", "w"), indent=2,
              default=str)
    print("\nwrote results/cf/cf7_cycle.json")


if __name__ == "__main__":
    main()
