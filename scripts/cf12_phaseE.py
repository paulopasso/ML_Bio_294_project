"""Phase E: is there room for chemistry once structure is constrained?

A DIAGNOSTIC, not an optimizer project. Phase B found a physical improvement
of +0.195 where the J^T latent intervention reached +0.062 -- a 3x gap -- so
the question is whether a constrained latent direction can close any of it.

H is chosen from PHASE A's findings, not from the legacy metric: Phase A showed
the legacy "H-bond" count is dominated by angle-free side-chain contacts, that
backbone-backbone bonding (what holds the fold) was UNCHANGED by J^T, and that
what actually degraded was peptide-bond geometry (cn_bad 0 -> 0.017). So H
penalises peptide-bond deviation and clashes, which are the things measurably
damaged, rather than a raw H-bond count.

The DLS trap is pre-declared: a projected direction that preserves structure by
producing negligible physical displacement is a FAILURE, and every arm reports
its displacement next to its chemistry gain.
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

from a4_guide import PhysicalObjective, decode_grad             # noqa: E402
from cf_clash import clash_near                                 # noqa: E402
from cf_fastsasa import FastRSA                                 # noqa: E402
from hb11_place_dls import AE                                   # noqa: E402
from laprot.constants import AA3, ATOM37_INDEX as A37           # noqa: E402
from laprot.encoder import Autoencoder, _add_paths              # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc                 # noqa: E402

iN, iCA, iC, iO = (A37[a] for a in ("N", "CA", "C", "O"))
HYD = ["ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "CYS"]
ALPHA = 3e-3
STEPS = [0, 5, 10, 20, 30]
OUT = {}


def structural_H(coords, am, L):
    """Differentiable structural-quality penalty, from Phase A's findings.

    peptide bond C(i)-N(i+1) deviation from 1.329 A, plus a soft clash term.
    """
    C = coords
    cn = torch.norm(C[1:, iC] - C[:-1, iN], dim=-1)
    pep = ((cn - 1.329) ** 2).mean()
    ca = C[:, iCA]
    D = torch.cdist(ca, ca) + torch.eye(L, device=C.device) * 99
    rep = torch.relu(3.6 - D).pow(2).mean()
    return pep + rep


def grads(ae, z, ca, obj):
    """-> g_F (chemistry gradient) and g_H (structural gradient)."""
    zt = torch.tensor(z[None], dtype=torch.float32).requires_grad_(True)
    cat = torch.tensor(ca[None], dtype=torch.float32)
    with torch.enable_grad():
        coords, lg, am = decode_grad(ae, zt, cat)
        E, _ = obj(coords, lg, am)
    gF = torch.autograd.grad(E, zt, retain_graph=True)[0][0].numpy()
    zt2 = torch.tensor(z[None], dtype=torch.float32).requires_grad_(True)
    with torch.enable_grad():
        coords2, _, _ = decode_grad(ae, zt2, cat)
        Hv = structural_H(coords2[0], None, coords2.shape[1])
    gH = torch.autograd.grad(Hv, zt2)[0][0].numpy()
    return gF, gH


def project(gF, gH, eps=1e-12):
    """Per-residue projection, applied ONLY where the gradients conflict."""
    out = gF.copy()
    nconf = 0
    for i in range(len(gF)):
        nh = float(gH[i] @ gH[i])
        if nh < eps:                       # near-zero constraint gradient
            continue
        d = float(gF[i] @ gH[i])
        if d <= 0:                         # no conflict: descending F also
            continue                       # does not increase H
        out[i] = gF[i] - (d / nh) * gH[i]
        nconf += 1
    return out, nconf


def main():
    ae = Autoencoder(AE)
    obj = PhysicalObjective(w_rep=1.0, w_place=1.0)
    d = dict(np.load("results/cf/cf1_structures.npz", allow_pickle=True))
    n = int(d["n"])

    print("=== Phase E: constrained-gradient feasibility (diagnostic) ===")
    print("H = peptide-bond deviation + soft clash, chosen from Phase A's")
    print("    finding that cn_bad degraded while bb-bb H-bonds did not.\n")

    print("(1) gradient geometry, per protein")
    rows = []
    for b in range(n):
        z0, ca = d[f"p0_{b}_z"], d[f"ca_{b}"]
        gF, gH = grads(ae, z0, ca, obj)
        cos = float((gF.ravel() @ gH.ravel())
                    / (np.linalg.norm(gF) * np.linalg.norm(gH) + 1e-12))
        percos = np.array([
            float(gF[i] @ gH[i] / (np.linalg.norm(gF[i])
                                   * np.linalg.norm(gH[i]) + 1e-12))
            for i in range(len(gF))])
        gs, nconf = project(gF, gH)
        rows.append(dict(prot=b, cos_global=cos,
                         cos_res_mean=float(percos.mean()),
                         frac_conflict=float((percos > 0).mean()),
                         n_projected=nconf, L=len(gF),
                         mag_ratio=float(np.linalg.norm(gH)
                                         / np.linalg.norm(gF)),
                         proj_retained=float(np.linalg.norm(gs)
                                             / np.linalg.norm(gF))))
    t = pd.DataFrame(rows)
    print(t.round(4).to_string(index=False))
    print(f"\n    global cosine(g_F, g_H) = {t.cos_global.mean():+.4f}")
    print(f"    residues where they conflict: "
          f"{t.frac_conflict.mean():.1%}")
    print(f"    ||g_safe|| / ||g_F|| after projection = "
          f"{t.proj_retained.mean():.4f}")
    print(f"    -> projection removes "
          f"{(1 - t.proj_retained.mean()):.1%} of the chemistry gradient's "
          f"magnitude")
    OUT["gradient_geometry"] = t.round(4).to_dict("records")
    OUT["summary_geometry"] = dict(
        cos_global=round(float(t.cos_global.mean()), 4),
        frac_conflict=round(float(t.frac_conflict.mean()), 4),
        proj_retained=round(float(t.proj_retained.mean()), 4))

    # ---- (2) does it survive actual decoding? -------------------------
    print("\n(2) validating the linear picture with real decoder steps")
    out = []
    for b in range(n):
        z0, ca, aa = d[f"p0_{b}_z"], d[f"ca_{b}"], d[f"p0_{b}_aa"]
        am = rc.restype_atom37_mask[np.clip(aa, 0, 19)].astype(bool)
        names = np.array([AA3[int(c)] if int(c) < len(AA3) else "GLY"
                          for c in aa], dtype=object)
        frsa = FastRSA(d[f"p0_{b}_X"], am, aa, names)
        hyd = np.isin(names, HYD)

        def degenerate(X, amx=None, tol=0.1):
            """Two present atoms on top of each other: the SASA code aborts
            the PROCESS on these (it calls exit, so try/except cannot help),
            and such a structure is INVALID anyway. Detected and recorded.

            The mask must be the one FastRSA itself indexes with -- it was
            built from the original aatype, so a decoded identity change can
            leave an absent atom at the origin that a new-aatype mask hides.
            Checking both is the safe thing to do.
            """
            P = X[frsa.M]
            D0 = np.linalg.norm(P[:, None] - P[None], axis=-1)
            np.fill_diagonal(D0, 1e9)
            if bool((D0 < tol).any()):
                return True
            if amx is None:
                return False
            P = X[amx]
            D = np.linalg.norm(P[:, None] - P[None], axis=-1)
            np.fill_diagonal(D, 1e9)
            return bool((D < tol).any())

        def sr(X, amx):
            if degenerate(X, amx):
                return np.nan
            _, rsa = frsa(X)
            e = rsa > 0.5
            return (float(hyd[e].mean() / hyd.mean())
                    if e.sum() >= 10 else np.nan)

        X0 = d[f"p0_{b}_X"]
        for arm in ("plain", "projected"):
            z = z0.copy()
            for it in STEPS:
                if it > 0:
                    for _ in range(it - (STEPS[STEPS.index(it) - 1])):
                        gF, gH = grads(ae, z, ca, obj)
                        dd = gF if arm == "plain" else project(gF, gH)[0]
                        dr = np.linalg.norm(dd) / np.sqrt(dd.size)
                        zr = np.linalg.norm(z) / np.sqrt(z.size)
                        z = z - ALPHA * (zr / (dr + 1e-12)) * dd
                dec = ae.decode(z, ca)
                Xn, aan = dec["coords_ang"], dec["aatype"]
                amn = rc.restype_atom37_mask[np.clip(aan, 0, 19)].astype(bool)
                cl, _ = clash_near(Xn, amn)
                cn = np.linalg.norm(Xn[1:, iN] - Xn[:-1, iC], axis=-1)
                deg = degenerate(Xn, amn)
                out.append(dict(
                    arm=arm, prot=b, iters=it, surf_ratio=sr(Xn, amn),
                    degenerate=deg, clash=cl,
                    cn_bad=float((np.abs(cn - 1.329) > 0.1).mean()),
                    disp=float(np.sqrt(((Xn - X0) ** 2).sum(-1).mean())),
                    ident=int((aan != aa).sum())))
        print(f"  protein {b} done", flush=True)
    e = pd.DataFrame(out)
    e.to_parquet("results/cf/cf12_phaseE.parquet")

    nd = e.groupby(["arm", "iters"]).degenerate.sum()
    print(f"\n(2b) DEGENERATE structures (two atoms coincident) -- these are")
    print(f"     invalid, and the SASA library aborts on them. Counted, not")
    print(f"     silently dropped:")
    print(nd[nd > 0].to_string() if (nd > 0).any() else "     none")
    OUT["degenerate_counts"] = {f"{a}_{i}": int(v)
                                for (a, i), v in nd.items() if v > 0}

    print("\n(3) dose-response, both arms")
    piv = e.pivot_table(index="iters", columns="arm",
                        values=["surf_ratio", "cn_bad", "clash", "disp"])
    print(piv.round(4).to_string())
    OUT["dose_response"] = {f"{a}_{b_}": v for (a, b_), v
                            in piv.round(4).to_dict().items()}

    base = e[e.iters == 0].surf_ratio.mean()
    print("\n(4) the comparison that matters: at MATCHED physical "
          "displacement")
    for arm in ("plain", "projected"):
        gg = e[e.arm == arm].groupby("iters")
        print(f"    {arm}:")
        for it, row in gg[["surf_ratio", "disp", "cn_bad"]].mean().iterrows():
            print(f"      it={it:<3d} gain {row.surf_ratio - base:+.4f}  "
                  f"disp {row.disp:.4f} A  cn_bad {row.cn_bad:.4f}")
    pl = e[(e.arm == "plain") & (e.iters == 30)]
    pr = e[(e.arm == "projected") & (e.iters == 30)]
    print(f"\n    at 30 iterations: plain gain "
          f"{pl.surf_ratio.mean() - base:+.4f} (disp {pl.disp.mean():.3f} A, "
          f"cn_bad {pl.cn_bad.mean():.4f})")
    print(f"                      proj. gain "
          f"{pr.surf_ratio.mean() - base:+.4f} (disp {pr.disp.mean():.3f} A, "
          f"cn_bad {pr.cn_bad.mean():.4f})")
    inactive = pr.disp.mean() < 0.1 * pl.disp.mean()
    print(f"\n    DLS-trap check: projected displacement is "
          f"{pr.disp.mean() / max(pl.disp.mean(), 1e-9):.2f}x plain's -> "
          f"{'INACTIVE (classified as failure)' if inactive else 'active'}")
    OUT["at_30"] = dict(
        plain_gain=round(float(pl.surf_ratio.mean() - base), 4),
        proj_gain=round(float(pr.surf_ratio.mean() - base), 4),
        plain_disp=round(float(pl.disp.mean()), 4),
        proj_disp=round(float(pr.disp.mean()), 4),
        plain_cnbad=round(float(pl.cn_bad.mean()), 4),
        proj_cnbad=round(float(pr.cn_bad.mean()), 4),
        projected_inactive=bool(inactive))
    print(f"\n    PHYSICAL-SPACE REFERENCE (Phase B, same proteins): "
          f"+0.1950 gain,\n    cn_bad 0.0000, backbone untouched. Both latent "
          f"arms are compared to that.")

    json.dump(OUT, open("results/cf/cf12_phaseE.json", "w"), indent=2,
              default=str)
    print("\nwrote results/cf/cf12_phaseE.json")


if __name__ == "__main__":
    main()
