"""Phase B: is the surface chemistry achievable in PHYSICAL space?

The central experiment. Sequence fixed, ALL backbone heavy atoms fixed (not
only Ca), length and topology fixed, same surf_ratio objective and the same
evaluation code. Only side-chain torsions move.

If a valid physical structure with the chemistry gain exists, the problem is
not biology or the objective -- it is representation, inference or
optimization, and Phases C-E are worth running. If no such structure exists,
the answer is Outcome E and the latent programme was chasing something
unattainable for these backbones.

Arms (frozen in PREREG-chemical-feasibility.md):
  P0  unmodified La-Proteina decode
  P1  the J^T latent intervention at 30 iterations (from cf1)
  P2  ordinary repacking: chi1 wells, greedy clash minimisation
  P3  targeted torsional optimization of the objective, validity-constrained
  P4  random but sterically screened side-chain changes, matched displacement
  P5  diagnostic upper bound: P3 with the validity penalty switched off

Search space for P2-P5: chi1 and chi2 rotamer wells (-60, 180, 60). This is a
DISCRETE rotamer search, the same action space as the repacking baseline. It is
a floor for the physical-space family, not a ceiling: a continuous-torsion or
full-energy packer could do better, and P5 bounds how much of the gap is
reachable by rotamer choice alone.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

import cf_hbond as H                                            # noqa: E402
from cf_fastsasa import FastRSA                                  # noqa: E402
from baseline_repack import (DISTAL, WELLS, clash_score,        # noqa: E402
                             rotate_about)
from exp_correction_noise import measure                        # noqa: E402
from laprot.constants import AA3, ATOM37_INDEX as A37, CHI_ATOMS  # noqa: E402
from laprot.features import dihedral                            # noqa: E402
from laprot.encoder import _add_paths                            # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc                 # noqa: E402

iN, iCA, iC, iCB, iO = (A37[a] for a in ("N", "CA", "C", "CB", "O"))
BB = [iN, iCA, iC, iO]
# pre-registered weight sweep; 0.0 is the P5 unconstrained upper bound
WEIGHTS = [0.0, 0.25, 0.5, 1.0, 2.0]
N_INIT = 2
PASSES = 2


def chi_sets(X, am, aa):
    """Rotatable (residue, chi index) with the atom groups each one moves."""
    names = [AA3[int(a)] if int(a) < len(AA3) else "GLY" for a in aa]
    out = []
    for i, nm in enumerate(names):
        ch = CHI_ATOMS.get(nm) or []
        for c in range(min(2, len(ch))):
            idx = [A37[n] for n in ch[c]]
            if not am[i, idx].all():
                continue
            # chi_c rotates everything distal to its third atom
            pivot = idx[2]
            axis_from = idx[1]
            mv = [k for k in DISTAL
                  if am[i, k] and k not in idx[:3]]
            if c == 0:
                mv = [k for k in DISTAL if am[i, k]]
            if not mv:
                continue
            out.append((i, c, idx, axis_from, pivot, mv))
    return out


def apply_well(X, i, idx, a_from, pivot, mv, well):
    cur = float(dihedral(X[i, idx][None])[0])
    Xn = X.copy()
    Xn[i, mv] = rotate_about(X[i, pivot] - X[i, a_from], X[i, pivot],
                             X[i, mv], well - cur)
    return Xn


def surf_ratio_fast(X, frsa, hyd):
    """surf_ratio exactly as exp_correction_noise.measure defines it, but on
    the cached SASA. Reported numbers never come from here -- only the search."""
    _, rsa = frsa(X)
    if rsa is None:
        return np.nan
    expo = rsa > 0.5
    if expo.sum() < 10 or hyd.mean() <= 0:
        return np.nan
    return float(hyd[expo].mean() / hyd.mean())


def score(X, am, aa, ref, w, frsa=None, hyd=None):
    """Objective: chemistry gain minus w * relative validity damage."""
    if frsa is not None:
        sr = surf_ratio_fast(X, frsa, hyd)
    else:
        m = measure(X, aa)
        sr = m["surf_ratio"] if m else np.nan
    if not np.isfinite(sr):
        return -1e9, None
    hb = len(H.hbonds(X, am, aa))
    cl = sum(clash_score(X, am, i, [k for k in DISTAL if am[i, k]])
             for i in range(0, len(aa), 4))        # strided: a cheap proxy
    pen = (max(0.0, (ref["hb"] - hb) / max(ref["hb"], 1))
           + max(0.0, (cl - ref["cl"]) / max(ref["cl"], 1.0)))
    return sr - ref["sr"] - w * pen, dict(surf_ratio=sr, hb=hb, cl=cl)


def optimise(X0, am, aa, ref, w, rng, passes=PASSES, init_random=False,
             frsa=None, hyd=None):
    """Greedy discrete rotamer search on the penalised objective."""
    X = X0.copy()
    cs = chi_sets(X, am, aa)
    if init_random:
        for (i, c, idx, af, pv, mv) in cs:
            X = apply_well(X, i, idx, af, pv, mv,
                           float(rng.choice(WELLS)))
    best, _ = score(X, am, aa, ref, w, frsa, hyd)
    nev = 1
    for _ in range(passes):
        for (i, c, idx, af, pv, mv) in [cs[k] for k in rng.permutation(len(cs))]:
            cand, cbest = None, best
            for well in WELLS:
                Xt = apply_well(X, i, idx, af, pv, mv, well)
                s, _ = score(Xt, am, aa, ref, w, frsa, hyd)
                nev += 1
                if s > cbest + 1e-9:
                    cand, cbest = Xt, s
            if cand is not None:
                X, best = cand, cbest
    return X, best, nev


def random_valid(X0, am, aa, rng, target_rmsd, tries=60):
    """P4: random chi changes, sterically screened, matched to target RMSD."""
    cs = chi_sets(X0, am, aa)
    best, bgap = X0.copy(), 1e9
    for _ in range(tries):
        X = X0.copy()
        for (i, c, idx, af, pv, mv) in cs:
            if rng.random() < 0.35:
                X = apply_well(X, i, idx, af, pv, mv, float(rng.choice(WELLS)))
        sc = [k for k in range(37) if k not in BB]
        msk = am[:, sc]
        r = float(np.sqrt((((X[:, sc] - X0[:, sc]) ** 2).sum(-1) * msk).sum()
                          / max(msk.sum(), 1)))
        if abs(r - target_rmsd) < bgap:
            # steric screen: reject anything worse than the start
            c0 = sum(clash_score(X0, am, i, [k for k in DISTAL if am[i, k]])
                     for i in range(0, len(aa), 4))
            c1 = sum(clash_score(X, am, i, [k for k in DISTAL if am[i, k]])
                     for i in range(0, len(aa), 4))
            if c1 <= c0 * 1.25:
                best, bgap = X, abs(r - target_rmsd)
    return best


def repack_clash(X0, am, aa, rng, passes=3):
    """P2: ordinary repacking -- chi wells chosen to minimise clash only."""
    X = X0.copy()
    cs = chi_sets(X, am, aa)
    for _ in range(passes):
        for (i, c, idx, af, pv, mv) in [cs[k] for k in rng.permutation(len(cs))]:
            cur = clash_score(X, am, i, mv)
            cand = None
            for well in WELLS:
                Xt = apply_well(X, i, idx, af, pv, mv, well)
                s = clash_score(Xt, am, i, mv)
                if s < cur - 1e-9:
                    cand, cur = Xt, s
            if cand is not None:
                X = cand
    return X


def metrics(X, aa, am, X0, tag):
    from a4_projection import contacts, geom as cgeom
    import torch
    m = {k: v for k, v in (measure(X, aa) or {}).items()
         if np.isscalar(v) and k in ("surf_ratio", "largest_patch",
                                     "n_patches_ge3", "mean_rsa")}
    import audit_structural as AS
    rsa = AS.sasa_rsa(X, am, aa, tag)
    bl = H.hbonds(X, am, aa, rsa=rsa)
    hb = H.summarise(bl, len(aa))
    cg = cgeom(torch.tensor(X, dtype=torch.float32), torch.tensor(am), len(aa))
    lg = contacts(X, am, aa, tag)
    from a4_placement import hyd_rsa
    sc = [k for k in range(37) if k not in BB]
    msk = am[:, sc]
    r_sc = float(np.sqrt((((X[:, sc] - X0[:, sc]) ** 2).sum(-1) * msk).sum()
                         / max(msk.sum(), 1)))
    r_bb = float(np.sqrt(((X[:, BB] - X0[:, BB]) ** 2).sum(-1).mean()))
    return dict(**m, **hb, **hyd_rsa(X, aa), clash=cg["clash"],
                cn_bad=cg["cn_bad"], legacy_hb=lg["n_hbond"],
                unsat=lg["n_unsat_buried"], salt=lg["n_saltbridge"],
                rmsd_sc=r_sc, rmsd_bb=r_bb, n_hb_bonds=len(bl))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default="results/cf/cf5_phaseB.parquet")
    a = ap.parse_args()

    d = dict(np.load("results/cf/cf1_structures.npz", allow_pickle=True))
    rows, t0 = [], time.time()
    nev_total = 0

    for b in range(min(a.n, int(d["n"]))):
        X0, aa = d[f"p0_{b}_X"], d[f"p0_{b}_aa"]
        am = rc.restype_atom37_mask[np.clip(aa, 0, 19)].astype(bool)
        names = np.array([AA3[int(c)] if int(c) < len(AA3) else "GLY"
                          for c in aa], dtype=object)
        frsa = FastRSA(X0, am, aa, names)
        hyd = np.isin(names, ["ALA", "VAL", "LEU", "ILE", "MET", "PHE",
                              "TRP", "PRO", "CYS"])
        m0 = measure(X0, aa)
        ref = dict(sr=m0["surf_ratio"], hb=len(H.hbonds(X0, am, aa)),
                   cl=sum(clash_score(X0, am, i,
                                      [k for k in DISTAL if am[i, k]])
                          for i in range(0, len(aa), 4)))
        rows.append(dict(arm="P0", weight=np.nan, init=0, prot=b,
                         **metrics(X0, aa, am, X0, f"B_P0_{b}")))

        # P1: the existing latent intervention, same structures as Phase A
        Xj = d[f"jt30_{b}_X"]
        aj = d[f"jt30_{b}_aa"]
        amj = rc.restype_atom37_mask[np.clip(aj, 0, 19)].astype(bool)
        rows.append(dict(arm="P1", weight=np.nan, init=0, prot=b,
                         **metrics(Xj, aj, amj, X0, f"B_P1_{b}")))
        tgt_rmsd = rows[-1]["rmsd_sc"]

        # P2: ordinary repacking
        rng = np.random.default_rng(900 + b)
        X2 = repack_clash(X0, am, aa, rng)
        rows.append(dict(arm="P2", weight=np.nan, init=0, prot=b,
                         **metrics(X2, aa, am, X0, f"B_P2_{b}")))

        # P4: random, sterically screened, matched side-chain RMSD
        X4 = random_valid(X0, am, aa, np.random.default_rng(700 + b), tgt_rmsd)
        rows.append(dict(arm="P4", weight=np.nan, init=0, prot=b,
                         **metrics(X4, aa, am, X0, f"B_P4_{b}")))

        # P3 / P5: the weight sweep, multiple initialisations
        for w in WEIGHTS:
            arm = "P5" if w == 0.0 else "P3"
            for ini in range(N_INIT):
                rng = np.random.default_rng(5000 + 97 * b + 7 * ini)
                Xo, sc_, nev = optimise(X0, am, aa, ref, w, rng,
                                        init_random=(ini > 0),
                                        frsa=frsa, hyd=hyd)
                nev_total += nev
                rows.append(dict(arm=arm, weight=w, init=ini, prot=b,
                                 obj_score=sc_,
                                 **metrics(Xo, aa, am, X0,
                                           f"B_{arm}_{b}_{w}_{ini}")))
        print(f"  protein {b}: {time.time() - t0:.0f}s, "
              f"{nev_total} objective evaluations", flush=True)

    t = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t.to_parquet(a.out)
    json.dump(dict(n_proteins=int(min(a.n, int(d["n"]))),
                   objective_evals=int(nev_total),
                   seconds=round(time.time() - t0, 1),
                   weights=WEIGHTS, n_init=N_INIT, passes=PASSES),
              open("results/cf/cf5_meta.json", "w"), indent=2)
    print(f"\n{len(t)} rows, {nev_total} objective evaluations, "
          f"{time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
