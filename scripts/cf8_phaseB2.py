"""Phase B, corrected: hard validity constraints, no subsampled blind spots.

Replaces cf5_phaseB.py, whose strided clash penalty left 74% of the structure
unpenalised and was exploited (PREREG Amendment 2). Here validity is a
REJECTION constraint evaluated on the whole structure, so no weight can trade
it away.

Arms:
  P0   unmodified La-Proteina decode
  P1   the J^T latent intervention, 30 iterations (from cf1)
  P2   ordinary repacking: chi wells, greedy clash minimisation, full-structure
  C0   maximise surf_ratio s.t. clash <= clash0 and hb >= hb0
  C1   ... clash0 + 0.01, 0.98 hb0
  C2   ... clash0 + 0.03, 0.95 hb0
  C3   unconstrained DIAGNOSTIC upper bound (not a candidate method)
  T    maximise min(surf_ratio, 0.649) under C0's constraints -- natural as a
       TARGET rather than a quantity to maximise
  R    random admissible rotamer changes under C0's constraints, matched RMSD

Everything fixed: sequence, ALL backbone heavy atoms, length, topology,
targets, evaluation code. Only chi1/chi2 rotamer wells move.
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
from cf_clash import clash_near                                 # noqa: E402
from cf_fastsasa import FastRSA                                 # noqa: E402
from cf5_phaseB import apply_well, chi_sets, metrics            # noqa: E402
from exp_correction_noise import measure                        # noqa: E402
from laprot.constants import AA3                                # noqa: E402
from laprot.encoder import _add_paths                            # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc                 # noqa: E402

HYD = ["ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "CYS"]
SR_TARGET = 0.649                     # AFDB natural value
LEVELS = {"C0": (0.0, 1.00), "C1": (0.01, 0.98), "C2": (0.03, 0.95),
          "C3": (np.inf, 0.0)}
N_INIT = 2
PASSES = 2


def sr_fast(X, frsa, hyd):
    _, rsa = frsa(X)
    if rsa is None:
        return np.nan
    expo = rsa > 0.5
    if expo.sum() < 10 or hyd.mean() <= 0:
        return np.nan
    return float(hyd[expo].mean() / hyd.mean())


def admissible(X, am, aa, cap, floor_):
    """Whole-structure validity gate. No subsampling."""
    if np.isinf(cap):
        return True, None
    c, _ = clash_near(X, am)
    if c > cap:
        return False, c
    if len(H.hbonds(X, am, aa)) < floor_:
        return False, c
    return True, c


def search(X0, am, aa, frsa, hyd, cap, floor_, rng, target=False,
           init_random=False, passes=PASSES):
    """Greedy rotamer search; a move must improve chemistry AND be admissible.

    Chemistry is checked first because it is the cheaper test and most moves
    fail it, so the expensive validity gate runs only on real candidates.
    """
    X = X0.copy()
    cs = chi_sets(X, am, aa)
    if init_random:
        for (i, c, idx, af, pv, mv) in cs:
            Xt = apply_well(X, i, idx, af, pv, mv, float(rng.choice([-60.,
                                                                     180.,
                                                                     60.])))
            ok, _ = admissible(Xt, am, aa, cap, floor_)
            if ok:
                X = Xt

    def obj(v):
        return min(v, SR_TARGET) if target else v

    best = obj(sr_fast(X, frsa, hyd))
    nev, nrej = 1, 0
    for _ in range(passes):
        for (i, c, idx, af, pv, mv) in [cs[k] for k in
                                        rng.permutation(len(cs))]:
            cand, cbest = None, best
            for well in (-60.0, 180.0, 60.0):
                Xt = apply_well(X, i, idx, af, pv, mv, well)
                s = obj(sr_fast(Xt, frsa, hyd))
                nev += 1
                if not np.isfinite(s) or s <= cbest + 1e-9:
                    continue
                ok, _ = admissible(Xt, am, aa, cap, floor_)
                if not ok:
                    nrej += 1
                    continue
                cand, cbest = Xt, s
            if cand is not None:
                X, best = cand, cbest
    return X, best, nev, nrej


def random_admissible(X0, am, aa, cap, floor_, rng, target_rmsd, tries=40):
    cs = chi_sets(X0, am, aa)
    BB = [rc.atom_order[a] for a in ("N", "CA", "C", "O")]
    sc = [k for k in range(37) if k not in BB]
    msk = am[:, sc]
    best, bgap = X0.copy(), 1e9
    for _ in range(tries):
        X = X0.copy()
        for (i, c, idx, af, pv, mv) in cs:
            if rng.random() < 0.35:
                Xt = apply_well(X, i, idx, af, pv, mv,
                                float(rng.choice([-60., 180., 60.])))
                ok, _ = admissible(Xt, am, aa, cap, floor_)
                if ok:
                    X = Xt
        r = float(np.sqrt((((X[:, sc] - X0[:, sc]) ** 2).sum(-1) * msk).sum()
                          / max(msk.sum(), 1)))
        if abs(r - target_rmsd) < bgap:
            best, bgap = X, abs(r - target_rmsd)
    return best


def repack_full(X0, am, aa, rng, passes=3):
    """P2: ordinary repacking, clash minimised on the WHOLE structure."""
    X = X0.copy()
    cs = chi_sets(X, am, aa)
    cur, _ = clash_near(X, am)
    for _ in range(passes):
        for (i, c, idx, af, pv, mv) in [cs[k] for k in
                                        rng.permutation(len(cs))]:
            cand = None
            for well in (-60.0, 180.0, 60.0):
                Xt = apply_well(X, i, idx, af, pv, mv, well)
                s, _ = clash_near(Xt, am)
                if s < cur - 1e-12:
                    cand, cur = Xt, s
            if cand is not None:
                X = cand
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default="results/cf/cf8_phaseB2.parquet")
    a = ap.parse_args()

    d = dict(np.load("results/cf/cf1_structures.npz", allow_pickle=True))
    rows, t0, nev_t, nrej_t = [], time.time(), 0, 0

    for b in range(min(a.n, int(d["n"]))):
        X0, aa = d[f"p0_{b}_X"], d[f"p0_{b}_aa"]
        am = rc.restype_atom37_mask[np.clip(aa, 0, 19)].astype(bool)
        names = np.array([AA3[int(c)] if int(c) < len(AA3) else "GLY"
                          for c in aa], dtype=object)
        frsa = FastRSA(X0, am, aa, names)
        hyd = np.isin(names, HYD)
        clash0, _ = clash_near(X0, am)
        hb0 = len(H.hbonds(X0, am, aa))

        rows.append(dict(arm="P0", level="", init=0, prot=b,
                         **metrics(X0, aa, am, X0, f"B2_P0_{b}")))
        Xj, aj = d[f"jt30_{b}_X"], d[f"jt30_{b}_aa"]
        amj = rc.restype_atom37_mask[np.clip(aj, 0, 19)].astype(bool)
        rows.append(dict(arm="P1", level="", init=0, prot=b,
                         **metrics(Xj, aj, amj, X0, f"B2_P1_{b}")))
        tgt_rmsd = rows[-1]["rmsd_sc"]

        X2 = repack_full(X0, am, aa, np.random.default_rng(900 + b))
        rows.append(dict(arm="P2", level="", init=0, prot=b,
                         **metrics(X2, aa, am, X0, f"B2_P2_{b}")))

        for lv, (dc, fh) in LEVELS.items():
            cap = clash0 + dc if np.isfinite(dc) else np.inf
            flo = fh * hb0
            for ini in range(N_INIT):
                rng = np.random.default_rng(6000 + 97 * b + 7 * ini)
                Xo, sc_, nev, nrej = search(X0, am, aa, frsa, hyd, cap, flo,
                                            rng, init_random=(ini > 0))
                nev_t += nev
                nrej_t += nrej
                rows.append(dict(arm=lv, level=lv, init=ini, prot=b,
                                 obj_score=sc_, n_rejected=nrej,
                                 **metrics(Xo, aa, am, X0,
                                           f"B2_{lv}_{b}_{ini}")))

        # T: natural as a target, under C0's strict constraints
        for ini in range(N_INIT):
            rng = np.random.default_rng(8000 + 97 * b + 7 * ini)
            Xo, sc_, nev, nrej = search(X0, am, aa, frsa, hyd, clash0, hb0,
                                        rng, target=True,
                                        init_random=(ini > 0))
            nev_t += nev
            rows.append(dict(arm="T", level="C0", init=ini, prot=b,
                             obj_score=sc_, n_rejected=nrej,
                             **metrics(Xo, aa, am, X0, f"B2_T_{b}_{ini}")))

        XR = random_admissible(X0, am, aa, clash0, hb0,
                               np.random.default_rng(700 + b), tgt_rmsd)
        rows.append(dict(arm="R", level="C0", init=0, prot=b,
                         **metrics(XR, aa, am, X0, f"B2_R_{b}")))

        print(f"  protein {b}: {time.time() - t0:.0f}s, {nev_t} evals, "
              f"{nrej_t} moves rejected by the validity gate", flush=True)

    t = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t.to_parquet(a.out)
    json.dump(dict(n_proteins=int(min(a.n, int(d["n"]))), evals=int(nev_t),
                   rejected=int(nrej_t), seconds=round(time.time() - t0, 1),
                   levels={k: list(map(float, v)) for k, v in LEVELS.items()},
                   sr_target=SR_TARGET, n_init=N_INIT, passes=PASSES),
              open("results/cf/cf8_meta.json", "w"), indent=2)
    print(f"\n{len(t)} rows, {nev_t} evals, {nrej_t} rejected, "
          f"{time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
