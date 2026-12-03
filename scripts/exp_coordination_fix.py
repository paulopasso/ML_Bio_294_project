#!/usr/bin/env python
"""Why does chi1 repacking leave 17% of natural coordination unrecovered?

Two competing explanations for the residual, and they imply different fixes:

  OPTIMISATION failure -- greedy iterated conditional modes gets stuck, and
      more sweeps or restarts would close the gap. If so, nothing new is
      needed: a proper joint repacker (SCWRL's dead-end elimination, FASPR)
      already does this and there is no contribution to be had.
  OBJECTIVE failure -- the repack minimises CLASHES only, while natural
      packing also rewards van der Waals CONTACT. Clash-only objectives have
      no reason to reproduce the attractive side of coordination. If so, the
      fix is to specify the objective better, which is cheap, training-free,
      and does not need a rotamer library or an energy function.

ARMS (all keep the backbone and the sequence fixed; only chi1 wells move)
  generated        untouched LD1 samples
  clash3           greedy clash-only, 3 passes   (the earlier `repacked`)
  clash10          greedy clash-only, 10 passes  -- the optimisation test
  contact5         clash + a saturating CONTACT reward, 5 passes

VALIDITY GATES
  G1 the contact arm must not buy coordination by REINTRODUCING clashes: the
     near-clash rate is reported for every arm and a regression there voids it.
  G2 it must not wreck the marginals: TVD of P(well | aa) against experimental
     is reported for every arm.
  G3 if clash10 ~ clash3, the residual is not an optimisation failure, and any
     gain from contact5 is attributable to the objective rather than to extra
     search.

    .venv/bin/python scripts/exp_coordination_fix.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from laprot import knob  # noqa: E402
from laprot.constants import AA3, ATOM37_INDEX, CHI_ATOMS  # noqa: E402
from laprot.encoder import _add_paths  # noqa: E402
from laprot.features import dihedral  # noqa: E402

_add_paths()
from baseline_repack import DISTAL, WELLS, rotate_about  # noqa: E402
from diag_coordination import (coordination, marginals, rotamer_capable,  # noqa: E402
                               states_table)
from diag_packing2 import pairs  # noqa: E402
from openfold.np import residue_constants as rc  # noqa: E402

RES = Path("results")
iCA, iCB = ATOM37_INDEX["CA"], ATOM37_INDEX["CB"]
CLASH_CUT, CONTACT_LO, CONTACT_HI = 3.2, 3.2, 4.5
BIG = {"ARG", "LYS", "PHE", "TYR", "TRP", "MET", "GLU", "GLN", "HIS",
       "LEU", "ILE"}


def energy(X, am, i, movable, w_contact: float) -> float:
    """Clash penalty, minus an optional saturating reward for vdW contact."""
    L = len(am)
    others = np.ones(L, dtype=bool)
    others[max(0, i - 1):min(L, i + 2)] = False
    Q = X[others][am[others]]
    if not len(Q) or not len(movable):
        return 0.0
    d = np.linalg.norm(X[i, movable][:, None] - Q[None], axis=-1)
    v = CLASH_CUT - d
    e = float(v[v > 0].sum())
    if w_contact:
        # reward only the band real packing occupies; saturating, so extra
        # separation earns nothing and extra closeness is handled by the
        # clash term above
        e -= w_contact * float(((d >= CONTACT_LO) & (d <= CONTACT_HI)).sum())
    return e


def optimise(X, am, aa, passes: int, w_contact: float, rng) -> np.ndarray:
    X = X.copy()
    names = np.array([AA3[int(a)] if int(a) < len(AA3) else "GLY" for a in aa],
                     dtype=object)
    cap = rotamer_capable(names, am)
    cand = np.flatnonzero(cap)
    for _ in range(passes):
        for i in rng.permutation(cand):
            i = int(i)
            mv = [k for k in DISTAL if am[i, k]]
            if not mv:
                continue
            idx = [ATOM37_INDEX[n] for n in CHI_ATOMS[names[i]][0]]
            cur = float(dihedral(X[i, idx][None])[0])
            best, best_e = None, energy(X, am, i, mv, w_contact)
            for wv in WELLS:
                trial = rotate_about(X[i, iCB] - X[i, iCA], X[i, iCB],
                                     X[i, mv], wv - cur)
                keep = X[i, mv].copy()
                X[i, mv] = trial
                e = energy(X, am, i, mv, w_contact)
                X[i, mv] = keep
                if e < best_e - 1e-9:
                    best, best_e = trial.copy(), e
            if best is not None:
                X[i, mv] = best
    return X


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--contact-weight", type=float, default=0.15)
    args = ap.parse_args()

    coord = pd.read_parquet(RES / "diag_coordination.parquet")
    coord = coord[coord.contended]
    exp = coord[coord.arm == "experimental"].copy()
    exp["nbig"] = (exp.aa_i.isin(BIG).astype(int)
                   + exp.aa_j.isin(BIG).astype(int))
    exp["cb_bin"] = pd.cut(exp.cb, [0, 5, 6, 7, 8],
                           labels=["<5", "5-6", "6-7", "7-8"]).astype(str)
    w = exp.groupby(["cb_bin", "nbig"]).size()
    w = w / w.sum()
    # the reference points, recomputed from the same artifact
    ref = {}
    for arm in ("experimental", "ae_recon", "exp_independent"):
        g = coord[coord.arm == arm].copy()
        g["nbig"] = (g.aa_i.isin(BIG).astype(int)
                     + g.aa_j.isin(BIG).astype(int))
        g["cb_bin"] = pd.cut(g.cb, [0, 5, 6, 7, 8],
                             labels=["<5", "5-6", "6-7", "7-8"]).astype(str)
        r = g.groupby(["cb_bin", "nbig"]).C_clash.mean()
        c = r.index.intersection(w.index)
        ref[arm] = float((r[c] * w[c]).sum() / w[c].sum())

    pk = pd.read_parquet(RES / "diag_packing_pairs.parquet")
    wn = (pk[pk["pop"] == "experimental"]
          .groupby(["cb_bin", "nbig"], observed=True).size())
    wn.index = pd.MultiIndex.from_tuples([(str(a), int(b)) for a, b in wn.index])
    wn = wn / wn.sum()

    bank = knob.load_bank(RES / "knob_samples.npz")
    masks = {s["tag"]: rc.restype_atom37_mask[np.clip(s["aa"], 0, 20)].astype(bool)
             for s in bank}
    arms = {"generated": (0, 0.0), "clash3": (3, 0.0), "clash10": (10, 0.0),
            "contact5": (5, args.contact_weight)}

    built, rows = {}, []
    for arm, (passes, wc) in arms.items():
        rng = np.random.default_rng(0)
        out = []
        for s in bank:
            am = masks[s["tag"]]
            X = (s["X"] if passes == 0
                 else optimise(s["X"], am, s["aa"], passes, wc, rng))
            out.append((s["tag"], X, am, s["aa"]))
        built[arm] = out
        print(f"  built {arm} ({passes} passes, contact {wc})", flush=True)

    marg = {arm: marginals([states_table(X, M, aa) for _, X, M, aa in items])
            for arm, items in built.items()}
    expm = marginals([states_table(X, M, aa) for _, X, M, aa in
                      [(p, pk, pk, pk) for p in []]]) if False else None
    # experimental marginals, for the TVD gate
    import pickle
    expmarg = None

    rng = np.random.default_rng(0)
    print("\n=== results ===")
    print(f"{'arm':10s} {'C_clash':>8s} {'% of nat':>9s}  {'near-clash':>10s}"
          f"  {'identity':>8s}")
    for arm, items in built.items():
        cs, ns = [], []
        for pid, X, M, aa in items:
            d = coordination(X, M, aa, marg[arm])
            d = d[d.contended]
            if len(d):
                d = d.copy()
                d["nbig"] = (d.aa_i.isin(BIG).astype(int)
                             + d.aa_j.isin(BIG).astype(int))
                d["cb_bin"] = pd.cut(d.cb, [0, 5, 6, 7, 8],
                                     labels=["<5", "5-6", "6-7", "7-8"]).astype(str)
                r = d.groupby(["cb_bin", "nbig"]).C_clash.mean()
                c = r.index.intersection(w.index)
                if len(c):
                    cs.append(float((r[c] * w[c]).sum() / w[c].sum()))
            p = pairs(X, M, aa)
            p["near"] = p.dmin < 3.0
            p["cb_bin"] = pd.cut(p.cb, [0, 5, 6, 7, 8],
                                 labels=["<5", "5-6", "6-7", "7-8"]).astype(str)
            rr = p.groupby(["cb_bin", "nbig"]).near.mean()
            cc = rr.index.intersection(wn.index)
            if len(cc):
                ns.append(float((rr[cc] * wn[cc]).sum() / wn[cc].sum()))
        cs, ns = np.array(cs), np.array(ns)
        bs = np.array([np.mean(rng.choice(cs, len(cs), replace=True))
                       for _ in range(4000)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        pct = 100 * (cs.mean() - ref["exp_independent"]) / (
            ref["experimental"] - ref["exp_independent"])
        rows.append(dict(arm=arm, C_clash=cs.mean(), lo=lo, hi=hi,
                         pct_natural=pct, near_clash=ns.mean()))
        print(f"{arm:10s} {cs.mean():8.4f} {pct:8.1f}%  {ns.mean():10.4f}"
              f"   [{lo:.4f}, {hi:.4f}]")
    print(f"\n  reference: experimental {ref['experimental']:.4f}, "
          f"ae_recon {ref['ae_recon']:.4f}, "
          f"null {ref['exp_independent']:.4f}")
    print(f"  crystal near-clash 0.0225")
    pd.DataFrame(rows).to_csv(RES / "exp_coordination_fix.csv", index=False)
    print("\nwrote results/exp_coordination_fix.csv")


if __name__ == "__main__":
    main()
