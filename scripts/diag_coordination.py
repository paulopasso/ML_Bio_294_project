#!/usr/bin/env python
"""Does LD1 get single rotamers right but their JOINT structure wrong?

HYPOTHESIS      marginal P(rotamer | aa) is correct in generated proteins, but
                the rotamers of spatially neighbouring residues are chosen
                INDEPENDENTLY, where natural proteins choose them jointly.
COUNTER-HYPOTH. the marginals are also off, so there is no "right marginals,
                wrong joint" story -- just a worse model everywhere. Or:
                natural proteins show no pairwise coordination either, in which
                case there is no deficit to find.

THE STATISTIC. Mutual information between rotamer states is a bad primary
measure here: it is biased upward at small n, and the populations differ in
composition, burial and density, so any raw MI gap is confounded. Instead,
condition on the pair itself.

For a neighbouring pair (i, j) -- CB-CB < 8 A, |i-j| >= 3 -- enumerate all 9
chi1 well combinations by rigid rotation, holding the backbone and both
identities FIXED, and score each by the minimum distance between the two side
chains. Then ask:

    C = P[ a marginally-drawn alternative combination is WORSE than the
           observed one ]

with alternatives drawn from each population's OWN P(well | aa), so population
differences in marginal preference cannot drive it. Under exact marginal
independence E[C] = 0.5 by construction. C > 0.5 means the pair's observed
rotamers avoid each other better than independent draws would: coordination.

Every one of the 9 cells is scored at the WELL CENTRE, including the observed
one, so the real structure gets no credit for sub-rotamer relaxation.

ARMS
  experimental      cached RCSB crystal structures
  ae_recon          the same structures encoded then decoded (isolates the AE)
  generated         LD1 samples
  repacked          LD1 samples after greedy chi1 repacking -- does the fix
                    that removes clashes also restore the DEPENDENCIES?
  exp_independent    THE INDEPENDENCE NULL and the estimator's own validity
                    gate: experimental backbones with every chi1 redrawn
                    independently from its own marginal. Preserves individual
                    rotamer preferences exactly, destroys coordination.

VALIDITY GATES
  G1 `exp_independent` must return C = 0.5 within CI. If the estimator does
     not read 0.5 on data built to be independent, it is broken and no other
     number from it means anything.
  G2 `experimental` must exceed 0.5 significantly. If natural proteins show no
     pairwise coordination, the hypothesis is void and nothing is deficient.
  G3 marginals are reported per population, because "right marginals, wrong
     joint" is only interesting if the marginals really are right.

Statistical unit is the PROTEIN: pairs share residues and are not independent.

    .venv/bin/python scripts/diag_coordination.py --proteins 105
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
from laprot.constants import AA3, AA_INDEX, ATOM37, ATOM37_INDEX, CHI_ATOMS  # noqa: E402
from laprot.encoder import Autoencoder, _add_paths  # noqa: E402
from laprot.features import chi_angles, dihedral, load_atom37, rotamer_state  # noqa: E402

_add_paths()
from baseline_repack import DISTAL, WELLS, repack, rotate_about  # noqa: E402
from openfold.np import residue_constants as rc  # noqa: E402

RES = Path("results")
iCA, iCB = ATOM37_INDEX["CA"], ATOM37_INDEX["CB"]
CLASH_CUT = 3.2   # heavy-atom overlap threshold for the saturating penalty


def rotamer_capable(names, am):
    return np.array([bool(CHI_ATOMS.get(n)) and am[k, iCB]
                     and am[k, [ATOM37_INDEX[a] for a in CHI_ATOMS[n][0]]].all()
                     for k, n in enumerate(names)])


def well_coords(X, am, names, i):
    """Residue i's distal side-chain atoms placed at each of the 3 chi1 wells."""
    mv = [k for k in DISTAL if am[i, k]]
    if not mv:
        return None, mv
    idx = [ATOM37_INDEX[a] for a in CHI_ATOMS[names[i]][0]]
    cur = float(dihedral(X[i, idx][None])[0])
    return (np.stack([rotate_about(X[i, iCB] - X[i, iCA], X[i, iCB],
                                   X[i, mv], w - cur) for w in WELLS]), mv)


def coordination(X, am, aa, marg, seq_sep=3, cb_cut=8.0):
    """Per-pair C, the chance a marginally-drawn alternative is worse."""
    names = np.array([AA3[int(a)] if int(a) < len(AA3) else "GLY" for a in aa],
                     dtype=object)
    L = len(aa)
    cap = rotamer_capable(names, am)
    chi1 = chi_angles(X, am, names)[:, 0]
    state = rotamer_state(chi1)
    si = {"p": 0, "t": 1, "m": 2}
    # WELLS is [-60, 180, 60] = [m, t, p]; map rotamer letters onto that order
    wi = {"m": 0, "t": 1, "p": 2}

    cb = np.where(am[:, iCB][:, None], X[:, iCB], X[:, iCA])
    d_cb = np.linalg.norm(cb[:, None] - cb[None], axis=-1)
    ii, jj = np.triu_indices(L, k=seq_sep)
    keep = (d_cb[ii, jj] < cb_cut) & cap[ii] & cap[jj]
    ii, jj = ii[keep], jj[keep]

    cache = {}
    out = []
    for i, j in zip(ii, jj):
        if state[i] not in wi or state[j] not in wi:
            continue
        for k in (i, j):
            if k not in cache:
                cache[k] = well_coords(X, am, names, k)
        Pi, mvi = cache[i]
        Pj, mvj = cache[j]
        if Pi is None or Pj is None:
            continue
        # Two scores per cell, because the obvious one is mis-specified.
        #   S    minimum distance between the two side chains. Treating
        #        LARGER as better assumes proteins maximise separation, but
        #        real packing sits at van der Waals contact (~3.5-4 A), so
        #        this conflates "avoids a clash" with "runs away".
        #   P    a SATURATING clash penalty: overlap below CLASH_CUT only,
        #        summed over atom pairs. Zero once nothing clashes, so extra
        #        distance earns no further credit. This is the physically
        #        meaningful version and the one tied to requirement 2.
        S = np.empty((3, 3))
        Pen = np.empty((3, 3))
        for a in range(3):
            for b in range(3):
                d = np.linalg.norm(Pi[a][:, None] - Pj[b][None], axis=-1)
                S[a, b] = d.min()
                v = CLASH_CUT - d
                Pen[a, b] = v[v > 0].sum()
        a0, b0 = wi[state[i]], wi[state[j]]
        obs = S[a0, b0]
        obs_pen = Pen[a0, b0]
        # "Contended" = the rotamer choice actually changes whether the pair
        # clashes. On pairs where every combination is clash-free the choice
        # carries no steric information and C is 0.5 by construction, which
        # would dilute the statistic toward the null for every arm alike.
        contended = bool(Pen.max() > 1e-9 and np.ptp(Pen) > 1e-9)
        # alternatives drawn from this population's own marginals
        pi = marg.get(names[i])
        pj = marg.get(names[j])
        if pi is None or pj is None:
            continue
        W = np.outer(pi, pj)
        worse = (S < obs - 1e-9).astype(float) + 0.5 * (np.abs(S - obs) <= 1e-9)
        wpen = ((Pen > obs_pen + 1e-9).astype(float)
                + 0.5 * (np.abs(Pen - obs_pen) <= 1e-9))
        out.append(dict(i=int(i), j=int(j), cb=float(d_cb[i, j]),
                        aa_i=names[i], aa_j=names[j],
                        state_i=state[i], state_j=state[j],
                        C=float((W * worse).sum() / W.sum()),
                        C_clash=float((W * wpen).sum() / W.sum()),
                        contended=contended,
                        obs_dist=float(obs), best_dist=float(S.max()),
                        worst_dist=float(S.min())))
    return pd.DataFrame(out)


def marginals(frames) -> dict:
    """P(well | aa) in WELLS order [m, t, p], from this population only."""
    df = pd.concat(frames, ignore_index=True)
    out = {}
    for aa, g in df.groupby("aa3"):
        c = g.state.value_counts()
        v = np.array([c.get("m", 0), c.get("t", 0), c.get("p", 0)], float)
        if v.sum() >= 20:
            out[aa] = v / v.sum()
    return out


def states_table(X, am, aa) -> pd.DataFrame:
    names = np.array([AA3[int(a)] if int(a) < len(AA3) else "GLY" for a in aa],
                     dtype=object)
    chi1 = chi_angles(X, am, names)[:, 0]
    st = rotamer_state(chi1)
    ok = np.array([s in ("m", "t", "p") for s in st])
    return pd.DataFrame(dict(aa3=names[ok], state=st[ok], chi1=chi1[ok]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proteins", type=int, default=105)
    ap.add_argument("--crystal", type=Path, default=Path("data/crystal"))
    args = ap.parse_args()

    ae = Autoencoder("checkpoints/AE1_ucond_512.ckpt")
    rng = np.random.default_rng(0)
    structures: dict[str, list] = {k: [] for k in
                                   ("experimental", "ae_recon", "generated",
                                    "repacked", "exp_independent")}

    paths = sorted(args.crystal.glob("*.pdb"))[:args.proteins]
    print(f"{len(paths)} crystal structures")
    for n, p in enumerate(paths, 1):
        try:
            st = load_atom37(p)
        except Exception:
            continue
        L = len(st["resname"])
        if not 40 <= L <= 320:
            continue
        aa = np.array([AA_INDEX.get(r, 20) for r in st["resname"]])
        if (aa >= 20).any():
            continue
        X, M = np.nan_to_num(st["coords"]), st["mask"]
        structures["experimental"].append((p.stem, X, M, aa))
        z = ae.encode(X, M, aa, st["resseq"])["mean"]
        ca_nm = (X[:, iCA] - X[:, iCA].mean(0)) / 10.0
        d = ae.decode(z, ca_nm)
        structures["ae_recon"].append((p.stem, d["coords_ang"],
                                       d["atom_mask"], d["aatype"]))
        if n % 20 == 0:
            print(f"  {n}/{len(paths)}", flush=True)

    for s in knob.load_bank(RES / "knob_samples.npz"):
        am = rc.restype_atom37_mask[np.clip(s["aa"], 0, 20)].astype(bool)
        structures["generated"].append((s["tag"], s["X"], am, s["aa"]))
        structures["repacked"].append(
            (s["tag"], repack(s["X"], am, s["aa"], 3, rng), am, s["aa"]))

    # THE INDEPENDENCE NULL. Take each crystal structure and redraw every chi1
    # from its own aa's marginal, independently of every neighbour. Individual
    # rotamer preferences are preserved exactly; coordination is destroyed.
    exp_marg = marginals([states_table(X, M, aa)
                          for _, X, M, aa in structures["experimental"]])
    for pid, X, M, aa in structures["experimental"]:
        names = np.array([AA3[int(a)] for a in aa], dtype=object)
        Xi = X.copy()
        for i in np.flatnonzero(rotamer_capable(names, M)):
            pr = exp_marg.get(names[i])
            if pr is None:
                continue
            P, mv = well_coords(X, M, names, int(i))
            if P is None:
                continue
            Xi[i, mv] = P[rng.choice(3, p=pr)]
        structures["exp_independent"].append((pid, Xi, M, aa))

    print("\n=== G3: marginal P(chi1 well | aa), total variation from "
          "experimental ===")
    margs, rows = {}, []
    for arm, items in structures.items():
        tabs = [states_table(X, M, aa) for _, X, M, aa in items]
        margs[arm] = marginals(tabs)
        t = pd.concat(tabs, ignore_index=True)
        rows.append((arm, t))
    base = dict(margs["experimental"])
    for arm, t in rows:
        shared = [a for a in margs[arm] if a in base]
        tvd = float(np.mean([0.5 * np.abs(margs[arm][a] - base[a]).sum()
                             for a in shared]))
        print(f"  {arm:16s} n={len(t):>6,}  mean TVD vs experimental "
              f"{tvd:.4f}  over {len(shared)} residue types")

    allp = []
    for arm, items in structures.items():
        for pid, X, M, aa in items:
            d = coordination(X, M, aa, margs[arm])
            if len(d):
                d["arm"], d["pid"] = arm, pid
                allp.append(d)
    df = pd.concat(allp, ignore_index=True)

    def report(col, sub, label):
        print(f"\n=== {label} (0.5 = marginally independent) ===")
        for arm in structures:
            g = sub[sub.arm == arm]
            if not len(g):
                continue
            per = g.groupby("pid")[col].mean().to_numpy()
            bs = np.array([np.mean(rng.choice(per, len(per), replace=True))
                           for _ in range(4000)])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            flag = "" if lo <= 0.5 <= hi else "  *"
            print(f"  {arm:16s} {col} = {per.mean():.4f} [{lo:.4f}, {hi:.4f}]"
                  f"  ({len(per)} proteins, {len(g):,} pairs){flag}")

    report("C", df, "min-distance score, ALL pairs (mis-specified: rewards "
                    "separation)")
    report("C_clash", df[df.contended], "SATURATING CLASH score, contended "
                                        "pairs only")
    print(f"\ncontended pairs: {df.contended.mean():.3f} of all pairs")
    df.to_parquet(RES / "diag_coordination.parquet", index=False)
    print(f"\nwrote results/diag_coordination.parquet: {len(df):,} pairs")


if __name__ == "__main__":
    main()
