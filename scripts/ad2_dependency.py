"""Phase A: is there a JOINT dependency deficit that survives proper controls?

The project's existing coordination statistic `C_clash` scores a residue pair
by a SATURATING CLASH PENALTY at 3.2 A, and the repacker it is compared against
MINIMISES clash. So "ordinary repacking restores the dependencies to 95.5%" is
confounded with the metric's own objective. That is the brief's `objective
confound`, and it has to be removed before anything is built on it.

This script measures dependence with a statistic that is

  * CLASH-FREE   -- pure co-occurrence of chi1 rotamer states, no energy term,
                    so a clash-minimising repacker has no privileged access.
  * MARGINAL-FREE -- LOG ODDS RATIOS, which are invariant under any rescaling
                    of either table margin. That is exactly what iterative
                    proportional fitting achieves, obtained in closed form, so
                    a model with wrong marginals but right dependence scores
                    perfectly and vice versa.
  * CONTEXT-CONDITIONED -- stratified by residue-pair identity, with a minimum
                    support requirement in EVERY arm and the qualifying
                    contexts shared across arms so no arm is scored on its own
                    convenient subset.
  * FINITE-SAMPLE CONTROLLED -- a permutation null that destroys dependence
                    while preserving each context's conditional marginals
                    exactly, giving the floor the statistic can reach by chance.

Primary statistic, for arm A against the experimental reference:

    D(A) = sum_c w_c * mean_k | LOR_A(c,k) - LOR_exp(c,k) |

over the 4 independent adjacent-cell log odds ratios k of each 3x3 context
table, with Haldane-Anscombe 0.5 continuity correction, weights w_c from the
reference's own support.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from laprot import knob                                            # noqa: E402
from laprot.constants import (AA3, AA_INDEX,                       # noqa: E402
                              ATOM37_INDEX, CHI_ATOMS)
from laprot.encoder import Autoencoder, _add_paths                 # noqa: E402
from laprot.features import (chi_angles, load_atom37,              # noqa: E402
                             rotamer_state)

_add_paths()
from baseline_repack import repack                                 # noqa: E402
from openfold.np import residue_constants as rc                    # noqa: E402

iCA, iCB = ATOM37_INDEX["CA"], ATOM37_INDEX["CB"]
CB_CUT, SEQ_SEP = 8.0, 3
MIN_SUPPORT = 40          # per context, required in EVERY arm
STATES = ("m", "t", "p")
RES = Path("results")
OUT = {}


def pair_states(X, am, aa):
    """-> list of (context, state_i, state_j) for contacting rotamer pairs."""
    names = np.array([AA3[int(a)] if int(a) < len(AA3) else "GLY" for a in aa],
                     dtype=object)
    chi1 = chi_angles(X, am, names)[:, 0]
    st = rotamer_state(chi1)
    cap = np.array([bool(CHI_ATOMS.get(n)) and bool(am[k, iCB])
                    and st[k] in STATES for k, n in enumerate(names)])
    idx = np.flatnonzero(cap)
    if len(idx) < 2:
        return []
    cb = X[idx, iCB]
    D = np.linalg.norm(cb[:, None] - cb[None], axis=-1)
    out = []
    for a_ in range(len(idx)):
        for b_ in range(a_ + 1, len(idx)):
            i, j = idx[a_], idx[b_]
            if abs(i - j) < SEQ_SEP or D[a_, b_] >= CB_CUT:
                continue
            # canonical unordered context, so (ALA,VAL) == (VAL,ALA)
            ni, nj, si, sj = names[i], names[j], st[i], st[j]
            if ni > nj:
                ni, nj, si, sj = nj, ni, sj, si
            out.append((f"{ni}_{nj}", si, sj))
    return out


def tables(pairs):
    """-> {context: 3x3 count matrix}."""
    t = {}
    for c, si, sj in pairs:
        m = t.setdefault(c, np.zeros((3, 3)))
        m[STATES.index(si), STATES.index(sj)] += 1
    return t


def lor(m, eps=0.5):
    """The 4 independent adjacent-cell log odds ratios of a 3x3 table.

    Invariant to multiplying any row or column by a constant, so it carries
    the table's DEPENDENCE and none of its marginals.
    """
    m = m + eps
    return np.array([np.log(m[r, c] * m[r + 1, c + 1]
                            / (m[r, c + 1] * m[r + 1, c]))
                     for r in (0, 1) for c in (0, 1)])


def discrepancy(arm_t, ref_t, ctx, w):
    """Weighted mean |LOR difference| over the shared contexts."""
    num = tot = 0.0
    for c in ctx:
        num += w[c] * float(np.abs(lor(arm_t[c]) - lor(ref_t[c])).mean())
        tot += w[c]
    return num / tot if tot else np.nan


def perm_null(pairs, rng):
    """Destroy dependence, preserve each context's conditional marginals.

    Within a context, independently permute the i-states and the j-states.
    Both margins are exactly preserved; all association is removed.
    """
    by = {}
    for c, si, sj in pairs:
        by.setdefault(c, [[], []])
        by[c][0].append(si)
        by[c][1].append(sj)
    out = []
    for c, (A, B) in by.items():
        A = rng.permutation(A)
        B = rng.permutation(B)
        out.extend((c, a, b) for a, b in zip(A, B))
    return out


def main(cache_pops=True):
    ae = Autoencoder("checkpoints/AE1_ucond_512.ckpt")
    rng = np.random.default_rng(0)
    # per-protein pair lists, so inference is at the protein level
    pops: dict[str, list] = {k: [] for k in
                             ("experimental", "ae_recon", "generated",
                              "repacked")}

    paths = sorted(Path("data/crystal").glob("*.pdb"))[:105]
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
        pops["experimental"].append(pair_states(X, M, aa))
        z = ae.encode(X, M, aa, st["resseq"])["mean"]
        d = ae.decode(z, (X[:, iCA] - X[:, iCA].mean(0)) / 10.0)
        pops["ae_recon"].append(pair_states(d["coords_ang"], d["atom_mask"],
                                            d["aatype"]))
        if n % 25 == 0:
            print(f"  {n}/{len(paths)}", flush=True)

    for s in knob.load_bank(RES / "knob_samples.npz"):
        am = rc.restype_atom37_mask[np.clip(s["aa"], 0, 20)].astype(bool)
        pops["generated"].append(pair_states(s["X"], am, s["aa"]))
        pops["repacked"].append(
            pair_states(repack(s["X"], am, s["aa"], 3, rng), am, s["aa"]))
    for k, v in pops.items():
        print(f"  {k}: {len(v)} proteins, "
              f"{sum(len(x) for x in v)} contacting rotamer pairs")

    flat = {k: [p for pr in v for p in pr] for k, v in pops.items()}
    T = {k: tables(v) for k, v in flat.items()}

    # contexts with enough support in EVERY arm -- shared, so no arm is scored
    # on a subset convenient to itself
    ctx = sorted(c for c in T["experimental"]
                 if all(c in T[k] and T[k][c].sum() >= MIN_SUPPORT for k in T))
    w = {c: float(T["experimental"][c].sum()) for c in ctx}
    print(f"\n{len(ctx)} shared contexts with >= {MIN_SUPPORT} pairs in every "
          f"arm ({sum(w.values()):.0f} reference pairs)")
    OUT["n_contexts"] = len(ctx)
    OUT["ref_pairs_in_contexts"] = int(sum(w.values()))

    # ---- the permutation floor ----------------------------------------
    print("\n(1) permutation floor: dependence destroyed, conditional "
          "marginals preserved")
    fl = [discrepancy(tables(perm_null(flat["experimental"], rng)),
                      T["experimental"], ctx, w) for _ in range(20)]
    floor = float(np.mean(fl))
    print(f"    D(shuffled experimental) = {floor:.4f} "
          f"+- {np.std(fl):.4f}   <-- the FLOOR")
    print(f"    This is what a population with the right marginals and NO")
    print(f"    dependence scores. Real dependence must beat it.")
    OUT["permutation_floor"] = round(floor, 4)

    # ---- per-arm discrepancy with protein-level CIs ---------------------
    print("\n(2) dependence discrepancy vs experimental, by arm")
    print("    (clash-free, marginal-free; protein-level bootstrap)")
    res = {}
    for k in ("ae_recon", "generated", "repacked"):
        pt = discrepancy(T[k], T["experimental"], ctx, w)
        bs = []
        for _ in range(2000):
            i = rng.integers(0, len(pops[k]), len(pops[k]))
            s = tables([p for j in i for p in pops[k][j]])
            if all(c in s for c in ctx):
                bs.append(discrepancy(s, T["experimental"], ctx, w))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        res[k] = (pt, lo, hi)
        print(f"    {k:<12s} D = {pt:.4f} [{lo:.4f}, {hi:.4f}]")
        OUT[f"D_{k}"] = dict(point=round(pt, 4), lo=round(float(lo), 4),
                             hi=round(float(hi), 4))

    print(f"    {'FLOOR':<12s} D = {floor:.4f}  (no dependence at all)")

    print("\n(3) THE PHASE A GATE")
    ar, gn, rp = res["ae_recon"][0], res["generated"][0], res["repacked"][0]
    print(f"    autoencoder reconstruction : {ar:.4f}")
    print(f"    generated                  : {gn:.4f}")
    print(f"    repacked                   : {rp:.4f}")
    print(f"    floor (no dependence)      : {floor:.4f}")
    gate1 = gn > ar
    gate2 = res["generated"][1] > res["ae_recon"][2]
    print(f"\n    (a) generated worse than AE reconstruction?  "
          f"{'YES' if gate1 else 'NO'}")
    print(f"    (b) with non-overlapping CIs?                {'YES' if gate2 else 'NO'}")
    headroom = gn - ar
    print(f"    (c) headroom above the AE reference: {headroom:+.4f}")
    rec_rp = (gn - rp) / headroom if headroom > 1e-9 else np.nan
    print(f"    (d) fraction of that headroom ordinary repacking already "
          f"closes: {rec_rp:.1%}")
    print(f"        -> on a CLASH-FREE statistic, repacking's advantage "
          f"should\n           be far smaller than the 95.5% it scored on "
          f"C_clash.")
    OUT["gate"] = dict(generated_worse_than_ae=bool(gate1),
                       cis_disjoint=bool(gate2),
                       headroom=round(float(headroom), 4),
                       repack_closes_fraction=round(float(rec_rp), 4),
                       floor=round(floor, 4))
    json.dump(OUT, open("results/ad2_dependency.json", "w"), indent=2)
    print("\nwrote results/ad2_dependency.json")


if __name__ == "__main__":
    main()
