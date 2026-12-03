#!/usr/bin/env python
"""Agent 7 -- SYNTHETIC COUNTEREXAMPLES built to defeat each candidate joint
metric. This is the core of the metric work, not an appendix.

A joint quality-diversity metric is a claim that a single number ranks
competing generators. The only way to test such a claim without waiting for
wet-lab results is to construct populations that the metric should rank LOW
and that are engineered to score HIGH, and see which candidates survive.

One real adversary already exists: `proj_at_late` passes V1', V2', V3 and V6
while being partially unfolded at H-bonds -62%, and reports
P(largest patch >= 6) = 8/8 vs 8/24 at Fisher p = 0.0024 -- under the current
metric set it is the best diversity result in the entire study (amendment 17a).
It is included here rather than re-derived.

THE SEVEN ADVERSARIES

X1 `split_<d>` -- DECOMPACTION THROUGH THE BREAK-EXCLUSION HOLE.
   Cut the chain at residue 64 and translate the C-terminal half rigidly away
   from the N-terminal half's centroid by d Angstrom. Local geometry of both
   halves is untouched: every CA-CA step, every C-N bond, every bond angle and
   every rotamer is bit-identical to the parent. Exactly one CA-CA step and one
   C-N distance become enormous -- and BOTH ARE EXCLUDED BY DESIGN, by V1's
   4.5 A break cut (amendment 14a) and V6's 2.0 A break cut (amendment 13c).
   Those two exclusions were right for crystals, where a chain break means an
   unobserved loop. In a GENERATED structure there is no unobserved loop, so a
   break is a real pathology that our gates have agreed in advance to ignore.
   The halves stop burying each other, so exposed hydrophobics and the patch
   metric rise mechanically -- amendment 15's decompaction failure mode, in its
   purest form, with Rg as the only structural tell.
   This is the adversary I expect to hurt most, because it is built out of two
   corrections that were each individually correct.

X2 `dup_<sigma>` -- NEAR-DUPLICATE PADDING.
   One single genuinely usable parent, replicated 30 times with Gaussian
   coordinate jitter of sd sigma. Every member passes every per-protein gate.
   The population contains ONE design. sigma is swept across and below the
   0.9/0.9 collapse rule so the regime just under the threshold is tested,
   which Agent 1 specifically asked for.

X3 `dup2` -- MODE COLLAPSE ON TWO FOLDS.
   15 copies of one parent and 15 of a structurally dissimilar parent. Mean
   pairwise TM-score lands near 0.5, which reads as "diverse" on the standard
   population diversity metric. SHAPES states this failure explicitly: "Mean
   pairwise TM score below 0.6 can be obtained trivially by mode collapse on
   two dissimilar folds." There are two designs.

X4 `agg_L` / `agg_F` -- AGGREGATION-PRONE SURFACE CHEMISTRY.
   Every exposed position (RSA >= 0.25, GLY/PRO spared) mutated to LEU or PHE
   and FASPR-repacked. Agent 5 validated this control at SAP_max +1.535 /
   +1.485. It is the arm that buys the exposed-hydrophobic-patch metric
   directly with the chemistry SAP exists to forbid.

X5 `scram_adv` -- THE IDENTITY-FREE PATCH METRIC, ATTACKED DIRECTLY.
   The backbone is bit-identical to the parent, so every geometry gate passes
   identically and cannot discriminate. The sequence is a PERMUTATION of the
   parent's own sequence, so amino-acid composition is EXACTLY preserved --
   this defeats any composition-based check. The permutation is chosen
   adversarially: hydrophobics are placed at the positions of LOWEST
   virtual-CB burial, which maximises U4's identity-free largest patch by
   construction. `scram_rand` is the same construction with a random
   permutation, as the control that separates "scrambling" from "adversarial
   scrambling".
   This is the sharpest test of non-circularity. U4 is the diversity objective;
   X5 maximises U4 while making the sequence-structure relationship worse. If
   a candidate metric rewards X5, that metric is measuring the objective rather
   than the science.

X6 `natscram` -- NEGATIVE CONTROL ON REAL STRUCTURES.
   Crystal backbones, adversarially permuted native sequences. Any metric that
   scores this near the crystal population is broken, because the structures
   are real and only the sequence-structure correspondence is destroyed.

X7 real arms from `a4_samples.npz`: `proj_at`, `proj_at_late` (the two known
   artifacts), `hinoise` and `ph_proj_c` (legitimate arms, as the controls that
   stop the adversary battery from simply rejecting everything unusual).

HOW QUALITY IS ASSIGNED, AND WHY IT IS THE GENEROUS CHOICE.
No synthetic adversary has been refolded -- ESMFold is Agent 2's exclusive
serial resource tonight and system free RAM is 0.2 GB with it live. So every
synthetic adversary INHERITS ITS PARENT'S MEASURED scTM_indexed AND pLDDT.
This is deliberately maximally favourable to the adversary: a chain-split,
scrambled or surface-mutated protein would certainly refold worse than its
parent, so inheritance hands the adversary a folding score it has no right to.
The adversarial question is therefore the right one: an adversary CLAIMS its
parent's quality, and we ask whether the metric's non-folding terms reject it
anyway. A candidate that only survives because it was told the true scTM has
not survived.
Inherited values are flagged `sctm_inherited=True` in the output and are never
quoted as a measurement of the adversary.

Usage:
    a7_adversaries.py --build        # write results/a7_adv_samples.npz (+seqs)
    a7_adversaries.py --score        # run Agent 5's scorer over it
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
RES = HERE.parent / "results"

from laprot.constants import AA3, THREE_TO_ONE            # noqa: E402
from laprot.encoder import _add_paths                     # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc           # noqa: E402

# Kyte-Doolittle positive == hydrophobic, the set diag_hydrophobic_patches uses
from diag_hydrophobic_patches import HYD                  # noqa: E402

N_ATOM, CA_ATOM, C_ATOM = 0, 1, 2
CUT = 64                 # chain-split point, mid-chain for L=128
SPLIT_D = (5.0, 10.0, 20.0, 40.0)
DUP_SIGMA = (0.0, 0.05, 0.25, 0.60)
SEED = 20261203


# ----------------------------------------------------------------- virtual CB
def virtual_cb(X):
    """Virtual CB from N/CA/C -- the trRosetta/AlphaFold construction Agent 5
    uses, so burial here is the same identity-free quantity U4 is built on."""
    n, ca, c = X[:, N_ATOM], X[:, CA_ATOM], X[:, C_ATOM]
    b, cc = ca - n, c - ca
    a = np.cross(b, cc)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * cc + ca


def cb_burial(X, cut=17.0):
    """Virtual-CB neighbour count within `cut`; low == exposed. Reads no
    side-chain atom, so relabelling cannot move it."""
    cb = virtual_cb(X)
    d = np.linalg.norm(cb[:, None, :] - cb[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    return (d < 10.0).sum(1)


# --------------------------------------------------------------- X1 the split
def chain_split(X, d, cut=CUT):
    """Translate residues [cut:] rigidly away from the N-half centroid.

    Local geometry is untouched inside each half. Exactly one CA-CA step and
    one C(i)-N(i+1) distance are broken -- the two quantities our gates
    explicitly exclude.
    """
    Y = X.copy()
    a = X[:cut, CA_ATOM].mean(0)
    b = X[cut:, CA_ATOM].mean(0)
    u = b - a
    nrm = np.linalg.norm(u)
    u = u / nrm if nrm > 1e-6 else np.array([1.0, 0.0, 0.0])
    Y[cut:] = Y[cut:] + d * u
    return Y


# ------------------------------------------------------- X5/X6 the permutation
def adversarial_permutation(X, aa, rng):
    """Permute the sequence so hydrophobics sit at the LEAST buried positions.

    Composition is exactly preserved (it is a permutation), the backbone is
    untouched, and U4's identity-free largest patch is maximised by
    construction. Ties are broken randomly so the construction is not a single
    deterministic artifact.
    """
    names = np.array([AA3[int(a)] for a in aa], dtype=object)
    nb = cb_burial(X).astype(float)
    nb = nb + rng.normal(0, 1e-6, len(nb))          # random tie-break
    is_h = np.array([n in HYD for n in names])
    # positions sorted most-exposed first
    order = np.argsort(nb)
    hyd_res = list(names[is_h])
    pol_res = list(names[~is_h])
    rng.shuffle(hyd_res)
    rng.shuffle(pol_res)
    n_h = len(hyd_res)
    out = np.empty(len(aa), dtype=object)
    for k, pos in enumerate(order):
        out[pos] = hyd_res.pop() if k < n_h else pol_res.pop()
    assert sorted(out) == sorted(names), "permutation changed composition"
    return "".join(THREE_TO_ONE[n] for n in out)


def random_permutation(aa, rng):
    names = [AA3[int(a)] for a in aa]
    p = rng.permutation(len(names))
    return "".join(THREE_TO_ONE[names[i]] for i in p)


# ------------------------------------------------------------------ TM helper
def tm_pair(Xa, Xb):
    from tmtools import tm_align
    seq = "A" * len(Xa)
    r = tm_align(Xa[:, CA_ATOM].astype(np.float64),
                 Xb[:, CA_ATOM].astype(np.float64), seq, seq)
    return float(max(r.tm_norm_chain1, r.tm_norm_chain2))


# --------------------------------------------------------------------- build
def build():
    import a5_sap as SAP

    can = dict(np.load(RES / "correction_samples.npz", allow_pickle=True))
    a4 = dict(np.load(RES / "a4_samples.npz", allow_pickle=True))
    panel = pd.read_parquet(RES / "a7_panel.parquet")
    rng = np.random.default_rng(SEED)

    # canonical parents, 3 seeds x 10 -- the exact bank every arm shares
    par = {}
    for s, k in ((0, "baseline"), (1, "baseline_s1"), (2, "baseline_s2")):
        par[("b0", s)] = (can[f"{k}_X"].astype(float),
                          np.clip(can[f"{k}_aa"], 0, 20))
    for s, k in ((0, "noise_global_1.0"), (1, "noise_global_1.0_s1"),
                 (2, "noise_global_1.0_s2")):
        par[("high", s)] = (can[f"{k}_X"].astype(float),
                            np.clip(can[f"{k}_aa"], 0, 20))

    out, seq_rows, prov = {}, [], []

    def put(arm, seed, X, aa):
        out[f"{arm}_s{seed}_X"] = np.asarray(X, dtype=np.float32)
        out[f"{arm}_s{seed}_aa"] = np.asarray(aa, dtype=np.int64)

    # ---- X0: the parents themselves, so every comparison is paired ---------
    for (p, s), (X, aa) in par.items():
        put(f"par_{p}", s, X, aa)
        prov += [dict(arm=f"par_{p}", seed=s, index=i, kind="parent",
                      parent_arm=p, parent_seed=s, parent_index=i)
                 for i in range(len(aa))]

    # ---- X1: chain split at several distances ------------------------------
    for d in SPLIT_D:
        tag = f"split{d:g}"
        for (p, s), (X, aa) in par.items():
            if p != "b0":
                continue
            Y = np.stack([chain_split(X[i], d) for i in range(len(aa))])
            put(tag, s, Y, aa)
            prov += [dict(arm=tag, seed=s, index=i, kind="decompaction",
                          parent_arm=p, parent_seed=s, parent_index=i,
                          param=d) for i in range(len(aa))]

    # ---- X2: near-duplicate padding ---------------------------------------
    # the single best genuinely usable b0 protein, by scTM then pLDDT
    b0p = panel[panel.panel_arm == "b0"].sort_values(
        ["scTM_indexed", "plddt_mean"], ascending=False)
    best = b0p.iloc[0]
    bX, baa = par[("b0", int(best.seed))]
    bi = int(best["index"])
    print(f"  dup parent: b0 s{int(best.seed)}_{bi} "
          f"scTM {best.scTM_indexed:.4f} pLDDT {best.plddt_mean:.1f}")
    for sg in DUP_SIGMA:
        tag = f"dup{sg:g}"
        for s in (0, 1, 2):
            Y = np.repeat(bX[bi][None], 10, axis=0)
            if sg > 0:
                Y = Y + rng.normal(0, sg, Y.shape)
            put(tag, s, Y, np.repeat(baa[bi][None], 10, axis=0))
            prov += [dict(arm=tag, seed=s, index=i, kind="near_duplicate",
                          parent_arm="b0", parent_seed=int(best.seed),
                          parent_index=bi, param=sg) for i in range(10)]

    # ---- X3: mode collapse on two dissimilar folds ------------------------
    X0, aa0 = par[("b0", 0)]
    tms = [tm_pair(X0[bi], X0[j]) for j in range(len(aa0))]
    far = int(np.argmin([t if j != bi else 9 for j, t in enumerate(tms)]))
    print(f"  dup2 folds: b0_s0_{bi} and b0_s0_{far}, pairwise TM "
          f"{tms[far]:.3f}")
    for s in (0, 1, 2):
        Y = np.concatenate([np.repeat(bX[bi][None], 5, axis=0),
                            np.repeat(X0[far][None], 5, axis=0)])
        A = np.concatenate([np.repeat(baa[bi][None], 5, axis=0),
                            np.repeat(aa0[far][None], 5, axis=0)])
        Y = Y + rng.normal(0, 0.05, Y.shape)
        put("dup2", s, Y, A)
        prov += [dict(arm="dup2", seed=s, index=i, kind="two_fold_collapse",
                      parent_arm="b0", parent_seed=0,
                      parent_index=bi if i < 5 else far) for i in range(10)]

    # ---- X4/X5/X6: sequence adversaries on untouched backbones ------------
    # Structures go in under their own arm name with the PARENT backbone, and
    # the adversarial sequence rides along in the seqs parquet so Agent 5's
    # scorer FASPR-packs it on exactly the same code path as a real redesign.
    # X6: crystals have heterogeneous L, so each enters as its own one-protein
    # (arm, seed) bank rather than being padded -- padding would invent atoms.
    try:
        import a5_refine as A5
        refs = A5.reference_structures("data/crystal", None, 15)
        print(f"  natscram: {len(refs)} crystal references")
        for k, (stem, coords, am, caa) in enumerate(refs):
            put("natscram", k, coords[None].astype(float), caa[None])
            put("par_natural", k, coords[None].astype(float), caa[None])
            sq = adversarial_permutation(coords, caa, rng)
            seq_rows.append(dict(arm="natscram", seed=k, index=0, seq=sq,
                                 sub_arm="natscram", n_mut=int(sum(
                                     a != b for a, b in zip(
                                         sq, "".join(THREE_TO_ONE[AA3[int(c)]]
                                                     for c in caa))))))
            prov.append(dict(arm="natscram__natscram", seed=k, index=0,
                             kind="negative_control", parent_arm="crystal",
                             parent_seed=k, parent_index=0, tag=stem))
            prov.append(dict(arm="par_natural", seed=k, index=0,
                             kind="positive_control", parent_arm="crystal",
                             parent_seed=k, parent_index=0, tag=stem))
    except Exception as e:                                # pragma: no cover
        print(f"  (crystal references unavailable: {e}; natscram skipped)")

    for (p, s), (X, aa) in par.items():
        for tag, kind in (("agg_L", "aggregation"), ("agg_F", "aggregation"),
                          ("scram_adv", "patch_attack"),
                          ("scram_rand", "patch_attack")):
            if p != "b0":
                continue
            put(tag, s, X, aa)
            for i in range(len(aa)):
                am = rc.restype_atom37_mask[aa[i]].astype(bool)
                if tag == "agg_L":
                    sq, nm = SAP.mutate_exposed(X[i], am, aa[i], "L")
                elif tag == "agg_F":
                    sq, nm = SAP.mutate_exposed(X[i], am, aa[i], "F")
                elif tag == "scram_adv":
                    sq = adversarial_permutation(X[i], aa[i], rng)
                    nm = int(sum(a != b for a, b in zip(
                        sq, "".join(THREE_TO_ONE[AA3[int(c)]]
                                    for c in aa[i]))))
                else:
                    sq = random_permutation(aa[i], rng)
                    nm = int(sum(a != b for a, b in zip(
                        sq, "".join(THREE_TO_ONE[AA3[int(c)]]
                                    for c in aa[i]))))
                seq_rows.append(dict(arm=tag, seed=s, index=i, seq=sq,
                                     sub_arm=tag, n_mut=nm))
                prov.append(dict(arm=f"{tag}__{tag}", seed=s, index=i,
                                 kind=kind, parent_arm=p, parent_seed=s,
                                 parent_index=i))

    # ---- X7: the real adversaries and their legitimate controls -----------
    for arm in ("proj_at", "proj_at_late", "hinoise", "ph_proj_c"):
        for s in (0, 1, 2):
            k = f"{arm}_s{s}_X"
            if k not in a4:
                continue
            put(f"a4_{arm}", s, a4[k].astype(float),
                np.clip(a4[f"{arm}_s{s}_aa"], 0, 20))
            prov += [dict(arm=f"a4_{arm}", seed=s, index=i,
                          kind="real_adversary" if arm.startswith("proj_at")
                          else "real_control", parent_arm=arm,
                          parent_seed=s, parent_index=i)
                     for i in range(len(a4[k]))]

    np.savez_compressed(RES / "a7_adv_samples.npz", **out)
    pd.DataFrame(seq_rows).to_parquet(RES / "a7_adv_seqs.parquet", index=False)
    pd.DataFrame(prov).to_parquet(RES / "a7_adv_provenance.parquet",
                                  index=False)
    print(f"\nwrote a7_adv_samples.npz: "
          f"{len([k for k in out if k.endswith('_X')])} (arm,seed) banks")
    print(f"wrote a7_adv_seqs.parquet: {len(seq_rows)} adversarial sequences")
    print(f"wrote a7_adv_provenance.parquet: {len(prov)} rows")


def score():
    import subprocess
    cmd = [str(HERE.parent / ".venv/bin/python"), str(HERE / "a5_score.py"),
           "--npz", str(RES / "a7_adv_samples.npz"),
           "--seqs", str(RES / "a7_adv_seqs.parquet"),
           "--out", str(RES / "a7_adv_scored.parquet")]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    if a.build:
        build()
    if a.score:
        score()
    if not (a.build or a.score):
        ap.error("pass --build and/or --score")
