#!/usr/bin/env python
"""T1 step 2: cross-validate the chi implementation against two others.

The plan asks for agreement with a second implementation on 100 residues to
within 1e-3 degrees. Two independent checks are run:

  1. `rotamers.crosscheck_chi` -- a dihedral written from the IUPAC definition
     via the signed angle between half-planes about the central bond, sharing
     no code with `laprot.features.dihedral` (which uses arctan2 of projected
     vectors).
  2. mdtraj's `compute_dihedrals` on the same atom quadruples, which is a
     different library entirely.

Prints the worst disagreement over the sampled residues and exits non-zero if
either exceeds the tolerance.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from laprot.constants import CHI_ATOMS
from laprot.features import chi_angles
from latentrot import dataset as D
from latentrot import rotamers as R


def mdtraj_check(pdb_path, chain, st, n, rng):
    """Compare chi1/chi2 against mdtraj on the same atom quadruples."""
    import mdtraj as md

    traj = md.load(str(pdb_path))
    top = traj.topology
    # map (author resSeq, atom name) -> mdtraj atom index, for this chain
    idx = {}
    ci = D._chain_index(traj, chain)
    for at in top.atoms:
        if at.residue.chain.index == ci:
            idx[(int(at.residue.resSeq), at.name)] = at.index

    chi = chi_angles(st["coords"], st["mask"], st["resname"])
    cand = [(i, k) for i in range(len(st["resname"]))
            for k in range(min(2, len(CHI_ATOMS.get(st["resname"][i], []))))
            if not np.isnan(chi[i, k]) and not str(st["icode"][i]).strip()]
    if not cand:
        return 0.0, 0
    pick = [cand[j] for j in rng.permutation(len(cand))[:n]]
    quads, ours = [], []
    for i, k in pick:
        names = CHI_ATOMS[st["resname"][i]][k]
        key = [(int(st["resseq"][i]), nm) for nm in names]
        if any(x not in idx for x in key):
            continue
        quads.append([idx[x] for x in key])
        ours.append(chi[i, k])
    if not quads:
        return 0.0, 0
    got = np.degrees(md.compute_dihedrals(traj, np.array(quads))[0])
    # chi_angles folds pi-periodic angles; compare on the same circle
    d = np.minimum(R.circ_dist(got, ours), R.circ_dist(got + 180.0, ours))
    return float(np.max(d)), len(quads)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--chains", default="data/chains.parquet")
    p.add_argument("--n-chains", type=int, default=10)
    p.add_argument("--per-chain", type=int, default=20)
    p.add_argument("--tol", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    chains = pd.read_parquet(a.chains)
    chains = chains.iloc[rng.permutation(len(chains))[:a.n_chains]]

    worst_alt, n_alt, worst_md, n_md = 0.0, 0, 0.0, 0
    for _, ch in chains.iterrows():
        st = D.load_chain(ch.path, ch.chain)
        w, n = R.crosscheck_chi(st["coords"], st["mask"], st["resname"],
                               n=a.per_chain, seed=a.seed)
        worst_alt, n_alt = max(worst_alt, w), n_alt + n
        w2, n2 = mdtraj_check(ch.path, ch.chain, st, a.per_chain, rng)
        worst_md, n_md = max(worst_md, w2), n_md + n2
        print(f"  {ch.pdb_id}_{ch.chain}: half-plane {w:.2e} deg (n={n}), "
              f"mdtraj {w2:.2e} deg (n={n2})")

    print(f"\nindependent half-plane implementation: worst |Δ| = {worst_alt:.3e} deg "
          f"over {n_alt} chi angles")
    print(f"mdtraj compute_dihedrals:              worst |Δ| = {worst_md:.3e} deg "
          f"over {n_md} chi angles")
    ok = worst_alt < a.tol and worst_md < a.tol
    print(f"\n  [{'PASS' if ok else 'FAIL'}] both agree within {a.tol} deg")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
