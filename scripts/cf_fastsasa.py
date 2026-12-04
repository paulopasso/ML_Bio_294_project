"""Cached SASA: the same Shrake-Rupley numbers, without the per-call file I/O.

`diag_hydrophobic_patches.rsa_of` writes a PDB to a temporary file and reloads
it with mdtraj on EVERY call, which costs ~50 ms and dominates any search loop.
In Phase B the sequence and the atom mask are fixed, so the topology is fixed
too: it can be built once and the coordinates swapped in place.

This class does exactly that and is validated against the original function to
machine precision before use -- it is an optimisation, not a new metric.
"""
import tempfile
from pathlib import Path

import numpy as np

from diag_hydrophobic_patches import MAX_ASA
from laprot import knob


class FastRSA:
    def __init__(self, X, M, aa, names):
        import mdtraj as md
        self.names = names
        self.ref = np.array([MAX_ASA.get(n, 200.0) for n in names])
        with tempfile.TemporaryDirectory() as td:
            q = Path(td) / "s.pdb"
            knob.write_pdb(q, X, M, aa)
            t = md.load(str(q))
            self.tr = t.atom_slice(t.topology.select("protein"))
        self.md = md
        self.n_res = self.tr.topology.n_residues
        # map each mdtraj atom to its (residue, atom37) slot by matching the
        # coordinates of the structure the topology was built from
        flat = X[M]                                   # (n_atoms, 3) in A
        xyz = self.tr.xyz[0] * 10.0
        if len(flat) != len(xyz):
            raise ValueError(f"atom count mismatch {len(flat)} vs {len(xyz)}")
        d = np.linalg.norm(flat[:, None] - xyz[None], axis=-1)
        self.perm = d.argmin(0)                       # mdtraj idx -> flat idx
        if float(d[self.perm, np.arange(len(xyz))].max()) > 1e-3:
            raise ValueError("could not match mdtraj atom order to atom37")
        self.M = M

    def __call__(self, X):
        """-> (sasa in A^2, rsa), identical to rsa_of but without file I/O."""
        flat = X[self.M]
        self.tr.xyz[0] = (flat[self.perm] / 10.0).astype(np.float32)
        s = self.md.shrake_rupley(self.tr, mode="residue")[0] * 100.0
        if len(s) != len(self.names):
            return None, None
        return s, s / self.ref
