#!/usr/bin/env python
"""Import La-Proteina's motif utilities without pulling in `graphein`.

`vendor/la-proteina/proteinfoundation/utils/constants.py` needs exactly one
object from graphein -- `ATOM_NUMBERING`, which is a pure-data dict built by
`enumerate` over a list of atom names. Installing graphein for it drags in
xarray, deepdiff and more through a chain of package __init__ files, into the
one virtualenv that every ESMFold and La-Proteina run in this project depends
on. That is a bad trade for a dict, so the module is stubbed instead: the
atom order is hardcoded below, copied verbatim from graphein 1.7.7 and
asserted to be a permutation of openfold's atom_types. No fallback is
provided on purpose: reconstructing the order from atom37 would silently
produce the WRONG permutation, which is the failure this guards against.

Nothing in vendor/ is modified. Call `setup()` before importing anything from
proteinfoundation.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
VENDOR = REPO / "vendor" / "la-proteina"


def setup() -> None:
    for p in (str(VENDOR), str(REPO)):
        if p not in sys.path:
            sys.path.insert(0, p)
    if "graphein" in sys.modules:
        return
    # graphein's ATOM_NUMBERING is a DIFFERENT PERMUTATION of the same 37
    # atoms than openfold's atom37 order, and constants.py builds an explicit
    # permutation between the two. Substituting the atom37 order here would
    # make that permutation the identity and silently scramble every atom
    # index. The list below is therefore graphein's order verbatim, read by
    # AST from graphein-1.7.7's protein/resi_atoms.py (ATOM_NUMBERING, an
    # enumerate over this list) and checked to be a permutation of
    # openfold's atom_types.
    order = [
        "N", "CA", "C", "O", "CB", "OG", "CG", "CD1", "CD2", "CE1", "CE2",
        "CZ", "OD1", "ND2", "CG1", "CG2", "CD", "CE", "NZ", "OD2", "OE1",
        "NE2", "OE2", "OH", "NE", "NH1", "NH2", "OG1", "SD", "ND1", "SG",
        "NE1", "CE3", "CZ2", "CZ3", "CH2", "OXT",
    ]
    from transformers.models.esm.openfold_utils import residue_constants as _rc
    assert sorted(order) == sorted(_rc.atom_types), "atom set mismatch"
    assert len(order) == 37
    atom_numbering = {a: i for i, a in enumerate(order)}

    g = types.ModuleType("graphein")
    gp = types.ModuleType("graphein.protein")
    gr = types.ModuleType("graphein.protein.resi_atoms")
    gr.ATOM_NUMBERING = atom_numbering
    gp.resi_atoms = gr
    g.protein = gp
    sys.modules["graphein"] = g
    sys.modules["graphein.protein"] = gp
    sys.modules["graphein.protein.resi_atoms"] = gr
