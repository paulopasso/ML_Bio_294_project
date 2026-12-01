"""Fetch and clean experimental structures from the RCSB PDB.

Every number in this project is measured on AFDB predictions filtered to mean
pLDDT >= 80, exactly as La-Proteina's own training set was. That is the right
population for asking what the model encodes, but it is an idealised one:
AlphaFold structures have no solvent, no crystal contacts, no alternate
conformations, and side chains placed by a model rather than observed. The
burial null in sections 3a/3b is the one result where that could matter, since
solvent exposure is precisely what a predicted structure has no direct
evidence for. These helpers let the same measurement be repeated on real
diffraction data.

Cleaning matters more than it looks. `laprot.features.residue_table` runs
mdtraj over the file while `load_atom37` parses it with Biopython, and the two
must agree residue-for-residue. A raw crystal PDB has waters, ligands, metals,
multiple chains and alternate locations, so the counts diverge and the DSSP and
SASA columns silently misalign with the latents. `write_clean` emits a single
chain of standard amino acids only, which keeps them in step.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import requests

from .constants import AA3

SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
DOWNLOAD = "https://files.rcsb.org/download/{}.pdb"


def search_ids(n: int = 400, max_resolution: float = 2.0,
               min_len: int = 32, max_len: int = 512,
               pool: int = 6000, seed: int = 0,
               session: requests.Session | None = None) -> list[str]:
    """Single-protein-entity X-ray entries below `max_resolution` Angstrom.

    Deliberately NOT sorted by resolution. Sorting ascending returns the
    highest-resolution entries in the PDB, which are dominated by very small
    and atypical structures (crambin and the like) -- a biased population for
    a question about solvent burial. The resolution cut already guarantees
    quality, so we draw a random sample from the whole qualifying pool.
    """
    def term(attribute, operator, value):
        return {"type": "terminal", "service": "text",
                "parameters": {"attribute": attribute, "operator": operator,
                               "value": value}}

    query = {
        "query": {"type": "group", "logical_operator": "and", "nodes": [
            term("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
            term("rcsb_entry_info.resolution_combined", "less", max_resolution),
            term("rcsb_entry_info.polymer_entity_count_protein", "equals", 1),
            term("rcsb_entry_info.deposited_polymer_monomer_count", "range",
                 {"from": min_len, "to": max_len}),
        ]},
        "return_type": "entry",
        "request_options": {
            "paginate": {"start": 0, "rows": max(pool, n)},
            "results_content_type": ["experimental"],
        },
    }
    s = session or requests
    r = s.post(SEARCH, json=query, timeout=120)
    r.raise_for_status()
    ids = [e["identifier"] for e in r.json().get("result_set", [])]
    if len(ids) <= n:
        return ids
    import numpy as np
    rng = np.random.default_rng(seed)
    return [ids[i] for i in rng.choice(len(ids), size=n, replace=False)]


def write_clean(pdb_id: str, dest: Path,
                session: requests.Session | None = None) -> Path | None:
    """Download one entry and write a single clean protein chain.

    Keeps the first chain with at least 32 standard amino acids (the same
    lower length bound the AFDB set uses),
    drops everything else (waters, ligands, metals, other chains, hydrogens),
    and lets Biopython resolve alternate locations to its selected altloc.
    """
    from Bio.PDB import PDBIO, PDBParser, Select

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = dest.with_suffix(".raw.pdb")
    if not raw.exists():
        s = session or requests
        r = s.get(DOWNLOAD.format(pdb_id), timeout=120)
        if r.status_code != 200:
            return None
        raw.write_bytes(r.content)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        structure = PDBParser(QUIET=True).get_structure(pdb_id, str(raw))
    model = next(structure.get_models())

    chosen = None
    for chain in model.get_chains():
        n = sum(1 for r in chain if r.get_resname() in AA3 and "CA" in r)
        if n >= 32:
            chosen = chain
            break
    if chosen is None:
        raw.unlink(missing_ok=True)
        return None

    cid = chosen.get_id()

    class Keep(Select):
        def accept_model(self, m):
            return m.get_id() == model.get_id()

        def accept_chain(self, c):
            return c.get_id() == cid

        def accept_residue(self, res):
            return res.get_resname() in AA3 and "CA" in res

        def accept_atom(self, atom):
            return atom.element != "H" and not atom.get_name().startswith("H")

    io = PDBIO()
    io.set_structure(structure)
    io.save(str(dest), select=Keep())
    raw.unlink(missing_ok=True)      # the cleaned copy is all we keep: disk is tight
    return dest
