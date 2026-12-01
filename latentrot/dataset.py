"""Held-out evaluation set: selection, training-set exclusion, parsing.

The exclusion argument, which everything downstream rests on:

AE1_ucond_512's own checkpoint config names its training data --- FoldComp
`afdb_rep_v4`, length 32-512, mean pLDDT >= 80, `fraction: 1.0` --- and NVIDIA
publishes the resulting ID list as `AFDB_IDs-512.txt` (344,507 entries). The
training set is therefore AlphaFold *predictions*, indexed by UniProt
accession. Two independent reasons a chain here was not trained on:

  1. it is an experimental X-ray structure, not an AFDB model, so the exact
     coordinates were never seen;
  2. its UniProt accession is absent from both published ID lists, so the
     *protein* was not seen either, in any form.

(2) is the one that matters and it is checked per chain, not assumed. The
check is run against `AFDB_IDs-512.txt` and also against `AFDB_IDs-896.txt`
(46.9M entries), because the released checkpoint was fine-tuned from an
earlier run whose length range the config does not record --- so the wider
list is used as the conservative bound.

Redundancy is removed with RCSB's own precomputed 30% sequence-identity
clusters, keeping one entity per cluster, so the filter is reproducible from a
published artefact rather than from a local alignment run.
"""
from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import numpy as np
import requests

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL_URL = "https://data.rcsb.org/graphql"
CLUSTER_URL = "https://cdn.rcsb.org/resources/sequence/clusters/clusters-by-entity-30.txt"
PDB_FILE_URL = "https://files.rcsb.org/download/{pdb}.pdb"

UA = {"User-Agent": "latentrot/1.0 (research script; python-requests)"}


def _retry(fn, tries: int = 5, wait: float = 3.0):
    last = None
    for k in range(tries):
        try:
            return fn()
        except Exception as exc:          # network flake, 5xx, timeout
            last = exc
            time.sleep(wait * (k + 1))
    raise last


# --------------------------------------------------------------------------
# 1. candidate search
# --------------------------------------------------------------------------
def search_candidates(max_resolution: float = 2.0, min_len: int = 60,
                      max_len: int = 400) -> list[str]:
    """Monomeric, ligand-free, high-resolution X-ray protein entities.

    Monomeric is enforced as one protein polymer entity AND one deposited
    polymer instance, so there is exactly one chain in the asymmetric unit:
    crystal-packing neighbours are then not present in the file and cannot
    make a native clash count look artificially high.
    """
    attr = lambda a, op, v: {"type": "terminal", "service": "text",
                             "parameters": {"attribute": a, "operator": op, "value": v}}
    query = {
        "query": {"type": "group", "logical_operator": "and", "nodes": [
            attr("rcsb_entry_info.resolution_combined", "less_or_equal", max_resolution),
            attr("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
            attr("rcsb_entry_info.deposited_polymer_entity_instance_count", "equals", 1),
            attr("rcsb_entry_info.polymer_entity_count_protein", "equals", 1),
            attr("rcsb_entry_info.nonpolymer_entity_count", "equals", 0),
            attr("entity_poly.rcsb_sample_sequence_length", "range",
                 {"from": min_len, "to": max_len}),
        ]},
        "return_type": "polymer_entity",
        "request_options": {"return_all_hits": True,
                            "results_content_type": ["experimental"]},
    }
    r = _retry(lambda: requests.post(SEARCH_URL, json=query, headers=UA, timeout=120))
    r.raise_for_status()
    return [h["identifier"] for h in r.json()["result_set"]]


# --------------------------------------------------------------------------
# 2. metadata: UniProt accession, resolution, length, chain id, sequence
# --------------------------------------------------------------------------
_GQL = """
query($ids:[String!]!){
  polymer_entities(entity_ids:$ids){
    rcsb_id
    entity_poly{ rcsb_sample_sequence_length pdbx_seq_one_letter_code_can }
    rcsb_polymer_entity_container_identifiers{
      auth_asym_ids
      reference_sequence_identifiers{ database_accession database_name }
    }
    rcsb_entity_source_organism{ ncbi_scientific_name }
    entry{ rcsb_id rcsb_entry_info{ resolution_combined } }
  }
}
"""


def fetch_metadata(entity_ids: list[str], batch: int = 100) -> list[dict]:
    """One row per polymer entity. Batched GraphQL; absent fields become None."""
    rows = []
    for i in range(0, len(entity_ids), batch):
        chunk = entity_ids[i:i + batch]
        r = _retry(lambda: requests.post(
            GRAPHQL_URL, json={"query": _GQL, "variables": {"ids": chunk}},
            headers=UA, timeout=120))
        r.raise_for_status()
        for e in r.json()["data"]["polymer_entities"]:
            if e is None:
                continue
            ci = e.get("rcsb_polymer_entity_container_identifiers") or {}
            refs = ci.get("reference_sequence_identifiers") or []
            acc = [x["database_accession"] for x in refs
                   if x.get("database_name") == "UniProt"]
            res = ((e.get("entry") or {}).get("rcsb_entry_info") or {}).get(
                "resolution_combined") or [None]
            poly = e.get("entity_poly") or {}
            org = e.get("rcsb_entity_source_organism") or []
            rows.append(dict(
                entity_id=e["rcsb_id"],
                pdb_id=(e.get("entry") or {}).get("rcsb_id"),
                chain=(ci.get("auth_asym_ids") or [None])[0],
                seq_len=poly.get("rcsb_sample_sequence_length"),
                sequence=poly.get("pdbx_seq_one_letter_code_can"),
                resolution=res[0],
                uniprot=acc,
                organism=(org[0] or {}).get("ncbi_scientific_name") if org else None,
            ))
    return rows


# --------------------------------------------------------------------------
# 3. training-set exclusion
# --------------------------------------------------------------------------
def afdb_accessions(path) -> set[str]:
    """UniProt accessions in an `AF-<acc>-F1-model_v4` ID list."""
    out = set()
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("AF-"):
                out.add(line.split("-")[1])
    return out


def exclude_training(rows: list[dict], id_lists: list) -> tuple[list[dict], dict]:
    """Drop every chain whose UniProt accession is in any published ID list.

    Streams the ID files instead of loading them: the 896 list is 47M lines.
    Chains with no UniProt cross-reference are KEPT and flagged, since an
    accession-less entity cannot be in an accession-indexed training set --
    but the flag is reported so the reader can see how many there were.
    """
    want = {a for r in rows for a in r["uniprot"]}
    hit: set[str] = set()
    for path in id_lists:
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt") as fh:
            for line in fh:
                if line.startswith("AF-"):
                    acc = line.split("-", 2)[1]
                    if acc in want:
                        hit.add(acc)
    kept, dropped = [], []
    for r in rows:
        if any(a in hit for a in r["uniprot"]):
            dropped.append(r)
        else:
            r["no_uniprot_xref"] = len(r["uniprot"]) == 0
            kept.append(r)
    stats = dict(n_in=len(rows), n_accessions_queried=len(want),
                 n_accessions_in_training=len(hit), n_dropped=len(dropped),
                 n_kept=len(kept),
                 n_kept_without_xref=sum(r["no_uniprot_xref"] for r in kept),
                 dropped_examples=[r["entity_id"] for r in dropped[:20]])
    return kept, stats


# --------------------------------------------------------------------------
# 4. redundancy filter
# --------------------------------------------------------------------------
def cluster_map(cache: Path) -> dict[str, int]:
    """entity_id -> cluster index, from RCSB's 30% identity clustering."""
    cache = Path(cache)
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        r = _retry(lambda: requests.get(CLUSTER_URL, headers=UA, timeout=300))
        r.raise_for_status()
        cache.write_text(r.text)
    out = {}
    for k, line in enumerate(cache.read_text().splitlines()):
        for member in line.split():
            out[member.upper()] = k
    return out


def dedupe(rows: list[dict], clusters: dict[str, int]) -> list[dict]:
    """One entity per 30%-identity cluster; the best resolution wins.

    An entity absent from the cluster file gets its own singleton cluster
    keyed by its id, which keeps it rather than silently discarding it.
    """
    best: dict = {}
    for r in sorted(rows, key=lambda r: (r["resolution"] is None, r["resolution"] or 9.9)):
        key = clusters.get(r["entity_id"].upper(), f"singleton:{r['entity_id']}")
        best.setdefault(key, r)
    return list(best.values())


# --------------------------------------------------------------------------
# 5. download and parse
# --------------------------------------------------------------------------
def download_pdb(pdb_id: str, out_dir) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{pdb_id.upper()}.pdb"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    r = _retry(lambda: requests.get(PDB_FILE_URL.format(pdb=pdb_id.upper()),
                                    headers=UA, timeout=120))
    r.raise_for_status()
    dest.write_bytes(r.content)
    return dest


def load_chain(pdb_path, chain: str | None = None) -> dict:
    """Parse one chain into atom37 arrays, keeping only ordered standard residues.

    Differences from `laprot.features.load_atom37`, which was written for
    AFDB models: a crystal structure can carry altlocs, insertion codes,
    waters, and residues with zero occupancy, and it has no pLDDT. Occupancy
    and B-factor are returned instead, and only the highest-occupancy altloc
    of each atom is taken.
    """
    import warnings
    from Bio.PDB import PDBParser

    from laprot.constants import AA3, ATOM37_INDEX

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = next(PDBParser(QUIET=True).get_structure("s", str(pdb_path)).get_models())
    ch = model[chain] if chain else next(model.get_chains())
    residues = [r for r in ch
                if r.get_resname() in AA3 and r.get_id()[0] == " " and "CA" in r]

    L = len(residues)
    coords = np.full((L, 37, 3), np.nan)
    mask = np.zeros((L, 37), dtype=bool)
    occ = np.zeros((L, 37))
    bfac = np.full((L, 37), np.nan)
    for i, res in enumerate(residues):
        for atom in res:
            j = ATOM37_INDEX.get(atom.get_name())
            if j is None:
                continue
            o = atom.get_occupancy()
            o = 0.0 if o is None else float(o)
            if mask[i, j] and o <= occ[i, j]:
                continue                      # keep the dominant altloc only
            coords[i, j] = atom.get_coord()
            mask[i, j] = True
            occ[i, j] = o
            bfac[i, j] = atom.get_bfactor()
    return dict(
        coords=coords, mask=mask, occupancy=occ, bfactor=bfac,
        resname=np.array([r.get_resname() for r in residues]),
        resseq=np.array([r.get_id()[1] for r in residues]),
        icode=np.array([r.get_id()[2] for r in residues]),
        chain=ch.id,
    )


# --------------------------------------------------------------------------
# 6. DSSP and SASA, aligned to the parsed residues
# --------------------------------------------------------------------------
def dssp_sasa(pdb_path, chain: str, resseq, icode) -> dict:
    """Per-residue DSSP code and relative SASA, aligned to `load_chain` order.

    mdtraj is the engine; the alignment is the delicate part. mdtraj and
    Biopython do not necessarily enumerate residues identically (altlocs,
    insertion codes, non-standard residues), so rows are matched on
    (chain, author residue number) rather than on position, and anything
    unmatched comes back NaN instead of silently shifted by one --- an
    off-by-one in the burial column would quietly corrupt every stratified
    result in T6.

    Residues carrying an insertion code are returned as NaN: the author
    number alone does not identify them, and they are rare enough that
    dropping them costs less than guessing.
    """
    import mdtraj as md

    from laprot.constants import DSSP8_TO_3, MAX_ASA

    traj = md.load(str(pdb_path))
    sel = traj.topology.select(f"protein and chainid {_chain_index(traj, chain)}")
    sub = traj.atom_slice(sel)
    ss8 = md.compute_dssp(sub, simplified=False)[0]
    sasa = md.shrake_rupley(sub, mode="residue")[0] * 100.0      # nm^2 -> A^2

    by_num: dict[int, int] = {}
    for k, res in enumerate(sub.topology.residues):
        by_num.setdefault(int(res.resSeq), k)

    n = len(resseq)
    out_ss = np.full(n, "", dtype=object)
    out_sasa = np.full(n, np.nan)
    out_name = np.full(n, "", dtype=object)
    for i, (num, ic) in enumerate(zip(resseq, icode)):
        if str(ic).strip():
            continue
        k = by_num.get(int(num))
        if k is None:
            continue
        out_ss[i] = ss8[k] if ss8[k] != " " else "C"
        out_sasa[i] = sasa[k]
        out_name[i] = sub.topology.residue(k).name
    return dict(ss8=out_ss,
                ss3=np.array([DSSP8_TO_3.get(s, "") if s else "" for s in out_ss],
                             dtype=object),
                sasa=out_sasa, mdtraj_resname=out_name)


def _chain_index(traj, chain: str) -> int:
    """mdtraj chainid for an author chain id, via the PDB chain ordering."""
    for ch in traj.topology.chains:
        ids = {str(getattr(ch, "chain_id", "")).strip()}
        if chain in ids:
            return ch.index
    return 0


def relative_sasa(sasa, resname) -> np.ndarray:
    """SASA / max-ASA (Tien et al. 2013 theoretical), NaN-safe."""
    from laprot.constants import MAX_ASA
    mx = np.array([MAX_ASA.get(r, np.nan) for r in resname])
    return np.asarray(sasa, dtype=float) / mx


# --------------------------------------------------------------------------
# 7. novelty: homology to the training set, not just accession identity
# --------------------------------------------------------------------------
UNIREF_SEARCH = ("https://rest.uniprot.org/uniref/search"
                 "?query=uniprot_id:{acc}+AND+identity:0.5"
                 "&fields=id,count&format=json&size=1")
UNIREF_MEMBERS = ("https://rest.uniprot.org/uniref/{cid}/members"
                  "?format=json&size=500")


def uniref50_cluster(acc: str, max_members: int = 5000) -> dict:
    """The UniRef50 cluster containing `acc`, with its member accessions.

    The accession-level exclusion in `exclude_training` proves the exact
    protein was not trained on. It says nothing about homologs, and a 40%
    identical homolog in the training set would support a memorisation
    reading just as well. UniProt's own UniRef50 clustering answers the
    homology question without this project running an alignment search
    against 344,507 sequences --- and it answers it with a curated
    clustering, so the result is exact at the 50% level rather than a bound
    from a subsample.

    Two calls, not one: the search endpoint returns the cluster id and the
    true `memberCount`, but it truncates the member list to 10 regardless of
    `size`. Taking that truncated list as the cluster would silently test
    only the first few members and report far too little homology. The
    members endpoint is paged through instead, and `truncated` is set if the
    cap is hit so the caller can tell a clean negative from an incomplete
    one.
    """
    r = _retry(lambda: requests.get(UNIREF_SEARCH.format(acc=acc), headers=UA,
                                    timeout=120), tries=3)
    r.raise_for_status()
    res = r.json().get("results") or []
    if not res:
        return dict(cluster=None, n_members=0, members=[], truncated=False)
    cid = res[0].get("id")
    n_members = int(res[0].get("memberCount") or 0)

    members: list[str] = []
    url = UNIREF_MEMBERS.format(cid=cid)
    while url and len(members) < max_members:
        rr = _retry(lambda u=url: requests.get(u, headers=UA, timeout=120),
                    tries=3)
        rr.raise_for_status()
        for m in rr.json().get("results") or []:
            members.extend(m.get("accessions") or [])
            mid = m.get("memberId")
            if mid:
                members.append(str(mid).split("_")[0])
        link = rr.headers.get("link") or ""
        url = (link.split(";")[0].strip("<> ")
               if 'rel="next"' in link else None)
    return dict(cluster=cid, n_members=n_members,
                members=sorted(set(members)),
                truncated=len(members) >= max_members)
