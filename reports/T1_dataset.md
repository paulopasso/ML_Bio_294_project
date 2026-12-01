# T1 — the held-out evaluation set

Produced by `scripts/t1_dataset.py --target-chains 200` (seed 0).
Artefacts: `data/chains.parquet`, provenance in `data/chains.json`.

## What was selected

**200 chains**, one per 30%-identity cluster, from 126 source organisms.

| | median | range |
|---|---|---|
| resolution | 1.70 Å | 0.77 – 2.00 |
| observed residues | 157 | 61 – 377 |
| SEQRES length | 170 | 61 – 393 |
| usable LEU per chain | 15 | 3 – 42 |

Totals with complete side-chain density: **3,389 LEU, 2,660 VAL, 583 MET**.
A median of 25 residues per chain have an incomplete side chain and are
excluded from measurement (not from the structure — they still contribute
atoms that a neighbouring residue can clash against).

Selection query, all enforced at RCSB rather than after download:

- X-ray diffraction, resolution ≤ 2.0 Å;
- exactly one protein polymer entity **and** one deposited polymer instance,
  so the asymmetric unit holds a single chain. This matters for the clash
  baseline: with a second copy in the file, native heavy-atom overlaps would
  include crystal-packing contacts and the native baseline would be inflated;
- zero non-polymer entities, so no ligand or ion sits in a pocket where a
  steered side chain would be scored as clashing against it;
- SEQRES length 60–400, re-checked against the *observed* residue count after
  parsing (2 chains failed this and were dropped).

## Training-set exclusion

The autoencoder trained on **AFDB predictions**, not the PDB: the checkpoint's
own config names FoldComp `afdb_rep_v4`, length 32–512, mean pLDDT ≥ 80,
`fraction: 1.0`, and upstream states it in prose
(`vendor/la-proteina/README.md:61`). Full citation chain in
[docs/API_NOTES.md](../docs/API_NOTES.md).

So an experimental structure is out-of-training on coordinates by
construction. The *protein* could still be, so exclusion is by UniProt
accession against both published ID lists:

| | count |
|---|---|
| polymer entities from the search | 5,397 |
| distinct UniProt accessions among them | 2,804 |
| accessions present in `AFDB_IDs-512.txt` ∪ `AFDB_IDs-896.txt` | **424** |
| entities dropped for that reason | **1,077** |
| entities kept | 4,320 |
| of those, with no UniProt cross-reference at all | 227 |
| after 30%-identity deduplication | 2,146 |
| sampled, downloaded and parsed into the final set | 200 |

The filter is not vacuous: it removed 20% of the candidate pool. 14 of the
200 final chains have no UniProt cross-reference; an accession-less entity
cannot appear in an accession-indexed list, so they are kept and flagged
(`no_uniprot_xref` in `data/chains.parquet`).

**What this exclusion does and does not establish.** It establishes that
neither the coordinates nor the protein sequence of any evaluated chain was in
the training set. It does not by itself exclude *homologs*. T6 closes that gap
by testing whether each held-out chain's UniRef50 cluster contains any
training accession — a curated homology test at 50% identity, rather than this
project's own alignment search against 344,507 sequences.

## Redundancy

The 30% filter uses RCSB's precomputed `clusters-by-entity-30.txt`, keeping
the best-resolution entity per cluster, so the filter is reproducible from a
published artefact. 4,320 → 2,146 entities, i.e. roughly half the candidate
pool was redundant at 30% identity.

Note the interaction with how the autoencoder's own training split was made:
that split clustered at **50%** identity (`datasplitter.split_sequence_similarity`),
which is a looser criterion than the 30% used here.

## Failures

8 of the 208 chains attempted were dropped: 4 for having fewer than 3 usable
leucines, 2 for a missing PDB-format file at RCSB, 2 for an observed residue
count outside 60–400. All recorded in `data/chains.json`.
