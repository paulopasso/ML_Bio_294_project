#!/usr/bin/env python
"""T1 step 1: assemble the held-out evaluation set and document the exclusion.

Writes `data/chains.parquet` (one row per selected chain) and
`reports/T1_dataset.md`. Nothing here touches the model.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from latentrot import dataset as D
from latentrot import rotamers as R
from latentrot.io import git_sha


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--target-chains", type=int, default=200)
    p.add_argument("--max-resolution", type=float, default=2.0)
    p.add_argument("--min-len", type=int, default=60)
    p.add_argument("--max-len", type=int, default=400)
    p.add_argument("--min-leu", type=int, default=3,
                   help="keep chains with at least this many usable leucines")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/chains.parquet")
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)

    log: dict = dict(seed=a.seed, git_sha=git_sha(), args=vars(a))

    print("1. RCSB search")
    ents = D.search_candidates(a.max_resolution, a.min_len, a.max_len)
    log["n_search_hits"] = len(ents)
    print(f"   {len(ents)} polymer entities")

    print("2. metadata")
    rows = D.fetch_metadata(ents)
    log["n_metadata"] = len(rows)

    print("3. training-set exclusion")
    lists = [Path("data/AFDB_IDs-512.txt"), Path("data/AFDB_IDs-896.txt")]
    lists = [p_ for p_ in lists if p_.exists()]
    if not lists:
        raise SystemExit("no AFDB ID list found; see docs/API_NOTES.md")
    rows, excl = D.exclude_training(rows, lists)
    log["exclusion"] = excl
    log["exclusion"]["id_lists"] = [str(p_) for p_ in lists]
    print(f"   {excl['n_accessions_queried']} accessions queried, "
          f"{excl['n_accessions_in_training']} in training, "
          f"{excl['n_dropped']} chains dropped, {excl['n_kept']} kept")

    print("4. redundancy filter (RCSB 30% identity clusters)")
    clusters = D.cluster_map(Path("data/clusters-by-entity-30.txt"))
    before = len(rows)
    rows = D.dedupe(rows, clusters)
    log["n_before_dedupe"] = before
    log["n_after_dedupe"] = len(rows)
    print(f"   {before} -> {len(rows)}")

    print("5. download and parse")
    order = rng.permutation(len(rows))
    kept, failed = [], []
    for k in order:
        if len(kept) >= a.target_chains:
            break
        r = rows[k]
        try:
            path = D.download_pdb(r["pdb_id"], "data/pdb")
            st = D.load_chain(path, r["chain"])
        except Exception as exc:
            failed.append((r["entity_id"], repr(exc)[:120]))
            continue
        L = len(st["resname"])
        if not (a.min_len <= L <= a.max_len):
            failed.append((r["entity_id"], f"observed length {L}"))
            continue
        full = R.sidechain_complete(st["mask"], st["resname"])
        n_leu = int(((st["resname"] == "LEU") & full).sum())
        if n_leu < a.min_leu:
            failed.append((r["entity_id"], f"only {n_leu} usable LEU"))
            continue
        kept.append(dict(
            entity_id=r["entity_id"], pdb_id=r["pdb_id"], chain=st["chain"],
            resolution=r["resolution"], chain_len=L, seq_len=r["seq_len"],
            uniprot=";".join(r["uniprot"]), organism=r["organism"],
            no_uniprot_xref=bool(r["no_uniprot_xref"]),
            n_leu=n_leu,
            n_val=int(((st["resname"] == "VAL") & full).sum()),
            n_met=int(((st["resname"] == "MET") & full).sum()),
            n_sc_incomplete=int((~full).sum()),
            path=str(path), sequence=r["sequence"],
        ))
        if len(kept) % 25 == 0:
            print(f"   {len(kept)} chains")

    df = pd.DataFrame(kept)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    log["n_chains"] = len(df)
    log["n_failed"] = len(failed)
    log["failed_examples"] = failed[:25]
    Path(a.out).with_suffix(".json").write_text(json.dumps(log, indent=1, default=str))

    print(f"\n{len(df)} chains, {df.n_leu.sum()} usable LEU, "
          f"{df.n_val.sum()} VAL, {df.n_met.sum()} MET")
    print(f"resolution: median {df.resolution.median():.2f} A, "
          f"range {df.resolution.min():.2f}-{df.resolution.max():.2f}")
    print(f"length: median {df.chain_len.median():.0f}, "
          f"range {df.chain_len.min()}-{df.chain_len.max()}")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
