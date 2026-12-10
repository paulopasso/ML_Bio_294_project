"""Rewrite a cache's `is_val` flags from a list of accessions.

The cluster split needs the sequences, which live in the cache, so the cache
has to exist before the split can be computed -- but the cache also stores
the split. Rather than parse 50,000 structures twice, build the cache once
(with an empty --val-ids, so everything starts as training), compute the
homology-aware split with scripts/ae2_split.py, then apply it here.

Refuses to write if any requested accession is absent, so a typo or a stale
id list cannot silently shrink the validation set.

Usage:
    python scripts/ae2_setsplit.py --cache data/ae2_cache_big.npz \
        --val-ids ae2_val_ids_clustered.txt
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--val-ids", type=Path, required=True)
    ap.add_argument("--no-backup", action="store_true")
    args = ap.parse_args()

    d = dict(np.load(args.cache))
    pids = np.array([str(p) for p in d["pids"]])
    want = {l.strip() for l in args.val_ids.read_text().split() if l.strip()}
    present = set(pids.tolist())
    missing = want - present
    if missing:
        raise SystemExit(
            f"refusing to write: {len(missing)} of {len(want)} requested "
            f"validation accessions are not in {args.cache}, so the split "
            f"would silently shrink. First few: {sorted(missing)[:5]}")

    is_val = np.array([p in want for p in pids])
    before = int(d["is_val"].sum()) if "is_val" in d else 0
    d["is_val"] = is_val

    if not args.no_backup:
        bak = args.cache.with_suffix(args.cache.suffix + ".bak")
        if not bak.exists():
            shutil.copy2(args.cache, bak)
            print(f"  backed up to {bak}")
    np.savez(args.cache, **d)

    n = len(pids)
    nv = int(is_val.sum())
    res_val = int(d["lengths"][is_val].sum())
    res_tr = int(d["lengths"][~is_val].sum())
    print(f"  {args.cache}: validation {before} -> {nv} proteins "
          f"({100*nv/n:.1f}% of {n:,})")
    print(f"  residues: train {res_tr:,} | val {res_val:,}")


if __name__ == "__main__":
    main()
