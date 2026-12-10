"""Merge AE2 cache files into one, without holding them all in memory.

Why this exists
---------------
The diversity-first downloads do not fit on this disk if every PDB has to be
present at once: the eukaryotic queue is ~22 GB of PDBs against ~11 GB free.
The way through is to cache one proteome at a time and delete its PDBs
immediately, which produces several cache files that then have to become one.

Merging the naive way defeats the purpose. `np.concatenate` over several
loaded caches would hold every input plus the output at once -- for a 40,000
protein cache that is 2.65 GB per input. Instead each output field is built as
a memory-mapped `.npy`, filled one input at a time, and the finished files are
zipped into an `.npz` with `zipfile` directly, so the archive is never
materialised in RAM either. Peak memory is one input's largest array.

Duplicate accessions are dropped, first file winning, because proteomes
overlap (the same protein can appear in two UniProt reference proteomes) and a
duplicate would otherwise sit in both train and validation.

`is_val` is deliberately NOT carried over: the split has to be recomputed
across the merged set, since a cluster that was a singleton in one file may
have homologues in another. The merged file is written with everything marked
training, and `ae2_split.py` plus `ae2_setsplit.py` are then run on it.

Usage:
    python scripts/ae2_cache_merge.py --out data/ae2_cache_all.npz \
        data/ae2_cache_big.npz data/ae2_cache_euk1.npz ...
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np

FIELDS = ("coords", "mask", "aatype", "plddt", "resseq")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("caches", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tmp", type=Path, default=None,
                    help="scratch directory for the intermediate .npy files")
    args = ap.parse_args()

    # --- pass 1: decide what survives, and how big the result is
    seen: dict[str, tuple[int, int]] = {}      # pid -> (file index, row)
    metas = []
    for fi, p in enumerate(args.caches):
        d = np.load(p, mmap_mode=None)
        pids = d["pids"]
        starts, lengths = d["starts"], d["lengths"]
        metas.append(dict(path=p, pids=pids, starts=starts, lengths=lengths,
                          dtypes={f: d[f].dtype for f in FIELDS},
                          shapes={f: d[f].shape for f in FIELDS}))
        new = 0
        for row, pid in enumerate(pids):
            if pid not in seen:
                seen[pid] = (fi, row)
                new += 1
        print(f"  {p.name}: {len(pids):,} proteins, {new:,} new "
              f"({len(pids)-new:,} duplicates dropped)")
        del d

    order = sorted(seen)
    total_res = sum(int(metas[seen[p][0]]["lengths"][seen[p][1]]) for p in order)
    print(f"  merged: {len(order):,} proteins, {total_res:,} residues")

    tmpdir = Path(tempfile.mkdtemp(dir=args.tmp)) if args.tmp else \
        Path(tempfile.mkdtemp())
    try:
        # --- pass 2: fill each field through a memmap, one input file at a time
        paths = {}
        for f in FIELDS:
            shape = (total_res,) + metas[0]["shapes"][f][1:]
            fp = tmpdir / f"{f}.npy"
            np.lib.format.open_memmap(fp, mode="w+", dtype=metas[0]["dtypes"][f],
                                      shape=shape)
            paths[f] = fp

        # destination offset for every surviving protein, in output order
        dest = {}
        at = 0
        for pid in order:
            fi, row = seen[pid]
            n = int(metas[fi]["lengths"][row])
            dest[pid] = at
            at += n
        assert at == total_res

        for fi, meta in enumerate(metas):
            mine = [p for p in order if seen[p][0] == fi]
            print(f"  copying {len(mine):,} proteins from {meta['path'].name}")
            src = np.load(meta["path"])
            for f in FIELDS:
                arr = src[f]                      # one field of one file in RAM
                out = np.lib.format.open_memmap(paths[f], mode="r+")
                for pid in mine:
                    row = seen[pid][1]
                    s, n = int(meta["starts"][row]), int(meta["lengths"][row])
                    out[dest[pid]:dest[pid] + n] = arr[s:s + n]
                out.flush(); del out, arr
            del src

        # --- index arrays
        pids = np.array(order)
        lengths = np.array([int(metas[seen[p][0]]["lengths"][seen[p][1]])
                            for p in order], dtype=np.int32)
        starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
        # everything training; the split must be recomputed over the merged set
        is_val = np.zeros(len(order), dtype=bool)
        for name, a in (("pids", pids), ("starts", starts),
                        ("lengths", lengths), ("is_val", is_val)):
            np.save(tmpdir / f"{name}.npy", a)

        # --- zip the .npy files straight into an .npz, never loading them
        args.out.parent.mkdir(parents=True, exist_ok=True)
        need = sum((tmpdir / f"{n}.npy").stat().st_size
                   for n in list(FIELDS) + ["pids", "starts", "lengths", "is_val"])
        free = shutil.disk_usage(args.out.parent.resolve()).free
        print(f"  writing {need/1e9:.2f} GB, {free/1e9:.1f} GB free")
        if free < need * 1.15:
            raise SystemExit(f"refusing to write: need ~{need*1.15/1e9:.1f} GB")
        with zipfile.ZipFile(args.out, "w", zipfile.ZIP_STORED,
                             allowZip64=True) as z:
            for n in list(FIELDS) + ["pids", "starts", "lengths", "is_val"]:
                z.write(tmpdir / f"{n}.npy", arcname=f"{n}.npy")
        print(f"wrote {args.out} | {len(order):,} proteins | {total_res:,} residues "
              f"| {args.out.stat().st_size/1e6:.0f} MB")
        print("  NOTE: everything is marked training. Run ae2_split.py then "
              "ae2_setsplit.py on this file before using it.")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
