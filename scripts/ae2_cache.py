#!/usr/bin/env python
"""Cache data/structures as flat Atom37 arrays for AE2 training.

La-Proteina's own AFDB filters (paper App. C.1): length 32-512, mean
pLDDT >= 80. The split is by protein and by a hash of the accession, so it
is stable as the directory grows -- `--proteins N` is not a reproducible
selector (README section 3c learned this the hard way) and nothing here uses
directory order.

    python scripts/ae2_cache.py --out data/ae2_cache.npz
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from laprot.constants import AA_INDEX
from laprot.features import load_atom37

MIN_LEN, MAX_LEN, MIN_PLDDT = 32, 512, 80.0


def val_fraction(pid: str) -> float:
    """Deterministic uniform in [0,1) from the accession alone."""
    h = hashlib.sha256(pid.encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def one(path_str: str):
    path = Path(path_str)
    try:
        st = load_atom37(path)
    except Exception as e:
        return path.stem, None, f"parse:{type(e).__name__}"
    L = len(st["resname"])
    if not (MIN_LEN <= L <= MAX_LEN):
        return path.stem, None, "length"
    if float(st["plddt"].mean()) < MIN_PLDDT:
        return path.stem, None, "plddt"
    try:
        aatype = np.array([AA_INDEX[r] for r in st["resname"]], dtype=np.int8)
    except KeyError:
        return path.stem, None, "aatype"
    coords = np.nan_to_num(st["coords"], nan=0.0) * st["mask"][..., None]
    return path.stem, (coords.astype(np.float16), st["mask"],
                       aatype, st["plddt"].astype(np.float16),
                       st["resseq"].astype(np.int32)), "ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures", type=Path, nargs="+",
                    default=[Path("data/structures")],
                    help="one or more directories of .pdb files; the random "
                         "AFDB sample and the bulk proteomes live in separate "
                         "directories and are both wanted")
    ap.add_argument("--out", type=Path, default=Path("data/ae2_cache.npz"))
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val-ids", type=Path, default=Path("ae2_val_ids.txt"),
                    help="File of accessions, one per line, to use as THE "
                         "validation set. Without it the split is a hash of "
                         "each accession, so enlarging the dataset silently "
                         "moves ~10%% of the new proteins into validation and "
                         "any comparison against a previously measured "
                         "reference quietly changes its own test set.")
    args = ap.parse_args()

    seen: dict[str, str] = {}
    for d in args.structures:
        n0 = len(seen)
        for p in sorted(d.glob("*.pdb")):
            seen.setdefault(p.stem, str(p))   # first directory wins on collision
        print(f"  {d}: {len(list(d.glob('*.pdb')))} pdb files, "
              f"{len(seen)-n0} new accessions")
    files = [seen[k] for k in sorted(seen)]
    print(f"{len(files)} unique accessions across {len(args.structures)} directories")
    from collections import Counter
    why = Counter()
    keep = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (pid, rec, status) in enumerate(pool.map(one, files, chunksize=16), 1):
            why[status] += 1
            if rec is not None:
                keep.append((pid, rec))
            if i % 500 == 0:
                print(f"  {i}/{len(files)} kept {len(keep)}", flush=True)
    print("status:", dict(why))

    keep.sort(key=lambda kv: kv[0])
    pids = np.array([p for p, _ in keep])
    lengths = np.array([r[0].shape[0] for _, r in keep], dtype=np.int32)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
    if args.val_ids:
        frozen = {l.strip() for l in args.val_ids.read_text().split() if l.strip()}
        is_val = np.array([p in frozen for p in pids])
        missing = frozen - set(pids.tolist())
        print(f"frozen val split: {int(is_val.sum())} of {len(frozen)} requested"
              + (f" | {len(missing)} no longer present" if missing else ""))
        if missing:
            raise SystemExit(f"refusing to write: {len(missing)} frozen val "
                             f"accessions are missing, so the test set would "
                             f"shrink: {sorted(missing)[:5]}")
    else:
        is_val = np.array([val_fraction(p) < args.val_frac for p in pids])

    # Assemble by filling preallocated arrays and dropping each record as it
    # is copied, rather than np.concatenate over a list that is still fully
    # alive. The list-plus-concatenate form holds two complete copies at once:
    # measured at 266 bytes/residue, a 45,000-protein build peaks near 4.3 GB
    # instead of 2.2 GB, and this machine has run with swap nearly full.
    total = int(lengths.sum())
    fields = [("coords", (total, 37, 3), np.float16),
              ("mask", (total, 37), bool),
              ("aatype", (total,), keep[0][1][2].dtype),
              ("plddt", (total,), np.float16),
              ("resseq", (total,), np.int32)]
    out = {n: np.empty(sh, dt) for n, sh, dt in fields}
    at = 0
    for i, (_, rec) in enumerate(keep):
        n = rec[0].shape[0]
        for j, (name, _, _) in enumerate(fields):
            out[name][at:at + n] = rec[j]
        at += n
        keep[i] = (None, None)          # free this record now, not at the end
    assert at == total, f"filled {at} of {total} residues"
    out.update(pids=pids, starts=starts, lengths=lengths, is_val=is_val)
    del keep

    args.out.parent.mkdir(parents=True, exist_ok=True)
    need = sum(a.nbytes for a in out.values()) / 1e9
    free = __import__("shutil").disk_usage(args.out.parent.resolve()).free / 1e9
    print(f"  writing {need:.2f} GB, {free:.1f} GB free on that volume", flush=True)
    if free < need * 1.3:
        raise SystemExit(f"refusing to write: need ~{need*1.3:.1f} GB headroom, "
                         f"have {free:.1f} GB")
    np.savez(args.out, **out)
    mb = args.out.stat().st_size / 1e6
    print(f"wrote {args.out} | {len(pids)} proteins "
          f"({is_val.sum()} val) | {lengths.sum()} residues | {mb:.0f} MB")
    print(f"length: median {np.median(lengths):.0f} "
          f"mean {lengths.mean():.0f} min {lengths.min()} max {lengths.max()}")


if __name__ == "__main__":
    main()
