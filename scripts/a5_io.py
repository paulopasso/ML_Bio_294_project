"""Atomic parquet writes.

Agent 3's rule, which is the cleanest statement of the hazard: "a cleanup path
that can write the real file is the shape of bug we're avoiding." Two distinct
failure shapes have now cost this project data:

  1. Agent 2: a `finally:` handler that re-wrote a shared file from STALE
     in-memory code when the process was killed, overwriting a 30-protein
     store with a 2-protein one.
  2. Agent 3: writing a compressed archive straight into the live file, where
     an interruption truncates it and destroys EVERY key, not just the one
     being written -- unrecoverable by refolding, only by regeneration.

My own writers had shape 2: `df.to_parquet(OUT)` directly onto the live path.
A backup copy first made it recoverable but did not make it safe. This writes
to a sibling temp file and then `os.replace`, which is atomic on POSIX: the
live path is either the old complete file or the new complete file, never a
partial one. No cleanup path here can touch the real file.
"""
from __future__ import annotations

import os
from pathlib import Path


def safe_parquet(df, path, backup=True):
    """Write `df` to `path` atomically. Returns the path written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if backup and path.exists():
        bak = path.with_suffix(path.suffix + ".bak")
        try:
            bak.write_bytes(path.read_bytes())
        except OSError:
            pass
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)          # atomic
    finally:
        if tmp.exists():
            try:
                tmp.unlink()           # only ever removes the TEMP file
            except OSError:
                pass
    return path
