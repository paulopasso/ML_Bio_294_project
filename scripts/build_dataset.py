#!/usr/bin/env python
"""Build the Part A dataset: one row per residue, with biophysics and latents.

Samples AFDB entries from La-Proteina's published training-ID list, applies the
paper's own structure filters, computes per-residue biophysical properties and
the La-Proteina latent z, and writes a single parquet so the features and the
latents can never fall out of alignment.

    python scripts/build_dataset.py --n 600 --out data/residues.parquet
"""
from __future__ import annotations

import argparse
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from laprot.afdb import fetch, make_session
from laprot.constants import AA_INDEX
from laprot.encoder import LATENT_DIM, Autoencoder
from laprot.features import ca_trace_features, residue_table

# La-Proteina's AFDB filters (paper App. C.1): length 32-512, mean pLDDT >= 80.
MIN_LEN, MAX_LEN, MIN_PLDDT = 32, 512, 80.0


def accession(afdb_id: str) -> str:
    """'AF-A0A1S2M172-F1-model_v4' -> 'A0A1S2M172'."""
    return afdb_id.split("-")[1]


def sample_ids(id_file: Path, n: int, seed: int) -> list[str]:
    """Draw n distinct accessions.

    `replace=False` is load-bearing: numpy's default is WITH replacement, and
    the ID list has 344,507 entries, so a 600-entry draw collides about 40% of
    the time. A collision is silent -- the file is already cached, so the same
    protein is appended to the table twice and counted twice in every
    population statistic (grouped CV keeps it out of two folds at least, since
    both copies share a pid).
    """
    ids = [ln.strip() for ln in id_file.read_text().splitlines() if ln.strip()]
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(ids), size=min(n, len(ids)), replace=False)
    return [accession(ids[i]) for i in picks]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=Path, default=Path("data/AFDB_IDs-512.txt"))
    ap.add_argument("--n", type=int, default=600, help="entries to attempt")
    ap.add_argument("--out", type=Path, default=Path("data/residues.parquet"))
    ap.add_argument("--structures", type=Path, default=Path("data/structures"))
    ap.add_argument("--ckpt", type=Path, default=Path("checkpoints/AE1_ucond_512.ckpt"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    accs = sample_ids(args.ids, args.n, args.seed)
    print(f"sampled {len(accs)} accessions from {args.ids}")

    session = make_session(pool=args.workers * 2)
    with ThreadPoolExecutor(args.workers) as pool:
        got = list(pool.map(lambda a: (a, *fetch(a, args.structures, session)), accs))
    ok = [(a, p, m) for a, p, m in got if p is not None]
    from collections import Counter
    fails = Counter(m for _, p, m in got if p is None)
    print(f"downloaded {len(ok)}/{len(accs)}" + (f" | failures: {dict(fails)}" if fails else ""))

    ae = Autoencoder(str(args.ckpt))
    rows, skipped = [], {"length": 0, "plddt": 0, "error": 0}

    for i, (acc, path, meta) in enumerate(ok, 1):
        try:
            df = residue_table(path, acc)
        except Exception:
            skipped["error"] += 1
            continue
        if not MIN_LEN <= len(df) <= MAX_LEN:
            skipped["length"] += 1
            continue
        if df.plddt.mean() < MIN_PLDDT:
            skipped["plddt"] += 1
            continue

        from laprot.features import load_atom37
        st = load_atom37(path)
        aatype = np.array([AA_INDEX[r] for r in st["resname"]])
        enc = ae.encode(st["coords"], st["mask"], aatype, st["resseq"])

        ca = st["coords"][:, 1, :]
        caf, canames = ca_trace_features(ca, st["resseq"])
        df = df.assign(
            mean_plddt=df.plddt.mean(),
            **{f"z{k}": enc["mean"][:, k] for k in range(LATENT_DIM)},
            **{f"ls{k}": enc["log_scale"][:, k] for k in range(LATENT_DIM)},
            **{n: caf[:, j] for j, n in enumerate(canames)},
        )
        rows.append(df)
        if i % 50 == 0:
            print(f"  {i}/{len(ok)} processed, {sum(len(r) for r in rows)} residues")

    out = pd.concat(rows, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    print(f"\nwrote {args.out}: {out.pid.nunique()} proteins, {len(out)} residues")
    print("skipped:", skipped)
    print("SS3:", out.ss3.value_counts(normalize=True).round(3).to_dict())
    print("len range:", out.groupby('pid').size().min(), "-", out.groupby('pid').size().max())


if __name__ == "__main__":
    main()
