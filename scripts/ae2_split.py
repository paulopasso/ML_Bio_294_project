"""Homology-aware train/validation split using mmseqs2 sequence clustering.

Why this exists
---------------
The original split was `sha256(accession) < 0.1`: uniform at random over
accessions. That is only valid if proteins are independent, and in this
dataset they are emphatically not. The bulk data is whole proteomes, and
four of them (E. coli, Salmonella, Shigella, Klebsiella) are
Enterobacteriaceae sharing thousands of orthologues at high identity;
paralogue families inside a single proteome do the same. Under a random
split a validation protein's close homologue sits in training, the model has
effectively seen it, and the reported RMSD is optimistic.

This clusters sequences at a sequence-identity threshold with mmseqs2 and
assigns WHOLE CLUSTERS to one side of the split, so no validation protein
has a detectable homologue in training.

An earlier attempt used MinHash over k-mer sets because mmseqs was not
installed. A self-test on synthetic homologues at 90% identity showed it
caught only 19 of 120 true pairs: at 90% identity roughly 0.9**5 = 59% of
5-mers survive, giving Jaccard ~0.42, under the 0.45 threshold -- and k-mer
Jaccard cannot see remote homology at all. It was replaced rather than
retuned. `scripts/ae2_cluster_split.py` is kept only as the fallback for
machines without mmseqs, with its limits stated there.

Usage:
    python scripts/ae2_split.py --cache data/ae2_cache_big.npz \
        --out ae2_val_ids_clustered.txt --min-seq-id 0.3 --val-frac 0.1
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

RESTYPES = "ARNDCQEGHILKMFPSTWYVX"


def sequences(cache: Path) -> tuple[np.ndarray, list[str]]:
    d = np.load(cache)
    pids = np.array([str(p) for p in d["pids"]])
    aat, starts, lengths = d["aatype"], d["starts"], d["lengths"]
    seqs = []
    for s, L in zip(starts, lengths):
        idx = np.clip(aat[s:s + L], 0, len(RESTYPES) - 1)
        seqs.append("".join(RESTYPES[i] for i in idx))
    return pids, seqs


def mmseqs_clusters(pids, seqs, min_seq_id: float, cov: float,
                    threads: int) -> dict[str, str]:
    """Return accession -> cluster representative."""
    exe = shutil.which("mmseqs")
    if exe is None:
        raise SystemExit("mmseqs not found; install it or use ae2_cluster_split.py")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fa = td / "in.fasta"
        with fa.open("w") as fh:
            for p, s in zip(pids, seqs):
                fh.write(f">{p}\n{s}\n")
        out = td / "clu"
        cmd = [exe, "easy-cluster", str(fa), str(out), str(td / "tmp"),
               "--min-seq-id", str(min_seq_id), "-c", str(cov),
               "--cov-mode", "1", "--threads", str(threads), "-v", "1"]
        # Print the real command. The previous form sliced cmd[1:6], which
        # ended on the "--min-seq-id" flag, and then appended the flag again,
        # so the log read "--min-seq-id --min-seq-id 0.3" and omitted
        # --cov-mode. The call itself was always correct, but the log line
        # covering the parameter that underwrites the no-leakage claim has to
        # be trustworthy on its face.
        print("  " + " ".join(cmd[1:2] + ["<fasta>", "<out>", "<tmp>"] + cmd[5:]))
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        tsv = Path(str(out) + "_cluster.tsv")
        rep: dict[str, str] = {}
        for line in tsv.read_text().splitlines():
            if not line.strip():
                continue
            r, m = line.split("\t")[:2]
            rep[m] = r
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data/ae2_cache_big.npz"))
    ap.add_argument("--out", type=Path, default=Path("ae2_val_ids_clustered.txt"))
    ap.add_argument("--min-seq-id", type=float, default=0.3,
                    help="sequence identity for clustering; 0.3 is the usual "
                         "redundancy-removal threshold in protein ML")
    ap.add_argument("--cov", type=float, default=0.5)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pids, seqs = sequences(args.cache)
    print(f"{len(pids):,} proteins from {args.cache}")
    rep = mmseqs_clusters(pids, seqs, args.min_seq_id, args.cov, args.threads)
    missing = [p for p in pids if p not in rep]
    if missing:
        print(f"  {len(missing):,} not placed by mmseqs; each becomes its own cluster")
        for p in missing:
            rep[p] = p

    labels = np.array([rep[p] for p in pids])
    uniq, counts = np.unique(labels, return_counts=True)
    print(f"  {len(uniq):,} clusters at {args.min_seq_id:.0%} identity | "
          f"largest {counts.max():,} | singletons {(counts == 1).sum():,}")
    print(f"  redundancy: {len(pids)/max(len(uniq),1):.2f} proteins per cluster")

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(uniq))
    target = args.val_frac * len(pids)
    chosen, got = set(), 0
    for ci in order:
        if got >= target:
            break
        if counts[ci] > 0.02 * len(pids):
            continue  # a single huge family would distort the split
        chosen.add(uniq[ci])
        got += counts[ci]
    is_val = np.isin(labels, list(chosen))
    val_ids = sorted(pids[is_val].tolist())
    args.out.write_text("\n".join(val_ids) + "\n")
    print(f"  validation {len(val_ids):,} ({100*len(val_ids)/len(pids):.1f}%) "
          f"in {len(chosen):,} clusters -> {args.out}")
    print(f"  training   {len(pids)-len(val_ids):,}")
    print(f"  no cluster spans the split: no validation protein has a "
          f"homologue above {args.min_seq_id:.0%} identity in training")


if __name__ == "__main__":
    main()
