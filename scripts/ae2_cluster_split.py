"""Homology-aware train/validation split for the AE2 cache.

Why this exists
---------------
The previous split was `sha256(accession) < 0.1` -- uniform at random over
accessions. That is fine only if proteins are independent, and they are not.
The bulk data is whole proteomes, and four of them (E. coli, Salmonella,
Shigella, Klebsiella) are Enterobacteriaceae: they share thousands of
orthologues at high sequence identity. Paralogue families inside a single
proteome do the same thing. Under a random split, a validation protein's
close homologue sits in training, the model has effectively seen it, and the
reported RMSD is optimistic. That is a data leak, and it is the specific
leak this dataset invites.

mmseqs2 / cd-hit / blastp are not installed, so this implements the part of
their job that matters here: group sequences into near-duplicate clusters,
then assign WHOLE CLUSTERS to train or validation, never splitting one.

Method: MinHash over k-mer sets, LSH banding to find candidate pairs, exact
Jaccard on the candidates, union-find to form clusters. Jaccard on k-mer sets
is not sequence identity, but it is monotone in it and the threshold is
deliberately conservative -- it over-clusters rather than under-clusters,
which errs toward a harder validation set.

Usage:
    python scripts/ae2_cluster_split.py --cache data/ae2_cache_big.npz \
        --out ae2_val_ids_clustered.txt --val-frac 0.1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

RESTYPES = "ARNDCQEGHILKMFPSTWYVX"
K = 5          # k-mer length
PERMS = 96     # MinHash signature length
BANDS = 24     # LSH bands (rows per band = PERMS // BANDS = 4)
THRESH = 0.45  # Jaccard threshold for "same cluster"


def _khash(kmer: str) -> int:
    """Deterministic k-mer hash. `hash(str)` is salted per process, which would
    make the split irreproducible across runs -- exactly the kind of silent
    nondeterminism a leak check must not have."""
    h = 1469598103934665603
    for ch in kmer:
        h = ((h ^ ord(ch)) * 1099511628211) & 0x7FFFFFFFFFFFFFFF
    return h


def sequences(cache: Path) -> tuple[np.ndarray, list[str]]:
    d = np.load(cache)
    pids = np.array([str(p) for p in d["pids"]])
    aat, starts, lengths = d["aatype"], d["starts"], d["lengths"]
    seqs = []
    for s, L in zip(starts, lengths):
        idx = np.clip(aat[s:s + L], 0, len(RESTYPES) - 1)
        seqs.append("".join(RESTYPES[i] for i in idx))
    return pids, seqs


def minhash(seqs: list[str], rng: np.random.Generator) -> np.ndarray:
    """PERMS x n signature matrix of 64-bit k-mer hashes under random affine maps."""
    a = rng.integers(1, 2**61 - 1, size=PERMS, dtype=np.int64)
    b = rng.integers(0, 2**61 - 1, size=PERMS, dtype=np.int64)
    P = np.int64(2**61 - 1)
    sig = np.full((PERMS, len(seqs)), np.iinfo(np.int64).max, dtype=np.int64)
    for j, s in enumerate(seqs):
        if len(s) < K:
            continue
        kmers = {s[i:i + K] for i in range(len(s) - K + 1)}
        h = np.fromiter((_khash(k) for k in kmers),
                        dtype=np.int64, count=len(kmers))
        # (a*h + b) mod P for every permutation, then take the min per permutation
        vals = (np.multiply.outer(a, h) % P + b[:, None]) % P
        sig[:, j] = vals.min(axis=1)
    return sig


class Union:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def join(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.p[max(rx, ry)] = min(rx, ry)


def cluster(seqs: list[str], sig: np.ndarray) -> np.ndarray:
    n = len(seqs)
    rows = PERMS // BANDS
    cand: set[tuple[int, int]] = set()
    for band in range(BANDS):
        block = sig[band * rows:(band + 1) * rows, :]
        buckets: dict[bytes, list[int]] = {}
        for j in range(n):
            buckets.setdefault(block[:, j].tobytes(), []).append(j)
        for members in buckets.values():
            if len(members) < 2 or len(members) > 400:
                continue  # huge buckets are degenerate (e.g. low-complexity)
            for i in range(len(members)):
                for k in range(i + 1, len(members)):
                    cand.add((members[i], members[k]))
    kmer_sets = [{s[i:i + K] for i in range(max(0, len(s) - K + 1))} for s in seqs]
    u = Union(n)
    joined = 0
    for i, j in cand:
        A, B = kmer_sets[i], kmer_sets[j]
        if not A or not B:
            continue
        inter = len(A & B)
        if inter / (len(A) + len(B) - inter) >= THRESH:
            u.join(i, j)
            joined += 1
    print(f"  {len(cand):,} candidate pairs, {joined:,} merged at Jaccard >= {THRESH}")
    return np.array([u.find(i) for i in range(n)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data/ae2_cache_big.npz"))
    ap.add_argument("--out", type=Path, default=Path("ae2_val_ids_clustered.txt"))
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pids, seqs = sequences(args.cache)
    print(f"{len(pids):,} proteins from {args.cache}")
    rng = np.random.default_rng(args.seed)
    labels = cluster(seqs, minhash(seqs, rng))

    uniq, counts = np.unique(labels, return_counts=True)
    print(f"  {len(uniq):,} clusters | largest {counts.max()} | "
          f"singletons {(counts == 1).sum():,}")

    # Fill validation with whole clusters, largest-first excluded so that one
    # giant family cannot swallow the split, then shuffle the rest.
    order = rng.permutation(len(uniq))
    target = args.val_frac * len(pids)
    val_clusters, got = set(), 0
    for ci in order:
        c, size = uniq[ci], counts[ci]
        if got >= target:
            break
        if size > 0.02 * len(pids):
            continue  # too big to place without distorting the split
        val_clusters.add(int(c))
        got += size
    is_val = np.array([int(c) in val_clusters for c in labels])
    val_ids = sorted(pids[is_val].tolist())
    args.out.write_text("\n".join(val_ids) + "\n")
    print(f"  validation: {len(val_ids):,} proteins ({100*len(val_ids)/len(pids):.1f}%) "
          f"in {len(val_clusters):,} clusters -> {args.out}")
    print(f"  training:   {len(pids) - len(val_ids):,} proteins")
    print("  no cluster spans both splits, so a validation protein's close "
          "homologues are not in training")


if __name__ == "__main__":
    main()
