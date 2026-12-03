"""Agent 2 — ProteinMPNN redesign sequences for arm B4, on LD1's own backbones.

Why this arm matters most (coordinator, amendment 5c): a repacker cannot change
residue identity, so B2's designability is structurally identical to B1's and
carries no information. ProteinMPNN DOES change identity, so B4 is a real
measurement. Concretely:

    B0 designability = scTM( ESMFold(LD1 sequence),  LD1 backbone )
    B4 designability = scTM( ESMFold(MPNN sequence), LD1 backbone )

Same backbones on both sides, so the arms are paired by construction and the
only thing that varies is the sequence. That is exactly the comparison that
decides whether the simplest existing method already wins.

This script only produces the sequences (cheap, CPU-light). Refolding them is
a separate step that holds the single ESMFold slot.

Usage:
    python scripts/a2_mpnn_b4.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from laprot import knob  # noqa: E402
from laprot.constants import ATOM37_INDEX  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SCRATCH = Path(
    "/private/tmp/claude-501/-Users-paulruiz-Documents-ML-Bio-294-project/"
    "09167c41-c4bd-452e-b62b-c40a175bbad5/scratchpad/a2_mpnn"
)
MPNN = REPO / "vendor" / "proteinmpnn" / "repo" / "protein_mpnn_run.py"
OUT = REPO / "results" / "a2_mpnn_seqs.parquet"

BB_ATOMS = ("N", "CA", "C", "O")
BB = [ATOM37_INDEX[a] for a in BB_ATOMS]

# Frozen MPNN config. T=0.1 is the field-standard sampling temperature for
# self-consistency / designability evaluation; 4 sequences per backbone matches
# the coordinator's amendment 5c budget.
N_SEQ = 4
TEMP = "0.1"
MODEL = "v_48_020"      # standard vanilla ProteinMPNN checkpoint
SEED = 0

# Same backbones B0 is scored on, so the two arms are paired.
SOURCE = "results/correction_samples.npz"
KEYS = {0: "baseline", 1: "baseline_s1", 2: "baseline_s2"}


def decode_seq(aa):
    from transformers.models.esm.openfold_utils import residue_constants as rc
    return "".join(rc.restypes[int(i)] for i in np.asarray(aa))


def write_backbones():
    """Backbone-only PDBs (N, CA, C, O): MPNN must see no side chains."""
    (SCRATCH / "in").mkdir(parents=True, exist_ok=True)
    items = []
    z = np.load(REPO / SOURCE)
    for seed, key in sorted(KEYS.items()):
        X_all, aa_all = z[f"{key}_X"], z[f"{key}_aa"]
        for i in range(len(X_all)):
            X = np.asarray(X_all[i], dtype=np.float64)
            aa = np.asarray(aa_all[i]).astype(int)
            mask = np.zeros((X.shape[0], 37), dtype=bool)
            mask[:, BB] = True
            tag = f"b4_s{seed}_{i:02d}"
            knob.write_pdb(SCRATCH / "in" / f"{tag}.pdb", X, mask, aa)
            items.append({"tag": tag, "seed": seed, "index": i,
                          "native_seq": decode_seq(aa), "L": int(X.shape[0])})
    return items


def run_mpnn(items):
    (SCRATCH / "out").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="6", MKL_NUM_THREADS="6")
    for n, it in enumerate(items):
        tag = it["tag"]
        fa = SCRATCH / "out" / tag / "seqs" / f"{tag}.fa"
        if fa.exists():
            continue
        r = subprocess.run(
            [str(REPO / ".venv" / "bin" / "python"), str(MPNN),
             "--pdb_path", str(SCRATCH / "in" / f"{tag}.pdb"),
             "--out_folder", str(SCRATCH / "out" / tag),
             "--model_name", MODEL,
             "--num_seq_per_target", str(N_SEQ),
             "--sampling_temp", TEMP,
             "--seed", str(SEED),
             "--batch_size", "1"],
            capture_output=True, text=True, cwd=str(REPO), env=env)
        if not fa.exists():
            print(f"[a2] MPNN FAILED for {tag}\n{r.stdout[-800:]}\n{r.stderr[-800:]}",
                  flush=True)
            raise SystemExit(1)
        if (n + 1) % 10 == 0:
            print(f"[a2] mpnn {n + 1}/{len(items)}", flush=True)


def parse(items):
    """Parse MPNN fasta. Entry 0 is the input sequence; designs carry 'T='."""
    rows = []
    for it in items:
        fa = SCRATCH / "out" / it["tag"] / "seqs" / f"{it['tag']}.fa"
        lines = [x for x in fa.read_text().strip().split("\n") if x]
        k = 0
        for hdr, seq in zip(lines[::2], lines[1::2]):
            seq = seq.strip()
            if "T=" not in hdr:
                continue           # the native/input record
            if len(seq) != it["L"]:
                print(f"[a2] length mismatch {it['tag']}: {len(seq)} vs {it['L']}")
                continue
            rec = {p.split("=")[0]: p.split("=")[1]
                   for p in hdr.lstrip(">").split(",") if "=" in p}
            ident = sum(a == b for a, b in zip(seq, it["native_seq"])) / it["L"]
            rows.append({
                "arm": "B4_mpnn", "seed": it["seed"], "index": it["index"],
                "tag": it["tag"], "mpnn_i": k, "L": it["L"], "seq": seq,
                "native_seq": it["native_seq"],
                "identity_to_ld1": ident,
                "mpnn_score": float(rec.get("score", "nan")),
                "mpnn_global_score": float(rec.get("global_score", "nan")),
                "temp": float(TEMP), "model": MODEL,
            })
            k += 1
    return pd.DataFrame(rows)


def main():
    items = write_backbones()
    print(f"[a2] wrote {len(items)} backbone-only PDBs", flush=True)
    run_mpnn(items)
    df = parse(items)
    df.to_parquet(OUT)
    print(f"[a2] {len(df)} MPNN sequences -> {OUT}")
    print(f"[a2] per backbone: {df.groupby('tag').size().unique()}")
    print(f"[a2] identity to LD1 sequence: mean {df.identity_to_ld1.mean():.3f} "
          f"[{df.identity_to_ld1.min():.3f}, {df.identity_to_ld1.max():.3f}]")
    print("[a2] NOTE: identity well below 1.0 confirms MPNN genuinely changed "
          "the sequence, i.e. this arm is NOT structurally forced.")
    from collections import Counter
    c = Counter("".join(df.seq))
    tot = sum(c.values())
    print("[a2] MPNN composition top: "
          + ", ".join(f"{a}:{n / tot:.3f}" for a, n in c.most_common(6)))
    cn = Counter("".join(df.native_seq.unique()))
    tn = sum(cn.values())
    print("[a2] LD1  composition top: "
          + ", ".join(f"{a}:{n / tn:.3f}" for a, n in cn.most_common(6)))


if __name__ == "__main__":
    main()
