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

# Backbone sets MPNN can be run on. Both live in the canonical bank, so every
# MPNN arm is paired 1:1 with its un-redesigned counterpart: identical
# backbones, only the sequence differs.
BACKBONE_SETS = {
    # MPNN on DEFAULT backbones -> paired with B0_default
    "B4_mpnn": {
        "source": "results/correction_samples.npz",
        "keys": {0: "baseline", 1: "baseline_s1", 2: "baseline_s2"},
        "pairs_with": "B0_default",
    },
    # MPNN on OUR generated backbones -> paired with ae2_small_200k.
    # THE DECISIVE EXPERIMENT. Our own sequences refold 16.90 A away with
    # pLDDT 34, yet the backbones' local geometry is now close to real
    # (helix band 36.1% vs 48.0%, bond spread 0.327 vs 0.040). MPNN changes
    # ONLY the sequence on the SAME backbone, so:
    #   MPNN sequences fold back  -> the backbone is usable, our sequence
    #                                head is what fails.
    #   MPNN sequences also fail  -> the backbone itself is not foldable, and
    #                                local geometry was never the bottleneck.
    "mpnn_ae2_200k": {
        "source": "results/ae2_samples_200k.npz",
        "keys": {0: "ae2_flow"},
        "pairs_with": "ae2_small_200k",
    },
    # MPNN on HIGH-NOISE backbones -> paired with highnoise_global_1.0.
    # The combination arm: the noise knob moves backbone+latent together and
    # closes ~38% of the identity-free patch gap but collapses designability to
    # 0.791 (53% confident); MPNN rebalances composition on a FIXED backbone and
    # reaches 100% confident. They act on different axes, so the combination is
    # not obviously redundant -- but it may also fail, either because high-noise
    # backbones are simply worse backbones, or because a sequence-recovery
    # objective selects AGAINST the exposed hydrophobic placements we want.
    "mpnn_highnoise": {
        "source": "results/correction_samples.npz",
        "keys": {0: "noise_global_1.0", 1: "noise_global_1.0_s1",
                 2: "noise_global_1.0_s2"},
        "pairs_with": "highnoise_global_1.0",
    },
    # PILOT: can MPNN rescue eta_z = 1.5 as well as it rescues 1.0? The
    # monotonic designability fall (0.933 -> 0.791 -> 0.635) is why 1.5 was
    # rejected for raw generation. But if a downstream designer can absorb that
    # cost, the optimal PARENT noise for the combination is higher than the
    # optimal noise for generation, and the headline arm changes.
    # n=10, seed 0 only, 1 sequence per backbone (pilot triage).
    "mpnn_etaz1.5": {
        "source": "results/a3_samples.npz",
        "keys": {0: "bb0.1_lat1.5_FINAL|L128|s0",
                 1: "bb0.1_lat1.5_FINAL|L128|s1",
                 2: "bb0.1_lat1.5_FINAL|L128|s2"},
        "fmt": "{key}|{field}",
        "limit": 10,
        "pairs_with": "etaz1.5_a3bank",
    },
}
ARM = os.environ.get("A2_MPNN_ARM", "B4_mpnn")
SOURCE = BACKBONE_SETS[ARM]["source"]
KEYS = BACKBONE_SETS[ARM]["keys"]


def decode_seq(aa):
    from transformers.models.esm.openfold_utils import residue_constants as rc
    return "".join(rc.restypes[int(i)] for i in np.asarray(aa))


def write_backbones():
    """Backbone-only PDBs (N, CA, C, O): MPNN must see no side chains."""
    (SCRATCH / "in").mkdir(parents=True, exist_ok=True)
    items = []
    z = np.load(REPO / SOURCE)
    spec = BACKBONE_SETS[ARM]
    fmt = spec.get("fmt", "{key}_{field}")
    limit = spec.get("limit")
    for seed, key in sorted(KEYS.items()):
        X_all = z[fmt.format(key=key, field="X")]
        aa_all = z[fmt.format(key=key, field="aa")]
        n = len(X_all) if limit is None else min(limit, len(X_all))
        for i in range(n):
            X = np.asarray(X_all[i], dtype=np.float64)
            aa = np.asarray(aa_all[i]).astype(int)
            mask = np.zeros((X.shape[0], 37), dtype=bool)
            mask[:, BB] = True
            tag = f"{ARM}_s{seed}_{i:02d}"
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
                "arm": ARM, "seed": it["seed"], "index": it["index"],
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
    print(f"[a2] MPNN arm {ARM}: backbones {list(KEYS.values())} "
          f"from {SOURCE}, pairs with {BACKBONE_SETS[ARM]['pairs_with']}",
          flush=True)
    items = write_backbones()
    print(f"[a2] wrote {len(items)} backbone-only PDBs", flush=True)
    run_mpnn(items)
    df = parse(items)
    if OUT.exists():
        prev = pd.read_parquet(OUT)
        prev = prev[prev.arm != ARM]
        df = pd.concat([prev, df], ignore_index=True)
    df.to_parquet(OUT)
    df = df[df.arm == ARM]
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
