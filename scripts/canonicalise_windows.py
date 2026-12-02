"""Build a CONTIGUOUS-window paired table: raw and canonical latents plus
Ca geometry, for runs of adjacent residues.

results/canon_frames.parquet samples ~15 scattered residues per protein, so
genuinely adjacent pairs are scarce (691 in 5,625 rows) and no multi-residue
question can be asked of it. This builds windows of W adjacent residues so
that a joint model has real neighbours to coordinate.

Stores, per residue: raw and canonical latents, the backbone frame R, and the
Ca coordinate relative to the window centroid -- the last so a joint model can
be conditioned on geometry that a generator would actually have.

    .venv/bin/python scripts/canonicalise_windows.py --proteins 260 --window 6
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from laprot.canonical import backbone_frame, canonical_latents  # noqa: E402
from laprot.constants import AA_INDEX, ATOM37_INDEX  # noqa: E402
from laprot.encoder import Autoencoder  # noqa: E402
from laprot.features import load_atom37  # noqa: E402

iN, iCA, iC = (ATOM37_INDEX[a] for a in ("N", "CA", "C"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures", type=Path, default=Path("data/structures"))
    ap.add_argument("--ckpt", type=Path,
                    default=Path("checkpoints/AE1_ucond_512.ckpt"))
    ap.add_argument("--proteins", type=int, default=260)
    ap.add_argument("--window", type=int, default=6)
    ap.add_argument("--windows-per-protein", type=int, default=1)
    ap.add_argument("--min-plddt", type=float, default=70.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path,
                    default=Path("results/canon_windows.parquet"))
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    paths = sorted(args.structures.glob("*.pdb"))
    rng.shuffle(paths)
    ae = Autoencoder(args.ckpt)

    rows, done, W = [], 0, args.window
    for path in paths:
        if done >= args.proteins:
            break
        try:
            st = load_atom37(path)
        except Exception:
            continue
        L = len(st["resname"])
        if not 40 <= L <= 320:
            continue
        aa = np.array([AA_INDEX.get(r, 20) for r in st["resname"]])
        X, M = np.nan_to_num(st["coords"]), st["mask"]
        good = M[:, :3].all(1) & (st["plddt"] >= args.min_plddt) & (aa < 20)
        # contiguous runs of `good` residues, at least W long
        starts = [s for s in range(L - W + 1) if good[s:s + W].all()]
        if not starts:
            continue
        z_raw = ae.encode(X, M, aa, st["resseq"])["mean"]
        for s in rng.choice(starts, size=min(args.windows_per_protein,
                                             len(starts)), replace=False):
            idx = np.arange(s, s + W)
            z_can = canonical_latents(ae, X, M, aa, st["resseq"], idx)
            cen = X[idx, iCA].mean(0)
            for j, i in enumerate(idx):
                R = backbone_frame(X[i, iN], X[i, iCA], X[i, iC])
                rows.append(dict(
                    pid=path.stem, window=int(s), pos=j,
                    aa3=st["resname"][i], resi=int(i),
                    **{f"raw{k}": z_raw[i, k] for k in range(8)},
                    **{f"can{k}": z_can[j, k] for k in range(8)},
                    **{f"R{a}{b}": R[a, b] for a in range(3) for b in range(3)},
                    **{f"ca{c}": (X[i, iCA] - cen)[c] for c in range(3)}))
        done += 1
        if done % 20 == 0:
            print(f"  {done}/{args.proteins} proteins, {len(rows)} residues",
                  flush=True)

    df = pd.DataFrame(rows).dropna()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"\nwrote {args.out}: {len(df)} residues, {df.pid.nunique()} "
          f"proteins, window={W}")


if __name__ == "__main__":
    main()
