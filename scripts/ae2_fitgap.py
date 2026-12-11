"""Is the model data-limited or capacity-limited? Measure train and val alike.

The question this answers
-------------------------
When a run's curve flattens, the useful next lever depends on which side of
the fit it is stuck on. A model that scores much better on training data than
on held-out data is memorising and wants more data; a model that scores the
same on both is underfitting and wants more capacity, a better architecture,
or better optimisation. More data cannot help a model that cannot even fit
what it already has.

Why the training log cannot answer it
-------------------------------------
The trainer logs a training loss from a SINGLE batch at that step, whose
observed spread (0.00170-0.00202 on BIG) is as large as the train/val
difference being measured, and it reports validation using whichever of the
raw or EMA weights scores better -- normally EMA. So the logged ratio mixes
batch noise and EMA smoothing into what looks like a generalisation gap. On
BIG it read 0.85-0.94, i.e. validation apparently BETTER than training, which
would wrongly suggest no data shortage at all.

This script removes both confounds: the same weights, the same number of
batches, the same crop, the same deterministic seeds, on train and val alike.
The only difference between the two numbers is which proteins they came from.

It runs on CPU by default so it never competes with a training job for the
GPU; two MPS processes at once is the one thing that reliably wrecks a run.

Usage:
    python scripts/ae2_fitgap.py --ckpt checkpoints/ae2/FRESH_local.pt \
        --cache data/ae2_cache_big.npz --batches 16
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from laprot.ae2.data import Cache, collate              # noqa: E402
from laprot.ae2.model import AE2, AEConfig              # noqa: E402


def score(model, cache, n_batches, batch, crop, seed, device):
    """Mean loss over deterministic batches drawn from one split."""
    rng = np.random.default_rng(seed)
    tot = {"loss": 0.0, "struct": 0.0, "rmsd_sq": 0.0, "n_atom": 0.0}
    with torch.no_grad():
        for _ in range(n_batches):
            pick = rng.choice(len(cache), batch, replace=False)
            items = [cache.crop(int(i), crop, rng) for i in pick]
            b = collate(items, device=device, pad_to=crop)
            enc = model.encode(b, sample=False)
            dec = model.decode(enc["z"], b["coords_nm"][:, :, 1, :],
                               b["mask"], b["resseq"], R=enc["R"])
            out = model.loss(b, enc, dec)
            l = out[0] if isinstance(out, (tuple, list)) else out
            parts = out[1] if isinstance(out, (tuple, list)) and len(out) > 1 else {}
            tot["loss"] += float(l)
            if isinstance(parts, dict) and "struct" in parts:
                tot["struct"] += float(parts["struct"])
            # pooled all-atom RMSD, in Angstrom, accumulated as squared error
            am = b["atom_mask"]
            sq = ((dec["coords_nm"] - b["coords_nm"]) ** 2).sum(-1) * am
            tot["rmsd_sq"] += float(sq.sum()) * 100.0        # nm^2 -> A^2
            tot["n_atom"] += float(am.sum())
    return {"loss": tot["loss"] / n_batches,
            "struct": tot["struct"] / n_batches,
            "rmsd_A": (tot["rmsd_sq"] / max(tot["n_atom"], 1)) ** 0.5}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("data/ae2_cache_big.npz"))
    ap.add_argument("--batches", type=int, default=16)
    ap.add_argument("--batch", type=int, default=3)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--device", default="cpu",
                    help="cpu by default so a GPU training run is undisturbed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/ae2/fitgap.jsonl"))
    args = ap.parse_args()

    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = AE2(AEConfig(**blob["cfg"])).to(args.device)
    model.load_state_dict(blob["model"])
    model.eval()
    step = blob.get("step")
    print(f"{args.ckpt.name} @ step {step} | {args.device} | "
          f"{args.batches} batches x {args.batch} x crop {args.crop} per split")

    tr = Cache(args.cache, "train")
    va = Cache(args.cache, "val")
    # Same seed for both splits, so the crop choices are drawn identically and
    # only the underlying proteins differ.
    a = score(model, tr, args.batches, args.batch, args.crop, args.seed, args.device)
    b = score(model, va, args.batches, args.batch, args.crop, args.seed, args.device)

    print(f"\n  {'':10s} {'loss':>10s} {'rmsd A':>9s}")
    print(f"  {'train':10s} {a['loss']:10.6f} {a['rmsd_A']:9.4f}")
    print(f"  {'held-out':10s} {b['loss']:10.6f} {b['rmsd_A']:9.4f}")
    gap = b["loss"] / a["loss"] if a["loss"] else float("nan")
    print(f"  {'ratio':10s} {gap:10.3f} {b['rmsd_A']/a['rmsd_A']:9.3f}")
    if gap < 1.05:
        verdict = ("no generalisation gap: the model fits held-out data as well "
                   "as training data, so it is UNDERFITTING. More data cannot "
                   "help; capacity, architecture or optimisation is the lever.")
    elif gap < 1.25:
        verdict = ("small generalisation gap: data and capacity are roughly in "
                   "balance; both levers should pay a little.")
    else:
        verdict = ("large generalisation gap: the model is memorising, so it is "
                   "DATA-limited and more or more diverse data is the lever.")
    print(f"\n  {verdict}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a") as fh:
        fh.write(json.dumps(dict(ckpt=str(args.ckpt), step=step, train=a,
                                 val=b, loss_ratio=gap,
                                 batches=args.batches)) + "\n")


if __name__ == "__main__":
    main()
