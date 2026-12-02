"""Does a SHARED global frame help neighbouring residues coordinate?

This is the counter-hypothesis to the frame-entanglement result: raw latents
all sit in one common coordinate system, so neighbours can be compared
directly, whereas each canonical latent sits in its own frame. If that
coordination is worth something, neighbours should be MORE informative in raw
space than in canonical space.

DESIGN (chosen to keep architecture identical across the two spaces)
--------------------------------------------------------------------
Target is always ONE residue's 8-d latent -- the centre of a 6-residue
contiguous window. Only the CONDITIONING changes:

    none      nothing
    ca        the window's Ca coordinates, centred          (18 dims)
    nbr       the 5 neighbours' latents, SAME space         (40 dims)
    nbrshuf   neighbours taken from a DIFFERENT window      (40 dims)  <- control
    ca_nbr    both                                          (58 dims)

So for any given conditioning the two spaces get byte-identical architectures,
parameter counts, optimiser and budget, and the statistic

    dNbr(space) = score(ca) - score(ca_nbr)

is measured WITHIN a space, which is what makes the two comparable at all
(z_can is not a linear map of z_raw -- see the audit).

    dNbr(raw) > dNbr(can)  =>  the shared frame does buy coordination
    dNbr(raw) <= dNbr(can) =>  it does not

    .venv/bin/python scripts/surrogate_multires.py --seeds 6
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.surrogate_learnability import (  # noqa: E402
    train_arm, whiten_apply, whiten_fit)

RAW = [f"raw{k}" for k in range(8)]
CAN = [f"can{k}" for k in range(8)]
CA = ["ca0", "ca1", "ca2"]


CTX_BEFORE, CTX_AFTER = 2, 3          # 5 neighbours around each centre


def build(df: pd.DataFrame, cols: list[str], window: int):
    """Centre latent as target, its 5 sequence neighbours + Ca as context.

    A stored block of length W yields every centre that has the full
    neighbourhood, i.e. W - (CTX_BEFORE + CTX_AFTER) of them, so a long block
    amortises its encodes over many training rows instead of one. Centres from
    the same block overlap and are therefore correlated; the train/test split
    is by PROTEIN, so that correlation never straddles the split, but it does
    mean the effective sample size is below the row count.
    """
    g = df.sort_values(["pid", "window", "pos"])
    keys, Y, NBR, CAG = [], [], [], []
    for (pid, w), blk in g.groupby(["pid", "window"], sort=False):
        if len(blk) != window:
            continue
        z = blk[cols].to_numpy()
        ca = blk[CA].to_numpy()
        for mid in range(CTX_BEFORE, window - CTX_AFTER):
            lo, hi = mid - CTX_BEFORE, mid + CTX_AFTER + 1
            zw, caw = z[lo:hi], ca[lo:hi]
            keys.append((pid, w, mid))
            Y.append(z[mid])
            NBR.append(np.delete(zw, CTX_BEFORE, axis=0).ravel())
            CAG.append((caw - caw.mean(0)).ravel())
    return (np.array(keys, dtype=object), np.array(Y), np.array(NBR),
            np.array(CAG))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=Path,
                    default=Path("results/canon_windows.parquet"))
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--out", type=Path,
                    default=Path("results/surrogate_multires.csv"))
    args = ap.parse_args()

    df = pd.read_parquet(args.windows)
    W = int(df.pos.max()) + 1
    print(f"{len(df)} residues, {df.pid.nunique()} proteins, window={W}")

    rows = []
    for seed in range(args.seeds):
        rs = np.random.default_rng(1000 + seed)
        for tname, cols in (("raw", RAW), ("can", CAN)):
            keys, Y, NBR, CAG = build(df, cols, W)
            pids = np.array([k[0] for k in keys])
            upid = np.unique(pids)
            tepid = set(rs.permutation(upid)[:max(1, int(len(upid) * args.test_frac))])
            te = np.isin(pids, list(tepid))
            tr = ~te
            if seed == 0 and tname == "raw":
                print(f"  {len(Y)} windows, {tr.sum()} train / {te.sum()} test")

            mu, Linv = whiten_fit(Y[tr])          # TRAIN statistics only
            ytr, yte = whiten_apply(Y[tr], mu, Linv), whiten_apply(Y[te], mu, Linv)

            def std(a_tr, a_te):
                m, s = a_tr.mean(0), a_tr.std(0) + 1e-8
                return ((a_tr - m) / s).astype(np.float32), \
                       ((a_te - m) / s).astype(np.float32)

            ntr, nte = std(NBR[tr], NBR[te])
            ctr, cte = std(CAG[tr], CAG[te])
            # the negative control: neighbours from a DIFFERENT window, which
            # keeps the marginal distribution and destroys only the pairing
            ptr, pte = rs.permutation(len(ntr)), rs.permutation(len(nte))

            arms = {
                "none": (None, None),
                "ca": (ctr, cte),
                "nbr": (ntr, nte),
                "nbrshuf": (ntr[ptr], nte[pte]),
                "ca_nbr": (np.c_[ctr, ntr], np.c_[cte, nte]),
                "ca_nbrshuf": (np.c_[ctr, ntr[ptr]], np.c_[cte, nte[pte]]),
            }
            for cname, (a, b) in arms.items():
                t0 = time.time()
                r = train_arm(ytr, a, yte, b, seed, args.steps, args.batch,
                              args.lr, args.eval_every)
                rows.append(dict(seed=seed, target=tname, cond=cname,
                                 n_train=int(tr.sum()), n_test=int(te.sum()),
                                 score=r["score"], energy=r["energy"],
                                 steps_to_95pct=r["steps_to_95pct"],
                                 secs=round(time.time() - t0, 1)))
                print(f"  seed {seed} {tname:4s}|{cname:11s} "
                      f"score {r['score']:.4f}  energy {r['energy']:.4f}  "
                      f"{rows[-1]['secs']:.0f}s", flush=True)

    pd.DataFrame(rows).to_csv(args.out, index=False, float_format="%.5f")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
