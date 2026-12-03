"""Is the frame-entangled latent actually HARDER to learn generatively?

The interpretability result is that `z` is written relative to the global frame
(README 1, 3c).  That is a statement about how the code is *arranged*, and it
does not by itself imply the generator pays anything for it: conditioned on the
backbone -- which fixes the residue's frame R -- the raw latent could in
principle be just a rotated view of the canonical one, learnable at no extra
cost.  Equally, a shared global frame might HELP, by letting neighbouring
residues' codes live in one coordinate system.  This script tries to decide
between those, cheaply, with a frozen AE1 and small surrogate flow models.

WHY THE OBVIOUS EXPERIMENT IS INVALID
-------------------------------------
`z_can` is not a linear map of `z_raw`: laprot.canonical.canonical_latents
RE-ENCODES the rotated structure, so the two live in genuinely different
spaces with different covariance and different higher-order structure.  Any
comparison of "loss on raw" against "loss on canonical" is therefore
apples-to-oranges, and whichever space happens to have the smaller-scale or
more Gaussian marginal wins for free.  Two defences:

  1. Both targets are WHITENED on training statistics, so a model that
     predicts the mean has identical loss in both spaces.  Scores are reported
     as a fraction of that trivial baseline, which makes them dimensionless.
  2. The PRIMARY statistic is within-space and so needs no cross-space
     comparison at all: how much does conditioning on the frame R help?
     Frame-free code  => knowing R is worth ~nothing.
     Frame-entangled  => knowing R is worth a lot.
     The headline is the difference of those two differences.

ARMS
----
    target in {raw, can}  x  conditioning in {none, R}
Grouped split by protein, several seeds, paired across seeds.

    .venv/bin/python scripts/surrogate_learnability.py --seeds 5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

RAW = [f"raw{k}" for k in range(8)]
CAN = [f"can{k}" for k in range(8)]
RCOLS = [f"R{i}{j}" for i in range(3) for j in range(3)]
D = 8


# ---------------------------------------------------------------- whitening
def whiten_fit(x: np.ndarray, shrink: float = 1e-6):
    """Mean + inverse Cholesky factor, fitted on TRAIN only.

    Whitening is affine, and the raw->canonical relation is not, so this does
    not make the two spaces equivalent -- it only removes the part of the
    difference that is pure scale, which would otherwise dominate.
    """
    mu = x.mean(0)
    c = np.cov((x - mu).T) + shrink * np.eye(x.shape[1])
    L = np.linalg.cholesky(c)
    return mu, np.linalg.inv(L)


def whiten_apply(x, mu, Linv):
    return (x - mu) @ Linv.T


# ------------------------------------------------------------------- model
class Velocity(nn.Module):
    """v(x_t, t, c) for rectified flow. Deliberately small and identical
    across arms, so capacity cannot explain any difference."""

    def __init__(self, d: int = D, cond: int = 0, width: int = 128,
                 depth: int = 3, bilinear: bool = False):
        super().__init__()
        self.cond, self.bilinear = cond, bilinear
        # The raw target needs the model to apply the residue's rotation to
        # the latent, which is an INTERACTION between x_t and R. A plain MLP
        # has to discover that; `bilinear` hands it over explicitly, as the
        # outer product x (x) c. Comparing the two says whether the raw
        # penalty is intrinsic or merely an inductive-bias problem.
        n_in = d + 1 + cond + (d * cond if bilinear else 0)
        layers = []
        for _ in range(depth):
            layers += [nn.Linear(n_in, width), nn.SiLU()]
            n_in = width
        layers += [nn.Linear(n_in, d)]
        self.net = nn.Sequential(*layers)

    def forward(self, x, t, c=None):
        h = [x, t[:, None]]
        if self.cond:
            h.append(c)
            if self.bilinear:
                h.append((x[:, :, None] * c[:, None, :]).reshape(len(x), -1))
        return self.net(torch.cat(h, dim=1))


def train_arm(x1: np.ndarray, c: np.ndarray | None, xte: np.ndarray,
              cte: np.ndarray | None, seed: int, steps: int, batch: int,
              lr: float, eval_every: int, bilinear: bool = False) -> dict:
    """Train one rectified-flow model; return its held-out curve and score."""
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    ncond = 0 if c is None else c.shape[1]
    model = Velocity(cond=ncond, bilinear=bilinear)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    X1 = torch.tensor(x1, dtype=torch.float32)
    C = None if c is None else torch.tensor(c, dtype=torch.float32)
    X1te = torch.tensor(xte, dtype=torch.float32)
    Cte = None if cte is None else torch.tensor(cte, dtype=torch.float32)

    # A FIXED held-out evaluation set of (x0, t) pairs, so the curve is not
    # noise: the same noise and times score every checkpoint and every arm.
    ev = torch.Generator().manual_seed(12345)
    n_ev = 16
    x0_ev = torch.randn(n_ev, *X1te.shape, generator=ev)
    t_ev = torch.rand(n_ev, len(X1te), generator=ev)

    def heldout() -> float:
        model.eval()
        with torch.no_grad():
            num = den = 0.0
            for r in range(n_ev):
                x0, t = x0_ev[r], t_ev[r]
                xt = (1 - t[:, None]) * x0 + t[:, None] * X1te
                v = X1te - x0
                pred = model(xt, t, Cte)
                num += ((pred - v) ** 2).sum().item()
                den += (v ** 2).sum().item()      # loss of predicting zero
        model.train()
        return num / den                          # 0 = perfect, 1 = trivial

    curve = []
    for s in range(1, steps + 1):
        idx = g.integers(0, len(X1), batch)
        x1b = X1[idx]
        cb = None if C is None else C[idx]
        x0 = torch.randn(batch, D)
        t = torch.rand(batch)
        xt = (1 - t[:, None]) * x0 + t[:, None] * x1b
        loss = ((model(xt, t, cb) - (x1b - x0)) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if s % eval_every == 0 or s == steps:
            curve.append((s, heldout()))

    final = min(v for _, v in curve)
    # sample efficiency: first step within 5% of this run's own best
    reach = next((s for s, v in curve if v <= final * 1.05), curve[-1][0])
    ed = energy_distance(sample_model(model, Cte, len(X1te), nsteps=50),
                         X1te.numpy())
    return {"score": final, "steps_to_95pct": reach, "curve": curve,
            "energy": ed}


@torch.no_grad()
def sample_model(model, c, n: int, nsteps: int = 50, seed: int = 999):
    """Euler-integrate the learned velocity field from noise to data."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, D, generator=g)
    dt = 1.0 / nsteps
    for k in range(nsteps):
        t = torch.full((n,), k * dt)
        x = x + model(x, t, c) * dt
    model.train()
    return x.numpy()


def energy_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Generation quality: a proper metric between two samples, so it is
    zero only when the distributions match. Reported inside one target space;
    comparing it across spaces carries the same caveat as the score does."""
    def md(a, b):
        return float(np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2)
                             .sum(-1)).mean())
    return 2 * md(x, y) - md(x, x) - md(y, y)


# --------------------------------------------------------------- the checks
def information_check(df, tr, te) -> dict:
    """Counterargument 1: canonicalisation might simply DESTROY information,
    which would make the whole comparison unfair. Ask how well each space
    predicts the other given R -- a large asymmetry would be a red flag."""
    from sklearn.linear_model import Ridge
    out = {}
    for src, dst, name in ((RAW, CAN, "raw+R->can"), (CAN, RAW, "can+R->raw")):
        Xtr = np.c_[df.loc[tr, src].to_numpy(), df.loc[tr, RCOLS].to_numpy()]
        Xte = np.c_[df.loc[te, src].to_numpy(), df.loc[te, RCOLS].to_numpy()]
        Ytr = df.loc[tr, dst].to_numpy()
        Yte = df.loc[te, dst].to_numpy()
        m = Ridge(alpha=1.0).fit(Xtr, Ytr)
        p = m.predict(Xte)
        ss = ((Yte - p) ** 2).sum()
        tot = ((Yte - Ytr.mean(0)) ** 2).sum()
        out[name] = 1 - ss / tot
    return out


def neighbour_check(df, tr, te, window: int = 4) -> dict:
    """Counterargument 2: a SHARED global frame may help, by making
    neighbouring residues' codes mutually predictable. If raw neighbours
    predict each other better than canonical ones do, frame entanglement is
    buying the generator something, which offsets its cost."""
    from sklearn.linear_model import Ridge
    out = {}
    d = df.sort_values(["pid", "resi"])
    prev = d.groupby("pid").shift(1)
    gap = d["resi"] - prev["resi"]
    ok = prev["resi"].notna() & (gap >= 1) & (gap <= window)
    for cols, name in ((RAW, "raw"), (CAN, "can")):
        X = prev.loc[ok, cols].to_numpy()
        Y = d.loc[ok, cols].to_numpy()
        pid = d.loc[ok, "pid"].to_numpy()
        itr = np.isin(pid, df.loc[tr, "pid"].unique())
        ite = np.isin(pid, df.loc[te, "pid"].unique())
        m = Ridge(alpha=1.0).fit(X[itr], Y[itr])
        p = m.predict(X[ite])
        ss = ((Y[ite] - p) ** 2).sum()
        tot = ((Y[ite] - Y[itr].mean(0)) ** 2).sum()
        out[f"{name}_neighbour_r2"] = 1 - ss / tot
        out[f"{name}_n"] = int(ite.sum())
    out["window"] = window
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", type=Path,
                    default=Path("results/canon_frames.parquet"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--out", type=Path,
                    default=Path("results/surrogate_learnability.csv"))
    args = ap.parse_args()

    df = pd.read_parquet(args.paired).reset_index(drop=True)
    print(f"{len(df)} paired residues, {df.pid.nunique()} proteins")

    rows, extra = [], []
    for seed in range(args.seeds):
        # grouped split BY PROTEIN, redrawn per seed so the estimate is not
        # hostage to one lucky partition
        rs = np.random.default_rng(1000 + seed)
        pids = df.pid.unique()
        tepid = set(rs.permutation(pids)[:max(1, int(len(pids) * args.test_frac))])
        te = df.index[df.pid.isin(tepid)]
        tr = df.index[~df.pid.isin(tepid)]

        if seed == 0:
            extra.append({"check": "information", "seed": seed,
                          **information_check(df, tr, te)})
            extra.append({"check": "neighbour", "seed": seed,
                          **neighbour_check(df, tr, te)})

        Rtr = df.loc[tr, RCOLS].to_numpy().astype(np.float32)
        Rte = df.loc[te, RCOLS].to_numpy().astype(np.float32)
        # ss3 + RSA, when the annotated table is used. This is the only
        # control that can separate "R is the frame" from "R is a proxy for
        # secondary structure or burial": shuffling R destroys a proxy too,
        # so it is blind to that alternative, whereas conditioning on ss/RSA
        # directly and then adding R on top is not.
        has_ss = {"ss3", "rsa"} <= set(df.columns)
        if has_ss:
            oh = pd.get_dummies(df["ss3"]).reindex(columns=["H", "E", "C"],
                                                   fill_value=0)
            S = np.c_[oh.to_numpy(float), df["rsa"].to_numpy()]
            Str = S[df.index.get_indexer(tr)].astype(np.float32)
            Ste = S[df.index.get_indexer(te)].astype(np.float32)
        for tname, cols in (("raw", RAW), ("can", CAN)):
            ytr = df.loc[tr, cols].to_numpy()
            yte = df.loc[te, cols].to_numpy()
            mu, Linv = whiten_fit(ytr)              # TRAIN statistics only
            wtr, wte = whiten_apply(ytr, mu, Linv), whiten_apply(yte, mu, Linv)
            # Rshuf is the control that makes dR(raw) mean anything: the
            # SAME 9 extra input dimensions, carrying frames belonging to
            # other residues. If a gain survives shuffling, the gain was
            # about input width, not about the frame.
            sh = rs.permutation(len(Rtr))
            she = rs.permutation(len(Rte))
            arms = [("none", None, None, False), ("R", Rtr, Rte, False),
                    ("Rshuf", Rtr[sh], Rte[she], False),
                    ("Rbil", Rtr, Rte, True)]
            if has_ss:
                arms += [("ss", Str, Ste, False),
                         ("ssR", np.c_[Str, Rtr], np.c_[Ste, Rte], False)]
            for cname, ctr, cte, bil in arms:
                t0 = time.time()
                r = train_arm(wtr, ctr, wte, cte, seed, args.steps,
                              args.batch, args.lr, args.eval_every,
                              bilinear=bil)
                rows.append(dict(seed=seed, target=tname, cond=cname,
                                 n_train=len(tr), n_test=len(te),
                                 score=r["score"], energy=r["energy"],
                                 steps_to_95pct=r["steps_to_95pct"],
                                 secs=round(time.time() - t0, 1)))
                print(f"  seed {seed} {tname:4s}|{cname:4s}  "
                      f"score {r['score']:.4f}  "
                      f"energy {r['energy']:.4f}  "
                      f"steps {r['steps_to_95pct']:5d}  "
                      f"{rows[-1]['secs']:.0f}s", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False, float_format="%.5f")
    pd.DataFrame(extra).to_csv(
        args.out.with_name(args.out.stem + "_checks.csv"), index=False,
        float_format="%.4f")
    print(f"\nwrote {args.out}")
    print(json.dumps(extra, indent=2, default=float))


if __name__ == "__main__":
    main()
