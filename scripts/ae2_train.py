#!/usr/bin/env python
"""Train one AE2 arm. Logs wall-clock as a first-class metric.

    python scripts/ae2_train.py --arm local  --steps 4000 --tag pilot
    python scripts/ae2_train.py --arm global --steps 4000 --tag pilot

Everything that is not the arm is shared, so two runs that differ only in
`--arm` are a controlled comparison. The run writes

    results/ae2/<tag>_<arm>.jsonl   one line per log step
    results/ae2/<tag>_<arm>.json    final summary, incl. params and seconds
    checkpoints/ae2/<tag>_<arm>.pt  weights (EMA and raw)

Validation is on held-out PROTEINS (hash split, `scripts/ae2_cache.py`), with
a fixed set of crops drawn once so the curve is not noisy in the split.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from laprot.ae2.data import Cache, batches, collate
from laprot.ae2.model import AEConfig, AE2, n_params


def lr_at(step: int, total: int, base: float, warmup: int,
          const: bool = False) -> float:
    """Warmup then cosine to a 5% floor; `const` holds `base` flat.

    `step` is the GLOBAL step, so a continuation run must pass
    --start-step. Without it the schedule restarts: warmup climbs back to
    `base` and the cosine begins again, which on a model already annealed to
    the 5% floor is a 20x jump in learning rate -- a warm restart, not a
    continuation. That silently invalidates any projection fitted on a single
    cosine run, so continuations either pass --start-step or use --const-lr.
    """
    if const:
        return base
    if step < warmup:
        return base * (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * t)))


@torch.no_grad()
def evaluate(model, val_batches, kl_weight: float) -> dict:
    model.eval()
    acc = {}
    n = 0
    for b in val_batches:
        enc, dec = model(b, sample=False)
        _, m = model.loss(b, enc, dec, kl_weight=kl_weight)
        w = int(b["mask"].sum())
        for k, v in m.items():
            acc[k] = acc.get(k, 0.0) + float(v) * w
        n += w
    model.train()
    return {k: v / n for k, v in acc.items()}


class EMA:
    """Exponential moving average of the weights, as La-Proteina trains with."""

    def __init__(self, model, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()
                       if v.dtype.is_floating_point}

    def update(self, model, step: int = 10**9):
        # Warm the horizon up, or a short run reports a validation curve for
        # weights that are still mostly the initialisation.
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1 - d)

    def swap_in(self, model):
        self.backup = {k: model.state_dict()[k].detach().clone() for k in self.shadow}
        model.load_state_dict(self.shadow, strict=False)

    def swap_out(self, model):
        model.load_state_dict(self.backup, strict=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("local", "global"), required=True)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--cache", type=Path, default=Path("data/ae2_cache.npz"))
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--start-step", type=int, default=0,
                    help="global step this run continues from; shifts the LR "
                         "schedule so a resume does not re-run warmup")
    ap.add_argument("--const-lr", action="store_true",
                    help="hold --lr flat instead of warmup+cosine; the safe "
                         "choice when continuing from an annealed checkpoint")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--kl-weight", type=float, default=1e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--val-batches", type=int, default=12)
    # architecture
    ap.add_argument("--token-dim", type=int, default=256)
    ap.add_argument("--pair-dim", type=int, default=64)
    ap.add_argument("--enc-layers", type=int, default=6)
    ap.add_argument("--dec-layers", type=int, default=6)
    ap.add_argument("--nheads", type=int, default=8)
    ap.add_argument("--latent-dim", type=int, default=8)
    ap.add_argument("--no-normalize-latent", action="store_true")
    ap.add_argument("--resume", type=Path, default=None,
                    help="continue from a checkpoint: load weights and EMA and "
                         "run a fresh (usually short, annealing) schedule. "
                         "Insurance for a long run that has to be cut short.")
    ap.add_argument("--empty-cache-every", type=int, default=200,
                    help="release the MPS allocator cache every N steps")
    ap.add_argument("--note", default="",
                    help="recorded in the summary; use it to mark a run whose "
                         "wall-clock is not comparable, e.g. 'contended'")
    ap.add_argument("--offset-prior", action="store_true",
                    help="predict mean conformer + residual (local arm only)")
    ap.add_argument("--no-prior-scale", action="store_true",
                    help="with --offset-prior, do NOT scale the residual")
    ap.add_argument("--prior-learnable", action="store_true",
                    help="with --offset-prior, let the mean table be tuned")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = args.device

    cfg = AEConfig(arm=args.arm, latent_dim=args.latent_dim, token_dim=args.token_dim,
                   pair_dim=args.pair_dim, enc_layers=args.enc_layers,
                   dec_layers=args.dec_layers, nheads=args.nheads,
                   normalize_latent=not args.no_normalize_latent,
                   offset_prior=args.offset_prior,
                   offset_prior_scale=not args.no_prior_scale,
                   offset_prior_learnable=args.prior_learnable)
    model = AE2(cfg).to(dev)
    if args.resume:
        blob = torch.load(args.resume, map_location=dev, weights_only=False)
        model.load_state_dict(blob["model"])
        print(f"[resume] weights from {args.resume} (its step {blob.get('step')})",
              flush=True)
    model.train()
    npar = n_params(model)

    train = Cache(args.cache, "train")
    val = Cache(args.cache, "val")
    stream = batches(train, args.batch, args.crop, seed=args.seed, device=dev)
    vrng = np.random.default_rng(12345)
    val_batches = [
        collate([val.crop(int(i), args.crop, vrng)
                 for i in vrng.choice(len(val), args.batch, replace=False)],
                device=dev, pad_to=args.crop)
        for _ in range(args.val_batches)
    ]

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.01)
    ema = EMA(model, args.ema) if args.ema > 0 else None
    if args.resume:
        blob = torch.load(args.resume, map_location=dev, weights_only=False)
        if blob.get("opt"):
            try:
                opt.load_state_dict(blob["opt"])
                print("[resume] optimizer moments restored", flush=True)
            except Exception as exc:        # shape or param-group mismatch
                print(f"[resume] optimizer state NOT restored ({exc}); Adam "
                      "moments rebuild over a few hundred steps", flush=True)
        else:
            print("[resume] checkpoint has no optimizer state; Adam moments "
                  "rebuild over a few hundred steps", flush=True)
        if blob.get("global_step"):
            print(f"[resume] its global step {blob['global_step']}; this run "
                  f"uses --start-step {args.start_step}", flush=True)

    if args.resume and ema:
        blob = torch.load(args.resume, map_location=dev, weights_only=False)
        if blob.get("ema"):
            ema.shadow = {k: v.to(dev) for k, v in blob["ema"].items()}
            print("[resume] EMA restored", flush=True)

    out_dir = Path("results/ae2"); out_dir.mkdir(parents=True, exist_ok=True)
    ck_dir = Path("checkpoints/ae2"); ck_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.tag}_{args.arm}"
    log_path = out_dir / f"{stem}.jsonl"
    log_path.write_text("")
    print(f"[{stem}] {npar/1e6:.2f}M params | {len(train)} train / {len(val)} val "
          f"proteins | device {dev}", flush=True)

    t0 = time.time()
    train_secs = 0.0
    best = math.inf
    run = []
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step + args.start_step, args.steps, args.lr,
                            args.warmup, args.const_lr)
        b = next(stream)
        ts = time.time()
        enc, dec = model(b, sample=True)
        total, metrics = model.loss(b, enc, dec, kl_weight=args.kl_weight)
        total.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step(); opt.zero_grad(set_to_none=True)
        if ema:
            ema.update(model, step)
        if dev == "mps":
            torch.mps.synchronize()
        train_secs += time.time() - ts
        # The MPS caching allocator does not give memory back on its own, and
        # on this machine three concurrent jobs wired ~15 GB, exhausted a
        # 16 GB swap and cut throughput 7x. Releasing the cache periodically
        # costs a little and keeps a long run from doing that to itself.
        if dev == "mps" and (step + 1) % args.empty_cache_every == 0:
            torch.mps.empty_cache()

        if (step + 1) % args.log_every == 0:
            try:
                mps_cur = torch.mps.current_allocated_memory() / 2**30
                mps_drv = torch.mps.driver_allocated_memory() / 2**30
            except Exception:
                mps_cur = mps_drv = float("nan")
            row = dict(step=step + 1, secs=round(train_secs, 1),
                       wall=round(time.time() - t0, 1),
                       mps_gb=round(mps_cur, 2), mps_drv_gb=round(mps_drv, 2),
                       lr=opt.param_groups[0]["lr"], gnorm=float(gnorm),
                       **{k: round(float(v), 5) for k, v in metrics.items()})
            run.append(row)
            with log_path.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"  step {step+1:6d} {row['wall']:7.0f}s wall  "
                  f"mps {row['mps_gb']:.2f}/{row['mps_drv_gb']:.2f}GB  "
                  f"loss {row['loss']:.4f} rmsd {row['rmsd_A']:.3f}A", flush=True)

        if (step + 1) % args.val_every == 0 or step + 1 == args.steps:
            vraw = evaluate(model, val_batches, args.kl_weight)
            if ema:
                ema.swap_in(model)
                vema = evaluate(model, val_batches, args.kl_weight)
                ema.swap_out(model)
            else:
                vema = vraw
            # Report whichever set of weights is actually better, and keep both,
            # so an EMA that has not caught up cannot masquerade as a worse model.
            use_ema = vema["loss"] <= vraw["loss"]
            vm = vema if use_ema else vraw
            row = dict(step=step + 1, secs=round(train_secs, 1), ema_better=use_ema,
                       val_rmsd_raw_A=round(float(vraw["rmsd_A"]), 5),
                       val_rmsd_ema_A=round(float(vema["rmsd_A"]), 5),
                       **{f"val_{k}": round(float(v), 5) for k, v in vm.items()},
                       **{f"raw_{k}": round(float(v), 5) for k, v in vraw.items()})
            run.append(row)
            with log_path.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"  VAL  {step+1:6d} {train_secs:7.0f}s  loss {vm['loss']:.4f} "
                  f"rmsd {vm['rmsd_A']:.3f}A  seq {vm['seq_acc']:.4f}"
                  f"  [{'ema' if use_ema else 'raw'}]", flush=True)
            if vm["loss"] < best:
                best = vm["loss"]
                sd = {k: v.cpu() for k, v in model.state_dict().items()}
                torch.save(dict(cfg=asdict(cfg), model=sd, use_ema=use_ema,
                                ema=({k: v.cpu() for k, v in ema.shadow.items()} if ema else None),
                                opt=opt.state_dict(),
                                global_step=step + 1 + args.start_step,
                                step=step + 1, args=vars(args) | {"cache": str(args.cache)}),
                           ck_dir / f"{stem}.pt")

    summary = dict(tag=args.tag, arm=args.arm, params=npar, note=args.note,
                   cfg=asdict(cfg), steps=args.steps, batch=args.batch,
                   crop=args.crop, lr=args.lr, seed=args.seed,
                   train_secs=round(train_secs, 1),
                   wall_secs=round(time.time() - t0, 1),
                   residues_seen=args.steps * args.batch * args.crop,
                   best_val_loss=best, final=run[-1])
    (out_dir / f"{stem}.json").write_text(json.dumps(summary, indent=2))
    print(f"[{stem}] done in {train_secs:.0f}s train / {time.time()-t0:.0f}s wall; "
          f"best val loss {best:.4f}")


if __name__ == "__main__":
    main()
