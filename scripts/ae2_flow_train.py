"""Train the flow matching model over (Ca trace, latent) against a frozen AE.

The autoencoder is frozen and used only as an encoder: for each batch the
deterministic latent `z = ln_z(mean)` is taken, which is exactly the tensor
the decoder consumes, so the flow model learns the distribution the decoder
can actually read back.

Standardisation matters here and is easy to get wrong. Flow matching couples
the data to an isotropic N(0, I) prior, so if `z` or the Ca coordinates have
a scale far from 1 the straight-line paths are ill-conditioned and the
velocity targets are dominated by whichever block is larger. A first pass
therefore measures per-dimension statistics for `z` and a single global scale
for Ca (a per-axis scale would fight the canonical frame, which has
deliberately unequal axes), and both are stored in the checkpoint so sampling
can invert them.

Usage:
    python scripts/ae2_flow_train.py --ae checkpoints/ae2/FRESH_local.pt \
        --cache data/ae2_cache_big.npz --steps 200000 --batch 3 --crop 128
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from laprot.ae2.data import Cache, batches, collate          # noqa: E402
from laprot.ae2.flow import FlowConfig, FlowModel, canonicalise, n_params  # noqa: E402
from laprot.ae2.model import AE2, AEConfig                   # noqa: E402

I_CA = 1


def load_ae(ckpt: Path, device: str) -> AE2:
    blob = torch.load(ckpt, map_location=device, weights_only=False)
    ae = AE2(AEConfig(**blob["cfg"])).to(device)
    ae.load_state_dict(blob["model"])
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)
    return ae


@torch.no_grad()
def latents(ae: AE2, batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Frozen-AE latent and canonicalised Ca for one batch."""
    enc = ae.encode(batch, sample=False)
    z = enc["z"]
    ca = canonicalise(batch["coords_nm"][:, :, I_CA, :], batch["mask"])
    return ca, z


@torch.no_grad()
def measure_scales(ae, stream, n_batches: int, device: str):
    """Per-dimension z statistics and one global Ca scale."""
    zs, cs, cnt = [], 0.0, 0
    for _ in range(n_batches):
        b = next(stream)
        ca, z = latents(ae, b)
        m = b["mask"]
        zs.append(z[m].float().cpu())
        cs += float((ca[m].float() ** 2).sum())
        cnt += int(m.sum()) * 3
    Z = torch.cat(zs)
    z_mean, z_std = Z.mean(0), Z.std(0).clamp(min=1e-6)
    ca_scale = (cs / max(cnt, 1)) ** 0.5
    return z_mean.to(device), z_std.to(device), float(max(ca_scale, 1e-6))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ae", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("data/ae2_cache_big.npz"))
    ap.add_argument("--tag", default="FLOW")
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--batch", type=int, default=3)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--nlayers", type=int, default=12)
    ap.add_argument("--token-dim", type=int, default=384)
    ap.add_argument("--pair-dim", type=int, default=96)
    ap.add_argument("--log-every", type=int, default=5000)
    ap.add_argument("--val-every", type=int, default=10000)
    ap.add_argument("--val-batches", type=int, default=12)
    ap.add_argument("--scale-batches", type=int, default=60)
    ap.add_argument("--empty-cache-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--note", default="")
    ap.add_argument("--resume", type=Path, default=None,
                    help="a _last.pt written by this script; continues "
                         "step, optimiser and scheduler state")
    ap.add_argument("--save-every", type=int, default=2000,
                    help="steps between crash-recovery checkpoints")
    args = ap.parse_args()

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(args.seed)
    ae = load_ae(args.ae, dev)
    k = ae.cfg.latent_dim

    train = Cache(args.cache, split="train")
    val = Cache(args.cache, split="val")
    stream = batches(train, args.batch, args.crop, seed=args.seed, device=dev)
    cfg = FlowConfig(latent_dim=k, token_dim=args.token_dim,
                     pair_dim=args.pair_dim, nlayers=args.nlayers)
    model = FlowModel(cfg).to(dev)
    npar = n_params(model)
    print(f"[{args.tag}] flow {npar/1e6:.2f}M params | AE {args.ae.name} frozen "
          f"| latent {k} | {len(train)} train / {len(val)} val | {dev}", flush=True)

    # Standardisation MUST come from the resumed checkpoint, never be
    # remeasured: a second measurement pass draws different batches and lands
    # on slightly different constants, which silently redefines the target the
    # half-trained model was fitting.
    blob_r = None
    if args.resume is not None:
        blob_r = torch.load(args.resume, map_location="cpu", weights_only=False)
        z_mean = blob_r["z_mean"].to(dev)
        z_std = blob_r["z_std"].to(dev)
        ca_scale = float(blob_r["ca_scale"])
        print(f"  resuming {args.resume.name} at step {blob_r['step']} "
              f"(scales reused, not remeasured)", flush=True)
    else:
        z_mean, z_std, ca_scale = measure_scales(ae, stream, args.scale_batches, dev)
    print(f"  standardisation: ca_scale {ca_scale:.4f} nm | "
          f"z_std range [{float(z_std.min()):.3f}, {float(z_std.max()):.3f}]",
          flush=True)

    vrng = __import__("numpy").random.default_rng(1234)
    val_batches = [
        collate([val.crop(int(i), args.crop, vrng)
                 for i in vrng.choice(len(val), args.batch, replace=False)],
                device=dev, pad_to=args.crop)
        for _ in range(args.val_batches)]

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(args.warmup, 1))
        * (0.5 * (1 + __import__("math").cos(__import__("math").pi
           * min(1.0, s / max(args.steps, 1)))) * 0.95 + 0.05))

    def prep(b):
        ca, z = latents(ae, b)
        return ca / ca_scale, (z - z_mean) / z_std

    out = Path("results/ae2"); out.mkdir(parents=True, exist_ok=True)
    ck = Path("checkpoints/ae2"); ck.mkdir(parents=True, exist_ok=True)
    log = out / f"{args.tag}_flow.jsonl"
    best = float("inf")
    start = 0
    if blob_r is not None:
        model.load_state_dict(blob_r["model"])
        opt.load_state_dict(blob_r["opt"])
        sched.load_state_dict(blob_r["sched"])
        start = int(blob_r["step"])
        best = float(blob_r.get("best", float("inf")))
        # The data stream is reseeded from the resume point so the continuation
        # does not replay the same crops it has already seen.
        stream = batches(train, args.batch, args.crop,
                         seed=args.seed + start, device=dev)
        print(f"  restored optimiser+scheduler; continuing {start} -> "
              f"{args.steps} with best val {best:.4f}", flush=True)
    t0 = time.time()

    def save_last(step_done, best_val):
        """Crash recovery. Written to a temp name and renamed, so a crash
        during the write cannot leave a truncated checkpoint behind."""
        tmp = ck / f"{args.tag}_last.tmp"
        torch.save(dict(cfg=asdict(cfg) | {"_ae": None},
                        model={a: b.cpu() for a, b in model.state_dict().items()},
                        opt=opt.state_dict(), sched=sched.state_dict(),
                        z_mean=z_mean.cpu(), z_std=z_std.cpu(),
                        ca_scale=ca_scale, ae_ckpt=str(args.ae),
                        step=step_done, best=best_val, params=npar,
                        args=vars(args) | {"cache": str(args.cache),
                                           "ae": str(args.ae),
                                           "resume": str(args.resume)}), tmp)
        tmp.replace(ck / f"{args.tag}_last.pt")

    for step in range(start, args.steps):
        b = next(stream)
        x1, z1 = prep(b)
        loss, parts = model.loss(x1, z1, b["resseq"], b["mask"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if dev == "mps" and (step + 1) % args.empty_cache_every == 0:
            torch.mps.empty_cache()

        if (step + 1) % args.save_every == 0:
            save_last(step + 1, best)

        if (step + 1) % args.log_every == 0:
            row = dict(step=step + 1, wall=round(time.time() - t0, 1),
                       loss=float(loss), loss_x=float(parts["loss_x"]),
                       loss_z=float(parts["loss_z"]),
                       lr=opt.param_groups[0]["lr"], gnorm=float(gnorm))
            with log.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"  step {step+1:7d} {row['wall']:7.0f}s  loss {row['loss']:.4f} "
                  f"(x {row['loss_x']:.4f} z {row['loss_z']:.4f})", flush=True)

        if (step + 1) % args.val_every == 0 or step + 1 == args.steps:
            model.eval()
            tot = {"loss": 0.0, "loss_x": 0.0, "loss_z": 0.0}
            t_grid = [0.125, 0.375, 0.625, 0.875]
            with torch.no_grad():
                # A FIXED t-grid and FIXED noise. With random t and random
                # noise, two successive validations differ by which path was
                # drawn as much as by the model, and the curve cannot be read.
                for vi, vb in enumerate(val_batches):
                    x1, z1 = prep(vb)
                    for ti, tv in enumerate(t_grid):
                        gen = torch.Generator(device="cpu").manual_seed(
                            1000 * vi + ti)
                        x0 = torch.randn(x1.shape, generator=gen).to(x1.device)
                        z0 = torch.randn(z1.shape, generator=gen).to(z1.device)
                        tt = torch.full((x1.shape[0],), tv, device=x1.device)
                        l, p = model.loss(x1, z1, vb["resseq"], vb["mask"],
                                          t=tt, x0=x0, z0=z0)
                        tot["loss"] += float(l)
                        tot["loss_x"] += float(p["loss_x"])
                        tot["loss_z"] += float(p["loss_z"])
            d = len(val_batches) * len(t_grid)
            vm = {f"val_{a}": b / d for a, b in tot.items()}
            row = dict(step=step + 1, wall=round(time.time() - t0, 1), **vm)
            with log.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"  VAL {step+1:7d}  loss {vm['val_loss']:.4f} "
                  f"(x {vm['val_loss_x']:.4f} z {vm['val_loss_z']:.4f})", flush=True)
            if vm["val_loss"] < best:
                best = vm["val_loss"]
                torch.save(dict(cfg=asdict(cfg) | {"_ae": None},
                                model={a: b.cpu() for a, b in model.state_dict().items()},
                                z_mean=z_mean.cpu(), z_std=z_std.cpu(),
                                ca_scale=ca_scale, ae_ckpt=str(args.ae),
                                step=step + 1, params=npar,
                                args=vars(args) | {"cache": str(args.cache),
                                                   "ae": str(args.ae)}),
                           ck / f"{args.tag}_flow.pt")
            model.train()
            save_last(step + 1, best)

    save_last(args.steps, best)
    print(f"[{args.tag}] done in {time.time()-t0:.0f}s, best val {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
