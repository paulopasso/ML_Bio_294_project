"""Sample the AE2 flow model and write an npz the designability scorer reads.

Produces `{key}_X` (atom37 coordinates, ANGSTROM, float32) and `{key}_aa`
(aatype 0..19), which is exactly the contract `scripts/a2_designability.py`
expects -- so co-designability for this pipeline needs no new ESMFold code.

Two traps this script exists to avoid:

* **Units.** The AE decoder returns nanometres; the scorer documents that
  reading a nanometre field as Angstrom silently scales every structure by 10x
  and destroys every scTM. The conversion happens here, once, and
  `--self-test` asserts the Ca-Ca spacing of what we write is ~3.8 A.
* **The unknown-residue slot.** The decoder's sequence head has N_AA + 1
  classes; class 20 means "unknown". `a2_designability.decode_seq` raises on
  any aatype outside 0..19, so the argmax is taken over the 20 real classes
  only. Logging how often class 20 would have won, since a high rate would
  mean the sequence head is unreliable rather than that the mapping is wrong.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from laprot.ae2.data import Cache, collate           # noqa: E402
from laprot.ae2.flow import FlowConfig, FlowModel    # noqa: E402
from laprot.ae2.model import AE2, AEConfig           # noqa: E402

N_AA = 20


def load_flow(ckpt: Path, device: str):
    blob = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = FlowConfig(**{k: v for k, v in blob["cfg"].items()
                        if not k.startswith("_")})
    model = FlowModel(cfg).to(device)
    model.load_state_dict(blob.get("ema") or blob["model"])
    model.eval()
    return model, blob


def load_ae(ckpt: Path, device: str, weights: str = "ema"):
    blob = torch.load(ckpt, map_location=device, weights_only=False)
    ae = AE2(AEConfig(**blob["cfg"])).to(device)
    ae.load_state_dict(blob["model"])
    if weights == "ema" and blob.get("ema"):
        ae.load_state_dict({k: v.to(device) for k, v in blob["ema"].items()},
                           strict=False)
    ae.eval()
    return ae


@torch.no_grad()
def decode_to_atom37(ae, z, ca_nm, mask, resseq):
    """-> (atom37 in ANGSTROM, aatype 0..19, how often class 20 won)."""
    out = ae.decode(z, ca_nm, mask, resseq)
    coords_ang = out["coords_nm"] * 10.0            # nm -> Angstrom
    logits = out["seq_logits"]
    unknown = int((logits.argmax(-1) == N_AA)[mask].sum()) if logits.shape[-1] > N_AA else 0
    aatype = logits[..., :N_AA].argmax(-1)          # never the unknown slot
    return coords_ang, aatype, unknown


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow", type=Path, required=True)
    ap.add_argument("--ae", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/ae2_samples.npz"))
    ap.add_argument("--key", default="ae2_flow")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--length", type=int, default=128)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--z-temp", type=float, default=1.0,
                    help="latent temperature: scales z's deviation from the "
                         "measured mean after un-standardisation. 1.0 is the "
                         "flow's own output; below 1.0 pulls samples toward "
                         "the mean latent, which trades diversity for "
                         "foldability. This project's protocol holds that a "
                         "novelty claim must beat a TUNED noise baseline, not "
                         "the default, so this is the first knob to sweep.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ae-weights", choices=("ema", "raw"), default="ema")
    ap.add_argument("--self-test", action="store_true",
                    help="reconstruct real proteins instead of sampling, to "
                         "check the decode/units/npz path without the flow")
    ap.add_argument("--cache", type=Path, default=Path("data/ae2_cache_big.npz"))
    args = ap.parse_args()

    dev = args.device
    ae = load_ae(args.ae, dev, args.ae_weights)
    store: dict[str, np.ndarray] = {}

    if args.self_test:
        val = Cache(args.cache, "val")
        rng = np.random.default_rng(12345)
        b = collate([val.crop(int(i), args.length, rng)
                     for i in rng.choice(len(val), 3, replace=False)],
                    device=dev, pad_to=args.length)
        enc, _ = ae(b, sample=False)
        z = ae.ln_z(enc["mean"]) if hasattr(ae, "ln_z") else enc["mean"]
        ca_nm = b["coords_nm"][:, :, 1]        # atom37 index 1 is CA
        X, aa, unk = decode_to_atom37(ae, z, ca_nm, b["mask"], b["resseq"])
        d = (X[0, :, 1][1:] - X[0, :, 1][:-1]).norm(dim=-1)
        print(f"[self-test] Ca-Ca spacing of what we write: {d.mean():.4f} A "
              f"(must be ~3.8; nm would read ~0.38)")
        assert 3.0 < float(d.mean()) < 4.5, "unit conversion is wrong"
        assert int(aa.min()) >= 0 and int(aa.max()) <= 19, "aatype out of range"
        print(f"[self-test] aatype range {int(aa.min())}..{int(aa.max())}, "
              f"unknown-slot wins {unk}")
        print("[self-test] PASS")
        return

    flow, blob = load_flow(args.flow, dev)
    z_mean = blob["z_mean"].to(dev)
    z_std = blob["z_std"].to(dev)
    ca_scale = float(blob["ca_scale"])
    print(f"[sample] ca_scale {ca_scale:.4f} nm, latent dim {len(z_mean)}")

    for seed in args.seeds:
        g = torch.Generator(device=dev).manual_seed(seed)
        n_res = torch.full((args.n,), args.length, dtype=torch.long)
        x, zs, mask = flow.sample(n_res, steps=args.steps, device=dev,
                                  generator=g)
        ca_nm = x * ca_scale                       # undo standardisation
        z = zs * z_std + z_mean
        if args.z_temp != 1.0:                   # latent temperature
            z = z_mean + args.z_temp * (z - z_mean)
        resseq = torch.arange(args.length, device=dev)[None, :].expand(
            args.n, args.length).contiguous()
        X, aa, unk = decode_to_atom37(ae, z, ca_nm, mask, resseq)
        tag = f"{args.key}_s{seed}" if seed else args.key
        store[f"{tag}_X"] = X.cpu().numpy().astype(np.float32)
        store[f"{tag}_aa"] = aa.cpu().numpy().astype(np.int64)
        d = (X[:, :, 1][:, 1:] - X[:, :, 1][:, :-1]).norm(dim=-1).mean()
        print(f"[sample] seed {seed}: {args.n} chains of {args.length}, "
              f"steps {args.steps}, z_temp {args.z_temp}, "
              f"Ca-Ca {float(d):.4f} A, unknown-slot wins {unk}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **store)
    print(f"[sample] wrote {len(store)//2} seed groups -> {args.out}")


if __name__ == "__main__":
    main()
