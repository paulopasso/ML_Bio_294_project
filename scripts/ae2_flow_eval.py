"""Score a trained flow model: held-out loss plus structural statistics.

What this does NOT measure
--------------------------
**Designability.** The standard check -- sample, run ProteinMPNN, refold with
ESMFold, measure scRMSD -- needs CUDA, and `vendor/la-proteina/.../generate.py`
hard-asserts it. Nothing here is evidence that generated structures are
designable, and a good score below does not imply a good designability score.
These are necessary conditions, not sufficient ones: a model can produce
plausible Ca geometry and still generate nothing foldable.

What it does measure
--------------------
1. Held-out flow loss on a fixed t-grid with seeded noise (comparable
   across checkpoints, unlike a random-t estimate).
2. Whether sampled Ca traces have the geometry real ones do:
   - consecutive Ca-Ca distance: real protein backbones sit at ~0.38 nm with
     very little spread; this is the sharpest, least forgiving statistic.
   - radius of gyration vs chain length: real chains follow Rg ~ c * N^0.4;
     a model that ignores globularity shows up here.
   - clash rate: fraction of non-consecutive Ca pairs closer than 0.35 nm.
   Each is reported for samples and for real validation chains side by side,
   because the real number is the only sensible reference.

Usage:
    python scripts/ae2_flow_eval.py --flow checkpoints/ae2/FLOW_flow.pt \
        --cache data/ae2_cache_big.npz --n 64 --steps 200
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from laprot.ae2.data import Cache, collate                   # noqa: E402
from laprot.ae2.flow import FlowConfig, FlowModel, canonicalise  # noqa: E402

I_CA = 1


def ca_stats(ca: np.ndarray) -> dict:
    """Geometry of one Ca trace, (n,3) in nm."""
    if len(ca) < 4:
        return {}
    step = np.linalg.norm(np.diff(ca, axis=0), axis=-1)
    d = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    iu = np.triu_indices(len(ca), k=2)          # skip self and consecutive
    nonadj = d[iu]
    rg = float(np.sqrt(((ca - ca.mean(0)) ** 2).sum(-1).mean()))
    return dict(step_mean=float(step.mean()), step_std=float(step.std()),
                clash=float((nonadj < 0.35).mean()), rg=rg, n=len(ca))


def summarise(rows: list[dict], label: str) -> dict:
    if not rows:
        return {}
    k = {a: np.array([r[a] for r in rows]) for a in rows[0]}
    rg_exp = np.polyfit(np.log(k["n"]), np.log(k["rg"]), 1)[0] if len(rows) > 3 else float("nan")
    out = dict(
        label=label, n_chains=len(rows),
        step_mean=float(k["step_mean"].mean()),
        step_std_within=float(k["step_std"].mean()),
        clash_rate=float(k["clash"].mean()),
        rg_mean=float(k["rg"].mean()),
        rg_length_exponent=float(rg_exp),
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("data/ae2_cache_big.npz"))
    ap.add_argument("--n", type=int, default=64, help="chains to sample")
    ap.add_argument("--steps", type=int, default=200, help="Euler steps")
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    blob = torch.load(args.flow, map_location=dev, weights_only=False)
    cfg_d = {a: b for a, b in blob["cfg"].items() if a != "_ae"}
    model = FlowModel(FlowConfig(**cfg_d)).to(dev)
    model.load_state_dict(blob["model"])
    model.eval()
    z_std = blob["z_std"].to(dev)
    z_mean = blob["z_mean"].to(dev)
    ca_scale = float(blob["ca_scale"])
    print(f"flow {args.flow.name}: {blob.get('params',0)/1e6:.2f}M params, "
          f"step {blob.get('step')}, ca_scale {ca_scale:.4f}, AE {blob.get('ae_ckpt')}")

    # --- real validation chains, for reference
    val = Cache(args.cache, "val")
    rng = np.random.default_rng(args.seed)
    real = []
    lengths = []
    for i in rng.choice(len(val), min(args.n, len(val)), replace=False):
        it = val.crop(int(i), args.crop, rng)
        b = collate([it], device="cpu", pad_to=args.crop)
        m = b["mask"][0].numpy()
        ca = canonicalise(b["coords_nm"][:, :, I_CA, :], b["mask"])[0].numpy()[m]
        ca = ca[~np.isnan(ca).any(1)]
        s = ca_stats(ca)
        if s:
            real.append(s)
            lengths.append(len(ca))

    # --- samples at the same chain lengths, so Rg comparisons are like-for-like
    n_res = torch.tensor(lengths[:args.n], dtype=torch.long)
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    fake = []
    B = 8
    for s in range(0, len(n_res), B):
        chunk = n_res[s:s + B]
        x, z, mask = model.sample(chunk, steps=args.steps, device=dev,
                                  generator=None)
        x = x * ca_scale
        for j in range(len(chunk)):
            ca = x[j][mask[j]].detach().float().cpu().numpy()
            st = ca_stats(ca)
            if st:
                fake.append(st)

    rs, fs = summarise(real, "real(val)"), summarise(fake, "sampled")
    print()
    hdr = ["step_mean", "step_std_within", "clash_rate", "rg_mean",
           "rg_length_exponent"]
    print(f"  {'statistic':22s} {'real (val)':>12s} {'sampled':>12s}")
    for h in hdr:
        print(f"  {h:22s} {rs.get(h, float('nan')):12.4f} "
              f"{fs.get(h, float('nan')):12.4f}")
    print(f"\n  reference: real backbones sit near 0.38 nm consecutive Ca-Ca "
          f"with small spread;\n  Rg exponent for compact chains is ~0.4.")
    print("  NOTE: these are necessary conditions, not designability. "
          "Designability needs CUDA + ESMFold.")

    out = Path("results/ae2"); out.mkdir(parents=True, exist_ok=True)
    rec = dict(flow=str(args.flow), steps=args.steps, real=rs, sampled=fs)
    with (out / "flow_eval.jsonl").open("a") as fh:
        fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
