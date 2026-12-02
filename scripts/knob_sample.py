#!/usr/bin/env python
"""Build a larger bank of LD1 samples, for the steering ("knob") experiments.

`results/flow_samples.npz` holds 16 samples at two lengths (8 x L=100,
8 x L=200), which was enough to measure the latent's *distribution* but is a
hard ceiling on the steering work: it caps chi1 at ~161 editable
residue-transitions and the composition experiment at n=16 proteins. It also
leaves length-dependence untested, which matters here because La-Proteina's
headline claim is generation up to 800 residues, and nothing says a direction
fitted on short proteins still points the right way in a long one.

So this samples a wider bank across five lengths and caches it. Sampling is
seeded and reproducible, but 400 CPU integration steps per batch is the whole
cost of the pipeline, so:

  * every batch is written to disk as soon as it finishes, and
  * `--reuse` keeps whatever is already in the output file and only generates
    the (length, batch) cells that are missing.

That makes the script restartable, which matters on a laptop.

UNITS. `ca_nm` is nanometres and `coords_ang` is Angstroms -- exactly
10 * ca_nm == coords_ang[:, CA, :]. This has bitten this project once already,
so the relation is asserted on every batch rather than documented and trusted.

    python scripts/knob_sample.py --lengths 64 100 150 200 300 --per-length 16
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

CA = 1  # atom37 index of the alpha carbon


def check_units(z, ca_nm, coords_ang, mask) -> None:
    """Assert the nm/Angstrom relation and basic shape agreement.

    A silent factor of 10 between the Ca trace and the all-atom coordinates
    would not crash anything downstream -- it would just make every distance,
    clash and bond length wrong by an order of magnitude, while still looking
    like a plausible number. So it is checked, not assumed.
    """
    L = z.shape[0]
    assert ca_nm.shape == (L, 3), f"ca shape {ca_nm.shape} != ({L}, 3)"
    assert coords_ang.shape == (L, 37, 3), f"coords shape {coords_ang.shape}"
    assert mask.shape[0] == L, f"mask length {mask.shape[0]} != {L}"
    err = np.abs(10.0 * ca_nm - coords_ang[:, CA, :]).max()
    assert err < 1e-3, f"ca_nm is not coords_ang/10: max error {err:.3g} A"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ld", type=Path,
                    default=Path("checkpoints/LD1_ucond_notri_512.ckpt"))
    ap.add_argument("--ae", type=Path,
                    default=Path("checkpoints/AE1_ucond_512.ckpt"))
    ap.add_argument("--lengths", type=int, nargs="+",
                    default=[64, 100, 150, 200, 300])
    ap.add_argument("--per-length", type=int, default=16,
                    help="samples per length, generated in batches")
    ap.add_argument("--batch", type=int, default=8,
                    help="samples per forward pass; batching amortises the "
                         "400 integration steps, so bigger is cheaper per "
                         "sample but costs more peak memory")
    ap.add_argument("--nsteps", type=int, default=400)
    ap.add_argument("--out", type=Path, default=Path("results/knob_samples.npz"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reuse", action="store_true",
                    help="keep samples already in --out and only fill the gaps")
    args = ap.parse_args()

    store: dict[str, np.ndarray] = {}
    if args.reuse and args.out.exists():
        with np.load(args.out) as d:
            store = {k: d[k] for k in d.files}
        have = sorted({k.rsplit("_", 1)[-1] for k in store if k.startswith("z_")})
        print(f"reusing {len(have)} samples already in {args.out}")

    def done(L: int) -> int:
        return sum(1 for k in store if k.startswith(f"z_L{L}_"))

    todo = [(L, args.per_length - done(L)) for L in args.lengths]
    todo = [(L, n) for L, n in todo if n > 0]
    if not todo:
        print("nothing to do -- every length already has "
              f"{args.per_length} samples")
        return
    print("to generate: " + ", ".join(f"L={L} x{n}" for L, n in todo), flush=True)

    from laprot.flow import FlowSampler

    t0 = time.time()
    fs = FlowSampler(str(args.ld), str(args.ae), nsteps=args.nsteps)
    print(f"LD1 loaded in {time.time() - t0:.0f}s", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for L, need in todo:
        start = done(L)
        while need > 0:
            nb = min(args.batch, need)
            # Seed from (length, index) so a given sample is reproducible
            # regardless of what order the batches were run in -- otherwise
            # --reuse would silently change which samples exist.
            seed = args.seed + 1000 * L + start
            t0 = time.time()
            out = fs.sample(L, nb, seed=seed)
            dt = time.time() - t0
            for b in range(nb):
                z = out["z"][b].astype(np.float32)
                ca = out["ca_nm"][b].astype(np.float32)
                X = out["coords_ang"][b].astype(np.float32)
                aat = out["aatype"][b].astype(np.int16)
                m = out["mask"][b]
                check_units(z, ca, X, m)
                tag = f"L{L}_{start + b}"
                store[f"z_{tag}"] = z
                store[f"ca_{tag}"] = ca
                store[f"coords_{tag}"] = X
                store[f"aatype_{tag}"] = aat
                store[f"mask_{tag}"] = m
            # write after every batch: 400 integration steps is too expensive
            # to lose to a crash or an OOM kill late in the run
            np.savez_compressed(args.out, **store)
            n_tot = sum(1 for k in store if k.startswith("z_"))
            print(f"  L={L} +{nb} in {dt:.0f}s ({dt / nb:.1f}s/sample) "
                  f"-> {n_tot} samples in bank", flush=True)
            start += nb
            need -= nb

    res = sum(int(store[k].shape[0]) for k in store if k.startswith("z_"))
    n_tot = sum(1 for k in store if k.startswith("z_"))
    print(f"\nwrote {args.out}: {n_tot} samples, {res:,} residues")
    for L in args.lengths:
        print(f"  L={L:4d}: {done(L)} samples")


if __name__ == "__main__":
    main()
