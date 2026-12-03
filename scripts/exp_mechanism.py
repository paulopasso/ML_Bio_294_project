#!/usr/bin/env python
"""SECTION 4: which generative component causes rare-tail suppression?

Established already: LD1 drops the rare tail of the (residue type x burial)
joint distribution, graded by training frequency; it is an ASSIGNMENT effect
(~89%) not a backbone one (~7%); it is absent from the autoencoder; and it is
NOT latent-spread contraction (refuted, with a calibrated estimator).

What is left is WHICH part of generation does it. Three one-variable
interventions, each changing exactly one thing:

  A  INTEGRATION STEP COUNT, nsteps in {25, 50, 100, 200, 400}, seed fixed.
     Discretisation error is the cheapest explanation: a coarse Euler solver
     could systematically undershoot into the distribution's bulk. If the
     deficit is FLAT in nsteps, discretisation is refuted and the learned
     vector field owns it.

  B  SEED, 3 seeds at nsteps=400. Guards against the whole finding resting on
     one unlucky bank, and gives between-run uncertainty on the statistic.

  C  TRAJECTORY EMERGENCE, via the hook in laprot.flow.FlowSampler.sample.
     Snapshots (local_latents, bb_ca) along the integration and decodes each,
     so the statistic can be tracked in time. Early emergence implicates the
     learned field throughout; late emergence implicates the final contraction
     toward the data manifold.
     CAVEAT, stated because it limits the reading: a mid-trajectory state x_t
     is not a sample, and decoding it is off-distribution for AE1. The
     TREND over t is interpretable; the absolute value at small t is not.

PRIMARY METRIC, fixed in advance: surf_ratio = P(hydrophobic | RSA > 0.5)
divided by the arm's own overall hydrophobic fraction, i.e. the
composition-normalised surface-hydrophobic rate. Reference values already
measured: experimental 0.590, AFDB 0.649, existing generated bank 0.190.

VALIDITY GATES
  G1 the nsteps=400 arm must reproduce the EXISTING bank's surf_ratio within
     its bootstrap CI. If freshly generated samples disagree with the cached
     bank, the two are not comparable and nothing else here is readable.
  G2 every arm must produce enough exposed residues to estimate the ratio
     (>= 10 residues at RSA > 0.5 per protein, else the protein is dropped).
  G3 a known-sign control: the metric must separate experimental from the
     existing generated bank, which it does by construction (0.590 vs 0.190).

Samples are cached, so the script is restartable and reruns are free.

    .venv/bin/python scripts/exp_mechanism.py
"""
from __future__ import annotations

import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from diag_hydrophobic_patches import HYD, patches, rsa_of  # noqa: E402
from laprot.constants import AA3  # noqa: E402
from laprot.encoder import Autoencoder, _add_paths  # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc  # noqa: E402

RES = Path("results")
CACHE = RES / "mechanism_samples.npz"
LD = "checkpoints/LD1_ucond_notri_512.ckpt"
AE = "checkpoints/AE1_ucond_512.ckpt"
L_GEN, N_GEN = 128, 8
STEPS = [25, 50, 100, 200, 400]
SEEDS = [0, 1, 2]
rng = np.random.default_rng(0)


def measure(X, aa, want_patches=False) -> dict | None:
    """surf_ratio and friends for one decoded protein."""
    aa = np.clip(np.asarray(aa), 0, 20)
    am = rc.restype_atom37_mask[aa].astype(bool)
    names = np.array([AA3[int(a)] for a in aa], dtype=object)
    sasa, rsa = rsa_of(X, am, aa, names)
    if sasa is None:
        return None
    hyd = np.isin(names, list(HYD))
    expo = rsa > 0.5
    if expo.sum() < 10 or hyd.mean() == 0:          # gate G2
        return None
    out = dict(surf_hyd=float(hyd[expo].mean()),
               overall_hyd=float(hyd.mean()),
               surf_ratio=float(hyd[expo].mean() / hyd.mean()),
               mean_rsa=float(rsa.mean()))
    if want_patches:
        ps = patches(X, am, hyd & (rsa >= 0.25))
        out["largest_patch"] = ps[0] if ps else 0
        out["n_patches_ge3"] = int(sum(1 for v in ps if v >= 3))
    return out


def ci(v, n=4000):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return (np.nan, np.nan, np.nan)
    b = np.array([np.mean(rng.choice(v, len(v), replace=True))
                  for _ in range(n)])
    return v.mean(), *np.percentile(b, [2.5, 97.5])


def summarise(rows, key, label):
    df = pd.DataFrame(rows)
    print(f"\n--- {label} ---")
    print(f"{key:>10s} {'surf_ratio':>22s} {'P(hyd|surf)':>12s} "
          f"{'overall hyd':>12s} {'n':>4s}")
    for v, g in df.groupby(key):
        m, lo, hi = ci(g.surf_ratio)
        print(f"{str(v):>10s}   {m:.4f} [{lo:.4f}, {hi:.4f}] "
              f"{g.surf_hyd.mean():12.4f} {g.overall_hyd.mean():12.4f} "
              f"{len(g):4d}")
    return df


def main() -> None:
    from laprot import knob
    from laprot.flow import FlowSampler

    # ---- reference: the existing bank, for gate G1 -----------------------
    ref = [measure(s["X"], s["aa"]) for s in knob.load_bank(RES / "knob_samples.npz")]
    ref = [r for r in ref if r]
    m_ref, lo_ref, hi_ref = ci([r["surf_ratio"] for r in ref])
    print(f"EXISTING BANK (reference): surf_ratio = {m_ref:.4f} "
          f"[{lo_ref:.4f}, {hi_ref:.4f}]  n={len(ref)}")
    print("Reference points measured earlier: experimental 0.590, AFDB 0.649.")

    # ---- generate / load cache -------------------------------------------
    cache = dict(np.load(CACHE, allow_pickle=True)) if CACHE.exists() else {}
    jobs = [(f"steps{n}_seed0", n, 0) for n in STEPS]
    jobs += [(f"steps400_seed{s}", 400, s) for s in SEEDS if s != 0]
    todo = [j for j in jobs if f"{j[0]}_aa" not in cache]
    if todo:
        print(f"\ngenerating {len(todo)} arm(s); {len(jobs) - len(todo)} cached")
        for tag, nsteps, seed in todo:
            fs = FlowSampler(LD, AE, nsteps=nsteps)
            t0 = time.time()
            out = fs.sample(L_GEN, N_GEN, seed=seed)
            print(f"  {tag}: {time.time() - t0:.0f}s", flush=True)
            cache[f"{tag}_X"] = out["coords_ang"]
            cache[f"{tag}_aa"] = out["aatype"]
            np.savez_compressed(CACHE, **cache)
            del fs
    else:
        print(f"\nall arms cached in {CACHE}")

    # ---- A: step count ----------------------------------------------------
    rows = []
    for n in STEPS:
        tag = f"steps{n}_seed0"
        for i in range(len(cache[f"{tag}_aa"])):
            r = measure(cache[f"{tag}_X"][i], cache[f"{tag}_aa"][i], True)
            if r:
                rows.append(dict(nsteps=n, **r))
    dfA = summarise(rows, "nsteps", "A: INTEGRATION STEP COUNT (seed 0)")
    print("\n  patches of >= 3 exposed hydrophobics, by nsteps "
          "(experimental 2.06, AFDB 3.09):")
    for n, g in dfA.groupby("nsteps"):
        print(f"    {n:4d} steps: {g.n_patches_ge3.mean():.3f}")

    # ---- B: seeds ---------------------------------------------------------
    rows = []
    for s in SEEDS:
        tag = f"steps400_seed{s}"
        for i in range(len(cache[f"{tag}_aa"])):
            r = measure(cache[f"{tag}_X"][i], cache[f"{tag}_aa"][i])
            if r:
                rows.append(dict(seed=s, **r))
    dfB = summarise(rows, "seed", "B: SEED (nsteps = 400)")

    # gate G1
    m400, lo400, hi400 = ci(dfB.surf_ratio)
    ok = (lo400 <= hi_ref) and (hi400 >= lo_ref)
    print(f"\n  GATE G1: fresh 400-step surf_ratio {m400:.4f} "
          f"[{lo400:.4f}, {hi400:.4f}] vs cached bank {m_ref:.4f} "
          f"[{lo_ref:.4f}, {hi_ref:.4f}] -> "
          f"{'PASS, CIs overlap' if ok else 'FAIL, not comparable'}")

    # ---- C: trajectory ----------------------------------------------------
    print("\n--- C: TRAJECTORY EMERGENCE (nsteps = 400, seed 0) ---")
    traj_path = RES / "mechanism_trajectory.parquet"
    if traj_path.exists():
        dfC = pd.read_parquet(traj_path)
        print("  (reusing cached trajectory)")
    else:
        marks = sorted(set([0, 19, 39, 79, 119, 159, 199, 259, 319, 359, 379, 399]))
        snaps = {}

        def hook(i, x):
            if i in marks:
                snaps[i] = (x["local_latents"].detach().cpu().numpy().copy(),
                            x["bb_ca"].detach().cpu().numpy().copy())
            return None

        fs = FlowSampler(LD, AE, nsteps=400)
        t0 = time.time()
        fs.sample(L_GEN, N_GEN, seed=0, hook=hook)
        print(f"  traced run: {time.time() - t0:.0f}s, "
              f"{len(snaps)} snapshots", flush=True)
        del fs
        ae = Autoencoder(AE)
        rows = []
        for step in sorted(snaps):
            z, ca = snaps[step]
            for i in range(len(z)):
                d = ae.decode(z[i], ca[i])
                r = measure(d["coords_ang"], d["aatype"])
                if r:
                    rows.append(dict(step=step, frac_t=(step + 1) / 400, **r))
        dfC = pd.DataFrame(rows)
        dfC.to_parquet(traj_path, index=False)

    print(f"\n{'step':>6s} {'t':>6s} {'surf_ratio':>22s} {'P(hyd|surf)':>12s} "
          f"{'overall hyd':>12s} {'n':>4s}")
    for step, g in dfC.groupby("step"):
        m, lo, hi = ci(g.surf_ratio)
        print(f"{step:6d} {g.frac_t.iloc[0]:6.2f}   {m:.4f} "
              f"[{lo:.4f}, {hi:.4f}] {g.surf_hyd.mean():12.4f} "
              f"{g.overall_hyd.mean():12.4f} {len(g):4d}")
    print("\n  CAVEAT: a mid-trajectory x_t is not a sample and decoding it is")
    print("  off-distribution for AE1. Read the TREND, not small-t absolutes.")

    pd.concat([dfA.assign(arm="steps"), dfB.assign(arm="seeds")],
              ignore_index=True).to_parquet(
                  RES / "mechanism_interventions.parquet", index=False)
    print(f"\nwrote {RES / 'mechanism_interventions.parquet'} and {traj_path}")


if __name__ == "__main__":
    main()
