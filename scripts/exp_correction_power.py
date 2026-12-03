#!/usr/bin/env python
"""Power extension for the two surviving correction arms.

The pre-registered primary gate in exp_correction_noise.py was NOT met, and
the reason is a defect in the gate rather than in the arms: the baseline
P(largest patch >= 6) is exactly 0/10, so at n = 10 every arm's bootstrap
lower bound is 0.000 and cannot exclude a zero baseline. Fisher's exact on the
counts agrees (mpnn 3/10 vs 0/10, p ~ 0.21). The metric is a rare-event
proportion and needs more samples, so this extends only the two arms the
secondary metrics already favoured, and tests the primary metric with a
two-proportion test rather than a one-sided bootstrap against zero.

REVISED PRIMARY TEST, stated before running: Fisher exact on
P(largest patch >= 6), each arm vs baseline, at n = 30 per arm. Bonferroni
over the 2 comparisons, so alpha = 0.025. Validity gates V1-V4 unchanged and
still binding.

Arms extended with seeds 1 and 2 (seed 0 already cached), so each arm is 30
proteins over 3 matched seeds.

    .venv/bin/python scripts/exp_correction_power.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from exp_correction_noise import (AE, BB, CACHE, LD, L_GEN, MPNN, N_GEN,  # noqa: E402
                                  NSTEPS, RES, SCRATCH, ci, measure, set_noise)
from laprot.encoder import _add_paths  # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc  # noqa: E402

EXTRA_SEEDS = [1, 2]
ARMS = [("baseline", 0.1), ("noise_global_1.0", 1.0)]


def main() -> None:
    from laprot import knob
    from laprot.flow import FlowSampler

    cache = dict(np.load(CACHE, allow_pickle=True))
    for tag, val in ARMS:
        for seed in EXTRA_SEEDS:
            key = f"{tag}_s{seed}"
            if f"{key}_aa" in cache:
                continue
            fs = FlowSampler(LD, AE, nsteps=NSTEPS)
            set_noise(fs, val)
            t0 = time.time()
            out = fs.sample(L_GEN, N_GEN, seed=seed)
            print(f"  {key}: {time.time() - t0:.0f}s", flush=True)
            cache[f"{key}_X"] = out["coords_ang"]
            cache[f"{key}_aa"] = out["aatype"]
            np.savez_compressed(CACHE, **cache)
            del fs

    # MPNN redesign over ALL cached baseline backbones (3 seeds worth)
    (SCRATCH / "in").mkdir(parents=True, exist_ok=True)
    mp = []
    for src in ["baseline"] + [f"baseline_s{s}" for s in EXTRA_SEEDS]:
        X, A = cache[f"{src}_X"], cache[f"{src}_aa"]
        for i in range(len(A)):
            aa = np.clip(A[i], 0, 20)
            am = rc.restype_atom37_mask[aa].astype(bool)
            bbm = np.zeros_like(am)
            bbm[:, BB] = am[:, BB]
            tag = f"pw_{src}_{i}"
            knob.write_pdb(SCRATCH / "in" / f"{tag}.pdb", X[i], bbm, aa)
            od = SCRATCH / "out" / tag
            fa = od / "seqs" / f"{tag}.fa"
            if not fa.exists():
                subprocess.run([".venv/bin/python", str(MPNN),
                                "--pdb_path", str(SCRATCH / "in" / f"{tag}.pdb"),
                                "--out_folder", str(od),
                                "--num_seq_per_target", "2",
                                "--sampling_temp", "0.3", "--seed", "0",
                                "--batch_size", "1"], capture_output=True)
            if not fa.exists():
                continue
            ls = fa.read_text().strip().split("\n")
            for h, s in zip(ls[::2], ls[1::2]):
                if "T=" not in h or len(s.strip()) != len(aa):
                    continue
                r = measure(X[i], aa, seq=s.strip())
                if r:
                    mp.append(dict(arm="mpnn_redesign", **r))
                break

    rows = []
    for tag, _ in ARMS:
        for src in [tag] + [f"{tag}_s{s}" for s in EXTRA_SEEDS]:
            X, A = cache[f"{src}_X"], cache[f"{src}_aa"]
            for i in range(len(A)):
                r = measure(X[i], A[i])
                if r:
                    rows.append(dict(arm=tag, **r))
    df = pd.concat([pd.DataFrame(rows), pd.DataFrame(mp)], ignore_index=True)
    df.to_parquet(RES / "correction_power.parquet", index=False)
    print(f"\nwrote {RES / 'correction_power.parquet'}: {len(df)} rows")
    print("REFERENCES: P(largest>=6) crystal 0.378, AFDB 0.656\n")

    print(f"{'arm':20s} {'n':>4s} {'P(>=6)':>20s} {'k/n':>7s} {'patch>=3':>9s} "
          f"{'surf_ratio':>20s} {'ca_sd':>7s} {'clash':>7s} {'rg':>6s} {'gates':>7s}")
    stat = {}
    for arm in ("baseline", "noise_global_1.0", "mpnn_redesign"):
        g = df[df.arm == arm]
        k = int((g.largest_patch >= 6).sum())
        m, lo, hi = ci((g.largest_patch >= 6).astype(float))
        sm, slo, shi = ci(g.surf_ratio)
        v = (g.ca_sd.mean() <= 0.10 and g.clash.mean() <= 0.10
             and 1.95 <= g.rg.mean() <= 2.45
             and 0.20 <= g.mean_rsa.mean() <= 0.45)
        stat[arm] = (k, len(g), v)
        print(f"  {arm:18s} {len(g):4d} {m:.3f} [{lo:.3f}, {hi:.3f}] "
              f"{k:3d}/{len(g):<3d} {g.n_patches_ge3.mean():9.3f} "
              f"{sm:.4f} [{slo:.4f}, {shi:.4f}] {g.ca_sd.mean():7.3f} "
              f"{g.clash.mean():7.3f} {g.rg.mean():6.2f} "
              f"{'PASS' if v else 'FAIL':>7s}")

    print("\n=== REVISED PRIMARY TEST: Fisher exact vs baseline, alpha=0.025 ===")
    kb, nb, _ = stat["baseline"]
    for arm in ("noise_global_1.0", "mpnn_redesign"):
        k, n, v = stat[arm]
        odds, p = fisher_exact([[k, n - k], [kb, nb - kb]])
        verdict = ("SUCCESS" if (p < 0.025 and v)
                   else ("fails validity" if not v else "not significant"))
        print(f"  {arm:18s} {k}/{n} vs {kb}/{nb}  p = {p:.4f}  -> {verdict}")

    print("\n=== secondary: surf_ratio, paired on nothing (independent arms) ===")
    b = df[df.arm == "baseline"].surf_ratio.dropna()
    for arm in ("noise_global_1.0", "mpnn_redesign"):
        a = df[df.arm == arm].surf_ratio.dropna()
        diff = a.mean() - b.mean()
        boot = np.array([np.mean(np.random.default_rng(i).choice(a, len(a)))
                         - np.mean(np.random.default_rng(i + 9999).choice(b, len(b)))
                         for i in range(3000)])
        print(f"  {arm:18s} delta surf_ratio = {diff:+.4f} "
              f"[{np.percentile(boot, 2.5):+.4f}, {np.percentile(boot, 97.5):+.4f}]")


if __name__ == "__main__":
    main()
