#!/usr/bin/env python
"""SECTION 5: a training-free correction, and whether it is worth anything.

Justified only because the problem survived section 1-4: the surface deficit
is real under every metric definition, independently reproduced, not
compactness, not generic to sequence design, and it lands on the patch size
class where function is annotated (2.5% of LD1 proteins reach >= 6 vs 37.8%
crystal / 65.6% AFDB).

HARD CONSTRAINT from section 2, which bounds every arm here: ~57% of the gap
survives a field-standard designer on LD1's OWN backbone. No sequence-level
intervention can reach that part. The ceiling for anything acting on identity
alone is ~43% of the gap.

ARMS, one variable at a time, MATCHED SEEDS throughout:
  baseline          sc_scale_noise = 0.1 (the shipped default)
  noise_global      sc_scale_noise in {0.3, 0.6, 1.0} on local_latents only.
                    This is the model's OWN supported noise knob, not a hack.
  noise_window      the targeted version: extra latent noise injected ONLY in
                    t in [0.65, 0.80], the phase section 4 dated, via the
                    integration hook. Heuristic, and labelled as such.
  mpnn_redesign     an EXISTING method for comparison, as the brief requires:
                    keep LD1's backbone, replace the sequence with ProteinMPNN.

PRIMARY METRIC: fraction of proteins whose largest exposed hydrophobic patch
reaches >= 6 residues (the annotated functional size). Secondary: surf_ratio
and patches >= 3.

VALIDITY GATES -- an arm that fails ANY of these is reported as failed and its
primary metric is NOT counted as a success, however good it looks:
  V1 CA-CA consecutive distance sd <= 0.10 A      (baseline ~0.042)
  V2 non-bonded clashes per residue <= 0.10       (baseline ~0.027)
  V3 Rg/L^0.38 within [1.95, 2.45]                (baseline ~2.13)
  V4 mean RSA must not collapse or explode: [0.20, 0.45]
STOPPING CRITERION fixed in advance: if no arm both passes V1-V4 and raises
P(largest >= 6) with a CI excluding the baseline, the correction attempt is
reported as a FAILURE and no further compute is spent on it.

    .venv/bin/python scripts/exp_correction_noise.py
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
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from diag_hydrophobic_patches import HYD, patches, rsa_of  # noqa: E402
from laprot.constants import AA3, ATOM37_INDEX, THREE_TO_ONE  # noqa: E402
from laprot.encoder import _add_paths  # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc  # noqa: E402

RES = Path("results")
CACHE = RES / "correction_samples.npz"
SCRATCH = Path(os.environ.get("SCRATCH", "/tmp")) / "corr"
MPNN = Path("vendor/proteinmpnn/repo/protein_mpnn_run.py")
LD = "checkpoints/LD1_ucond_notri_512.ckpt"
AE = "checkpoints/AE1_ucond_512.ckpt"
L_GEN, N_GEN, NSTEPS, SEED = 128, 10, 400, 0
WIN = (0.65, 0.80)
BB = [ATOM37_INDEX[a] for a in ("N", "CA", "C", "O")]
iCA, iCB = ATOM37_INDEX["CA"], ATOM37_INDEX["CB"]
rng = np.random.default_rng(0)


def set_noise(fs, val):
    p = fs.model.inf_cfg.model.local_latents.simulation_step_params
    p.sc_scale_noise = val
    assert float(p.sc_scale_noise) == val, "override did not take effect"


def validity(X, aa):
    aa = np.clip(np.asarray(aa), 0, 20)
    am = rc.restype_atom37_mask[aa].astype(bool)
    ca = X[:, iCA]
    d = np.linalg.norm(np.diff(ca, axis=0), axis=-1)
    P = X[am]
    ri = np.repeat(np.arange(len(aa)), am.sum(1))
    D = np.linalg.norm(P[:, None] - P[None], axis=-1)
    np.fill_diagonal(D, 9e9)
    adj = np.abs(ri[:, None] - ri[None]) <= 1
    return dict(ca_sd=float(d.std()), ca_mean=float(d.mean()),
                clash=float(((D < 2.2) & ~adj).sum() / 2 / len(aa)),
                rg=float(np.sqrt(((ca - ca.mean(0)) ** 2).sum(1).mean())
                         / len(aa) ** 0.38))


def measure(X, aa, seq=None):
    aa = np.clip(np.asarray(aa), 0, 20)
    am = rc.restype_atom37_mask[aa].astype(bool)
    names = (np.array([AA3[int(a)] for a in aa], dtype=object) if seq is None
             else np.array([{v: k for k, v in THREE_TO_ONE.items()}[c]
                            for c in seq], dtype=object))
    sasa, rsa = rsa_of(X, am, aa, names)
    if sasa is None:
        return None
    hyd = np.isin(names, list(HYD))
    expo = rsa > 0.5
    ps = patches(X, am, hyd & (rsa >= 0.25))
    out = dict(largest_patch=ps[0] if ps else 0,
               n_patches_ge3=int(sum(1 for v in ps if v >= 3)),
               mean_rsa=float(rsa.mean()))
    out["surf_ratio"] = (float(hyd[expo].mean() / hyd.mean())
                         if expo.sum() >= 10 and hyd.mean() > 0 else np.nan)
    out.update(validity(X, aa))
    return out


def ci(v, n=4000):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return (np.nan, np.nan, np.nan)
    b = np.array([np.mean(rng.choice(v, len(v), replace=True))
                  for _ in range(n)])
    return v.mean(), *np.percentile(b, [2.5, 97.5])


def main() -> None:
    from laprot.flow import FlowSampler

    cache = dict(np.load(CACHE, allow_pickle=True)) if CACHE.exists() else {}
    arms = ([("baseline", 0.1, False)]
            + [(f"noise_global_{v}", v, False) for v in (0.3, 0.6, 1.0)]
            + [(f"noise_window_{v}", v, True) for v in (0.6, 1.5)])
    for tag, val, windowed in arms:
        if f"{tag}_aa" in cache:
            continue
        fs = FlowSampler(LD, AE, nsteps=NSTEPS)
        hook = None
        if windowed:
            lo, hi = int(WIN[0] * NSTEPS), int(WIN[1] * NSTEPS)
            g = torch.Generator().manual_seed(SEED)

            def hook(i, x, lo=lo, hi=hi, val=val, g=g):
                if lo <= i < hi:
                    z = x["local_latents"]
                    z.add_(torch.randn(z.shape, generator=g,
                                       dtype=z.dtype) * val / NSTEPS ** 0.5)
                return None
        else:
            set_noise(fs, val)
        t0 = time.time()
        out = fs.sample(L_GEN, N_GEN, seed=SEED, hook=hook)
        print(f"  {tag}: {time.time() - t0:.0f}s", flush=True)
        cache[f"{tag}_X"] = out["coords_ang"]
        cache[f"{tag}_aa"] = out["aatype"]
        np.savez_compressed(CACHE, **cache)
        del fs

    # --- MPNN redesign of the BASELINE backbones (existing-method arm) ----
    from laprot import knob
    (SCRATCH / "in").mkdir(parents=True, exist_ok=True)
    mpnn_rows = []
    Xb, ab = cache["baseline_X"], cache["baseline_aa"]
    for i in range(len(ab)):
        aa = np.clip(ab[i], 0, 20)
        am = rc.restype_atom37_mask[aa].astype(bool)
        bbm = np.zeros_like(am)
        bbm[:, BB] = am[:, BB]
        tag = f"corr{i}"
        knob.write_pdb(SCRATCH / "in" / f"{tag}.pdb", Xb[i], bbm, aa)
        od = SCRATCH / "out" / tag
        if not (od / "seqs" / f"{tag}.fa").exists():
            subprocess.run([".venv/bin/python", str(MPNN),
                            "--pdb_path", str(SCRATCH / "in" / f"{tag}.pdb"),
                            "--out_folder", str(od),
                            "--num_seq_per_target", "2",
                            "--sampling_temp", "0.3", "--seed", "0",
                            "--batch_size", "1"], capture_output=True)
        fa = od / "seqs" / f"{tag}.fa"
        if not fa.exists():
            continue
        ls = fa.read_text().strip().split("\n")
        for h, s in zip(ls[::2], ls[1::2]):
            if "T=" not in h or len(s.strip()) != len(aa):
                continue
            r = measure(Xb[i], aa, seq=s.strip())
            if r:
                mpnn_rows.append(dict(arm="mpnn_redesign", **r))
            break

    rows = []
    for tag, *_ in arms:
        X, A = cache[f"{tag}_X"], cache[f"{tag}_aa"]
        for i in range(len(A)):
            r = measure(X[i], A[i])
            if r:
                rows.append(dict(arm=tag, **r))
    df = pd.concat([pd.DataFrame(rows), pd.DataFrame(mpnn_rows)],
                   ignore_index=True)
    df.to_parquet(RES / "correction_noise.parquet", index=False)
    print(f"\nwrote {RES / 'correction_noise.parquet'}: {len(df)} rows\n")

    base = df[df.arm == "baseline"]
    b6 = ci((base.largest_patch >= 6).astype(float))
    print("REFERENCES: P(largest>=6) crystal 0.378, AFDB 0.656")
    print(f"{'arm':20s} {'P(>=6)':>20s} {'patch>=3':>9s} {'surf_ratio':>11s} "
          f"{'ca_sd':>7s} {'clash':>7s} {'rg':>6s} {'rsa':>6s} {'gates':>8s}")
    for arm in list(dict.fromkeys(df.arm)):
        g = df[df.arm == arm]
        m, lo, hi = ci((g.largest_patch >= 6).astype(float))
        v1 = g.ca_sd.mean() <= 0.10
        v2 = g.clash.mean() <= 0.10
        v3 = 1.95 <= g.rg.mean() <= 2.45
        v4 = 0.20 <= g.mean_rsa.mean() <= 0.45
        gates = "PASS" if all((v1, v2, v3, v4)) else "FAIL:" + "".join(
            n for n, ok in (("1", v1), ("2", v2), ("3", v3), ("4", v4))
            if not ok)
        print(f"  {arm:18s} {m:.3f} [{lo:.3f}, {hi:.3f}] "
              f"{g.n_patches_ge3.mean():9.3f} {g.surf_ratio.mean():11.4f} "
              f"{g.ca_sd.mean():7.3f} {g.clash.mean():7.3f} "
              f"{g.rg.mean():6.2f} {g.mean_rsa.mean():6.3f} {gates:>8s}")

    print(f"\nbaseline P(>=6) = {b6[0]:.3f} [{b6[1]:.3f}, {b6[2]:.3f}]")
    print("\nSTOPPING CRITERION: an arm counts as a success only if it passes")
    print("V1-V4 AND raises P(largest>=6) with a CI excluding the baseline")
    print("mean. Arms that break geometry do not count, however good the")
    print("primary metric looks.")
    win = []
    for arm in list(dict.fromkeys(df.arm)):
        if arm == "baseline":
            continue
        g = df[df.arm == arm]
        m, lo, hi = ci((g.largest_patch >= 6).astype(float))
        ok_g = (g.ca_sd.mean() <= 0.10 and g.clash.mean() <= 0.10
                and 1.95 <= g.rg.mean() <= 2.45
                and 0.20 <= g.mean_rsa.mean() <= 0.45)
        if ok_g and lo > b6[0]:
            win.append((arm, m))
    print(f"\n  SUCCESSFUL ARMS: {win if win else 'NONE -- correction attempt FAILS'}")


if __name__ == "__main__":
    main()
