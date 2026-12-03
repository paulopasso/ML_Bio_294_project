#!/usr/bin/env python
"""AGENT 4: the guidance sweep (seed 0 only) and the frozen final evaluation.

Two phases, kept apart on purpose:

  --phase tune   seed 0 ONLY. Explores where in t to guide, how hard, on which
                 variables, and with which objective terms. Nothing here is a
                 result; it selects a configuration.
  --phase final  the configuration frozen in AGENT-4-guidance.md, run on seeds
                 0, 1 and 2 with n = 8, i.e. 24 proteins per arm, against a
                 matched unguided high-noise control on the same seeds.

Every generated structure is cached in `results/a4_samples.npz` so that
Agent 2's refolding pipeline can score the same coordinates without
regenerating them, and so a rerun costs nothing.

    .venv/bin/python scripts/a4_sweep.py --phase tune --arms rep_a3e4,...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from exp_correction_noise import measure, validity  # noqa: E402

LD = "checkpoints/LD1_ucond_notri_512.ckpt"
AE = "checkpoints/AE1_ucond_512.ckpt"
RES = Path("results")
BANK = RES / "a4_samples.npz"
L_GEN, N_GEN, NSTEPS = 128, 8, 400

# A spec is: noise, alpha_z, alpha_ca, (t_lo, t_hi), every, w_rep, w_hyd, w_mar
SPEC = dict
ARMS = {
    # --- controls, needed to attribute anything at all
    "base":        SPEC(kind="gen", noise=0.1),
    "hinoise":     SPEC(kind="gen", noise=1.0),

    # --- PRIMARY: closed-form projection in the loop. No gradients, no
    #     decoder backward pass. "ca" needs no decoder call at all.
    "proj_ca":     SPEC(kind="proj", noise=1.0, pmode="ca", beta=1.0),
    "proj_at":     SPEC(kind="proj", noise=1.0, pmode="atom", beta=1.0),
    "proj_at_b03": SPEC(kind="proj", noise=1.0, pmode="atom", beta=0.3),
    "proj_at_e4":  SPEC(kind="proj", noise=1.0, pmode="atom", beta=1.0,
                        every=4),
    "proj_at_late": SPEC(kind="proj", noise=1.0, pmode="atom", beta=1.0,
                         t_lo=0.90, t_hi=1.0),

    # --- PRIMARY: post-hoc projection. One correction on the finished
    #     sample, ~14 ms/protein. The cheapest thing in the study and the
    #     baseline every in-loop arm must beat to justify itself.
    # tau_polar = 3.4 is the UNCORRECTED single-threshold operator, kept
    # because it is what the cached 3-seed numbers and Agent 5's H-bond
    # measurement were made with. ph_proj_c is the corrected, element-aware
    # version (section 3c).
    "ph_proj":     SPEC(kind="php", src="hinoise", pmode="atom",
                        tau_polar=3.4),
    "ph_proj_c":   SPEC(kind="php", src="hinoise", pmode="atom",
                        tau_polar=2.6),

    # --- COMPARISON ONLY, sized minimally: gradient guidance. Published
    #     already (GOLD, MPGD-LDM, ProtScape); kept to answer whether the
    #     decoder backward pass buys anything over the projection.
    "grad_rep":    SPEC(kind="guide", noise=1.0, alpha_z=1e-3, w_rep=1.0),
    "grad_mar":    SPEC(kind="guide", noise=1.0, alpha_z=1e-2, w_rep=1.0,
                        w_mar=1.0),

    # --- side-chain PLACEMENT guidance: the one channel the saturation
    #     argument does not cover (see AGENT-4-guidance.md section 3b).
    #     Guides local_latents only, so every Ca is exactly fixed and gates
    #     V1/V3 hold by construction.
    "place_a3e3":  SPEC(kind="guide", noise=1.0, alpha_z=3e-3, w_rep=1.0,
                        w_place=1.0),
    "place_a1e2":  SPEC(kind="guide", noise=1.0, alpha_z=1e-2, w_rep=1.0,
                        w_place=1.0),
}
ARMS.update({
    # post-hoc latent gradient descent, the gradient analogue of ph_proj
    "ph_grad":     SPEC(kind="phg", src="hinoise", iters=30, alpha_z=1e-2,
                        w_rep=1.0),
})
DEFAULTS = SPEC(kind="gen", noise=1.0, alpha_z=0.0, alpha_ca=0.0, t_lo=0.15,
                t_hi=1.0, every=1, w_rep=0.0, w_hyd=0.0, w_mar=0.0,
                w_place=0.0, src=None, iters=0, pmode="atom", beta=0.0,
                tau_polar=2.6)


def spec_of(tag):
    s = dict(DEFAULTS)
    s.update(ARMS[tag])
    return s


def load_bank():
    return dict(np.load(BANK, allow_pickle=True)) if BANK.exists() else {}


def generate(tag, seed, n, nsteps, bank):
    """Generate one (arm, seed) cell, or return it from the cache."""
    from a4_guide import (CleanPred, GuidanceHook, PhysicalObjective,
                          ProjectionHook, make_sampler)
    from laprot.encoder import Autoencoder

    key = f"{tag}_s{seed}"
    if f"{key}_aa" in bank:
        return (bank[f"{key}_X"], bank[f"{key}_aa"],
                float(bank[f"{key}_wall"]), None)
    s = spec_of(tag)
    fs = make_sampler(LD, AE, nsteps=nsteps, sc_scale_noise=s["noise"])
    cap = CleanPred().install(fs.model.fm)
    hk = None
    if s["kind"] == "guide":
        obj = PhysicalObjective(w_rep=s["w_rep"], w_hyd=s["w_hyd"],
                                w_mar=s["w_mar"], w_place=s["w_place"])
        hk = GuidanceHook(Autoencoder(AE), cap, obj, alpha_z=s["alpha_z"],
                          alpha_ca=s["alpha_ca"],
                          window=(s["t_lo"], s["t_hi"]), every=s["every"])
    elif s["kind"] == "proj":
        hk = ProjectionHook(cap, mode=s["pmode"], beta=s["beta"],
                            window=(s["t_lo"], s["t_hi"]), every=s["every"],
                            ae=Autoencoder(AE) if s["pmode"] == "atom"
                            else None)
    t0 = time.time()
    out = fs.sample(L_GEN, n, seed=seed, hook=hk)
    wall = time.time() - t0
    cap.restore()
    del fs
    bank[f"{key}_X"] = out["coords_ang"]
    bank[f"{key}_aa"] = out["aatype"]
    bank[f"{key}_z"] = out["z"]
    bank[f"{key}_ca"] = out["ca_nm"]
    bank[f"{key}_wall"] = np.array(wall)
    np.savez_compressed(BANK, **bank)
    log = pd.DataFrame(hk.log) if (hk and hk.log) else None
    if log is not None:
        log["arm"], log["seed"] = tag, seed
    return out["coords_ang"], out["aatype"], wall, log


def posthoc_proj(tag, seed, n, bank):
    """Post-hoc closed-form projection of a finished sample. ~14 ms/protein,
    no network call beyond the one the sample already paid for."""
    from a4_projection import project_one
    s = spec_of(tag)
    src = f"{s['src']}_s{seed}"
    assert f"{src}_aa" in bank, f"generate arm {s['src']} seed {seed} first"
    X0, aa0 = bank[f"{src}_X"], bank[f"{src}_aa"]
    t0 = time.time()
    Xs = []
    for b in range(min(n, len(aa0))):
        _, co2, _ = project_one(X0[b], aa0[b], s["pmode"],
                                tau_polar=s["tau_polar"])
        Xs.append(co2.numpy())
    wall = time.time() - t0
    X, aa = np.stack(Xs), aa0[:len(Xs)]
    key = f"{tag}_s{seed}"
    bank[f"{key}_X"], bank[f"{key}_aa"] = X, aa
    bank[f"{key}_wall"] = np.array(wall)
    np.savez_compressed(BANK, **bank)
    return X, aa, wall, None


def posthoc(tag, seed, n, bank):
    """THE CONTROL IN-LOOP GUIDANCE MUST BEAT.

    Take the finished sample's latent and run plain gradient descent on the
    SAME objective, outside the generative process. If this matches in-loop
    guidance, then guidance is not guidance: it is post-hoc latent
    refinement, it belongs in Agent 5's refinement arm, and it costs a
    fraction as much (a few decodes instead of one per integration step).
    """
    import torch
    from a4_guide import PhysicalObjective, decode_grad
    from laprot.encoder import Autoencoder

    s = spec_of(tag)
    src = f"{s['src']}_s{seed}"
    assert f"{src}_z" in bank, f"generate arm {s['src']} seed {seed} first"
    z0, ca0 = bank[f"{src}_z"], bank[f"{src}_ca"]
    ae = Autoencoder(AE)
    obj = PhysicalObjective(w_rep=s["w_rep"], w_hyd=s["w_hyd"],
                            w_mar=s["w_mar"], w_place=s["w_place"])
    t0 = time.time()
    Xs, aas = [], []
    for b in range(min(n, len(z0))):
        z = torch.tensor(z0[b][None], dtype=torch.float32)
        ca = torch.tensor(ca0[b][None], dtype=torch.float32)
        for _ in range(s["iters"]):
            z = z.detach().requires_grad_(True)
            with torch.enable_grad():
                coords, lg, am = decode_grad(ae, z, ca)
                E, _ = obj(coords, lg, am)
                E.backward()
            g = z.grad
            gr = g.norm() / np.sqrt(g.numel())
            zr = z.detach().norm() / np.sqrt(z.numel())
            z = z.detach() - s["alpha_z"] * (zr / (gr + 1e-12)) * g
        d = ae.decode(z.detach()[0].numpy(), ca0[b])
        Xs.append(d["coords_ang"])
        aas.append(d["aatype"])
    wall = time.time() - t0
    X, aa = np.stack(Xs), np.stack(aas)
    key = f"{tag}_s{seed}"
    bank[f"{key}_X"], bank[f"{key}_aa"] = X, aa
    bank[f"{key}_wall"] = np.array(wall)
    np.savez_compressed(BANK, **bank)
    return X, aa, wall, None


def boot(v, n=4000, seed=0):
    v = np.asarray([x for x in v if np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    r = np.random.default_rng(seed)
    d = v[r.integers(0, len(v), (n, len(v)))].mean(1)
    return v.mean(), *np.percentile(d, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["tune", "final"], required=True)
    ap.add_argument("--arms", required=True,
                    help="comma-separated arm tags from ARMS")
    ap.add_argument("--n", type=int, default=N_GEN)
    ap.add_argument("--nsteps", type=int, default=NSTEPS)
    args = ap.parse_args()

    seeds = [0] if args.phase == "tune" else [0, 1, 2]
    tags = args.arms.split(",")
    for t in tags:
        assert t in ARMS, f"unknown arm {t}; known: {sorted(ARMS)}"

    bank = load_bank()
    rows, logs = [], []
    for tag in tags:
        for seed in seeds:
            kind = spec_of(tag)["kind"]
            if kind == "php":
                X, aa, wall, log = posthoc_proj(tag, seed, args.n, bank)
            elif kind == "phg":
                X, aa, wall, log = posthoc(tag, seed, args.n, bank)
            else:
                X, aa, wall, log = generate(tag, seed, args.n, args.nsteps,
                                            bank)
            if log is not None:
                logs.append(log)
            print(f"  {tag} seed {seed}: {wall:.0f}s "
                  f"({wall / len(aa):.1f}s/sample)", flush=True)
            for b in range(len(aa)):
                m = measure(X[b], aa[b]) or validity(X[b], aa[b])
                rows.append(dict(arm=tag, seed=seed, sample=b,
                                 s_per_sample=wall / len(aa),
                                 **spec_of(tag), **m))
    df = pd.DataFrame(rows)
    out = RES / f"a4_{args.phase}.parquet"
    if out.exists():
        old = pd.read_parquet(out)
        df = pd.concat([old[~old.arm.isin(tags)], df], ignore_index=True)
    df.to_parquet(out, index=False)
    if logs:
        lp = RES / f"a4_{args.phase}_objtrace.parquet"
        lg = pd.concat(logs, ignore_index=True)
        if lp.exists():
            o = pd.read_parquet(lp)
            lg = pd.concat([o[~o.arm.isin(tags)], lg], ignore_index=True)
        lg.to_parquet(lp, index=False)

    print(f"\n  wrote {out}  (n={len(df)} proteins, {df.arm.nunique()} arms)")
    hdr = (f"\n  {'arm':>12s} {'n':>3s} {'s/samp':>7s} {'ca_mean':>8s} "
           f"{'ca_sd':>6s} {'clash':>6s} {'rg':>5s} {'rsa':>5s} "
           f"{'surf_ratio (CI)':>26s} {'lrg':>5s} {'P>=6':>6s} {'gates':>8s}")
    print(hdr)
    for tag in tags:
        g = df[df.arm == tag]
        v1 = (3.75 <= g.ca_mean.mean() <= 3.85) and g.ca_sd.mean() <= 0.10
        v2 = g.clash.mean() <= 0.10
        v3 = 1.95 <= g.rg.mean() <= 2.45
        v4 = 0.20 <= g.mean_rsa.mean() <= 0.45
        bad = "".join(k for k, c in (("1", v1), ("2", v2), ("3", v3),
                                     ("4", v4)) if not c)
        m, lo, hi = boot(g.surf_ratio)
        print(f"  {tag:>12s} {len(g):3d} {g.s_per_sample.mean():7.1f} "
              f"{g.ca_mean.mean():8.3f} {g.ca_sd.mean():6.3f} "
              f"{g.clash.mean():6.3f} {g.rg.mean():5.2f} "
              f"{g.mean_rsa.mean():5.2f} "
              f"{m:7.3f} [{lo:.3f}, {hi:.3f}] "
              f"{g.largest_patch.mean():5.2f} "
              f"{(g.largest_patch >= 6).mean():6.3f} "
              f"{('PASS' if not bad else 'FAIL' + bad):>8s}")
    print("\n  reference points: surf_ratio LD1 0.16, crystal 0.59, AFDB 0.65; "
          "P(largest>=6) LD1 0/30, crystal 0.378, AFDB 0.656")
    print(f"  specs: {json.dumps({t: spec_of(t) for t in tags}, default=str)}")


if __name__ == "__main__":
    main()
