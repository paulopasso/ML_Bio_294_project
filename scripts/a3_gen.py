#!/usr/bin/env python
"""AGENT 3 / sampling baselines: generation driver for the noise sweep.

Generates La-Proteina (LD1+AE1) samples under an explicit inference-noise
configuration and appends them to `results/a3_samples.npz`, keyed
`<arm>|L<len>|s<seed>|{X,aa,z,ca,m}` so that Agent 2's designability pipeline
can be joined onto exactly the same proteins later.

There are TWO independent noise knobs, both shipping at 0.1:
    model.bb_ca.simulation_step_params.sc_scale_noise          (backbone Ca)
    model.local_latents.simulation_step_params.sc_scale_noise  (latents)
Every override is asserted after mutation, and the realised config of each arm
is written to `results/a3_arm_config.json` so nothing is taken on trust.

`guidance_w` is 1.0 (= guidance OFF) and this checkpoint is unconditional;
autoguidance is "not supported for now" upstream. We record the realised value
and do not sweep it.

    OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 .venv/bin/python scripts/a3_gen.py \
        --spec bb=0.1,lat=0.1 --L 128 --seeds 0 --n 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
warnings.filterwarnings("ignore")

RES = Path("results")
NPZ = RES / "a3_samples.npz"
CFGJSON = RES / "a3_arm_config.json"
LD = "checkpoints/LD1_ucond_notri_512.ckpt"
AE = "checkpoints/AE1_ucond_512.ckpt"

# spec key -> (config branch, parameter group, parameter name)
KNOBS = {
    "bb":        ("bb_ca",         "simulation_step_params", "sc_scale_noise"),
    "lat":       ("local_latents", "simulation_step_params", "sc_scale_noise"),
    "bbscore":   ("bb_ca",         "simulation_step_params", "sc_scale_score"),
    "latscore":  ("local_latents", "simulation_step_params", "sc_scale_score"),
    "bbtlim":    ("bb_ca",         "simulation_step_params", "t_lim_ode"),
    "lattlim":   ("local_latents", "simulation_step_params", "t_lim_ode"),
    "latclamp":  ("local_latents", "gt",                    "clamp_val"),
    "bbclamp":   ("bb_ca",         "gt",                    "clamp_val"),
    "latgtp":    ("local_latents", "gt",                    "p"),
    "bbgtp":     ("bb_ca",         "gt",                    "p"),
}
DEFAULTS = {"bb": 0.1, "lat": 0.1}


def parse_spec(spec: str) -> dict:
    out = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split("=")
        k = k.strip()
        if k not in KNOBS:
            raise SystemExit(f"unknown knob {k!r}; known: {sorted(KNOBS)}")
        out[k] = float(v)
    return out


def arm_name(over: dict) -> str:
    """Canonical arm name: every knob that differs from the shipped default."""
    full = dict(DEFAULTS)
    full.update(over)
    bits = [f"bb{full['bb']:g}", f"lat{full['lat']:g}"]
    bits += [f"{k}{v:g}" for k, v in sorted(over.items())
             if k not in ("bb", "lat")]
    return "_".join(bits)


def apply_spec(fs, over: dict) -> dict:
    """Mutate inf_cfg in place; assert each override took; return realised cfg."""
    m = fs.model.inf_cfg.model
    full = dict(DEFAULTS)
    full.update(over)
    for k, val in full.items():
        branch, group, name = KNOBS[k]
        p = getattr(getattr(m, branch), group)
        setattr(p, name, val)
        got = getattr(p, name)
        assert got is not None and float(got) == float(val), (
            f"override {k} -> {val} did not take effect (got {got!r})")
    real = {}
    for branch in ("bb_ca", "local_latents"):
        b = getattr(m, branch)
        real[branch] = dict(
            simulation_step_params=dict(b.simulation_step_params),
            schedule=dict(b.schedule), gt=dict(b.gt))
    real["args"] = dict(fs.model.inf_cfg.args)
    return real


def merge_save(path: Path, updates: dict) -> int:
    """Merge `updates` into the npz at `path`, atomically.

    Two hazards this exists to close, both of which cost another agent data
    tonight:

    1. `np.savez_compressed(path, ...)` writes STRAIGHT INTO the live file. A
       kill, crash or full disk during that write leaves a truncated archive
       and destroys EVERY key in it -- not just the seed being written. The
       bank is now megabytes, so that window is real. Here the archive is
       built in a temporary file in the same directory and moved into place
       with `os.replace`, which is atomic on POSIX: at every instant the path
       holds either the complete old file or the complete new one.

    2. Re-saving a dict captured at start-up silently DROPS any key another
       process added in the meantime (lost update). So the file is re-read
       here, immediately before writing, rather than trusting a stale copy.

    Note the `finally` below only ever removes a temporary file. It never
    writes to `path`. A cleanup path that can write the real file is exactly
    the shape of bug that destroyed 30 folded structures tonight.
    """
    cur = dict(np.load(path, allow_pickle=True)) if path.exists() else {}
    before = len(cur)
    cur.update(updates)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp.npz")
    os.close(fd)
    tmp = Path(tmp)
    try:
        np.savez_compressed(tmp, **cur)   # name ends .npz, so numpy appends nothing
        os.replace(tmp, path)             # atomic
    finally:
        if tmp.exists():
            tmp.unlink()
    assert len(cur) >= before, "merge_save lost keys"
    return len(cur)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True,
                    help="comma-separated knob=value, e.g. bb=0.5,lat=1.0")
    ap.add_argument("--L", type=int, default=128)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--nsteps", type=int, default=400)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--suffix", default="",
                    help="appended to the arm name, e.g. _FINAL for the "
                         "frozen-config run at canonical footing, so it "
                         "cannot collide with the exploratory sweep keys")
    a = ap.parse_args()

    over = parse_spec(a.spec)
    arm = arm_name(over) + a.suffix
    seeds = [int(s) for s in a.seeds.split(",")]

    cache = dict(np.load(NPZ, allow_pickle=True)) if NPZ.exists() else {}
    todo = [s for s in seeds
            if a.force or f"{arm}|L{a.L}|s{s}|X" not in cache]
    print(f"arm {arm}  L={a.L}  n={a.n}  nsteps={a.nsteps}  seeds todo {todo}",
          flush=True)
    if not todo:
        print("  nothing to do (already cached)")
        return

    from laprot.flow import FlowSampler
    t_build = time.time()
    fs = FlowSampler(LD, AE, nsteps=a.nsteps)
    real = apply_spec(fs, over)
    print(f"  built in {time.time() - t_build:.0f}s; realised "
          f"bb={real['bb_ca']['simulation_step_params']['sc_scale_noise']} "
          f"lat={real['local_latents']['simulation_step_params']['sc_scale_noise']} "
          f"guidance_w={real['args'].get('guidance_w')} "
          f"ag_ratio={real['args'].get('ag_ratio')}", flush=True)

    allcfg = json.loads(CFGJSON.read_text()) if CFGJSON.exists() else {}
    timing = []
    for s in todo:
        t0 = time.time()
        out = fs.sample(a.L, a.n, seed=s, hook=None)
        dt = time.time() - t0
        timing.append(dt / a.n)
        key = f"{arm}|L{a.L}|s{s}"
        upd = {f"{key}|X": out["coords_ang"].astype(np.float32),
               f"{key}|aa": out["aatype"].astype(np.int16),
               f"{key}|z": out["z"].astype(np.float32),
               f"{key}|ca": out["ca_nm"].astype(np.float32),
               f"{key}|m": out["mask"]}
        cache.update(upd)
        nk = merge_save(NPZ, upd)
        print(f"  seed {s}: {dt:.0f}s total, {dt / a.n:.1f}s/sample "
              f"({nk} keys in bank)", flush=True)

    allcfg[f"{arm}|L{a.L}"] = dict(spec=a.spec, arm=arm, L=a.L, n=a.n,
                                   nsteps=a.nsteps, seeds=seeds,
                                   sec_per_sample=float(np.mean(timing)),
                                   realised=real)
    tmpc = CFGJSON.with_suffix(".json.tmp")
    tmpc.write_text(json.dumps(allcfg, indent=1, default=str))
    os.replace(tmpc, CFGJSON)
    print(f"  mean {np.mean(timing):.1f}s/sample -> {NPZ}")


if __name__ == "__main__":
    main()
