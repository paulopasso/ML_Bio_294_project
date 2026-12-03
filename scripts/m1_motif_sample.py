#!/usr/bin/env python
"""All-atom INDEXED motif scaffolding with La-Proteina LD4, on CPU.

Why this file exists: upstream's entry point (`proteinfoundation/generate.py`)
hard-asserts `torch.cuda.is_available()` in `setup()`, and its motif batch is
built inside `GenDataset.__getitem__`, which that assert makes unreachable.
This reproduces the batch construction faithfully and drives it through our
own CPU sampler (`laprot.flow.FlowSampler`, extended with `extra_batch`).

THE POINT OF THE EXPERIMENT. La-Proteina ships two independent inference
noise scales -- `bb_ca.sc_scale_noise` (eta_x) and
`local_latents.sc_scale_noise` (eta_z), both 0.1 by default. The published
work never varies them separately, and we measured that raising eta_z alone
changes surface chemistry substantially. Whether that transfers to FUNCTIONAL
design success is what this measures, on the benchmark the paper itself uses.
Nothing here presumes it does.

FIVE THINGS THAT ARE EASY TO GET WRONG, all handled explicitly:

1. x_motif must be MOTIF-CENTERED, not absolute PDB coordinates, and then
   masked -- upstream gen_dataset.py:255-260. Absolute coordinates are
   silently wrong: shapes are identical and the model still samples.
2. center_every_step must be False. It comes from the motif config, which is
   why `config_name` defaults to inference_motif_idx_aa; it is ASSERTED below
   rather than trusted, because inference_base sets it True.
3. Contig strings contain RANGES ("0-95/A46-48/..."), so each sample gets its
   own scaffold length and its own motif placement. We therefore parse
   per-sample and sample one protein per flow call. Batching would require
   grouping by realised length; it is an optimisation, not done here.
4. The MOTIF INDICES must be recorded per sample, or motif RMSD cannot be
   computed afterwards. They are derived from the parsed mask, not re-derived
   later from the sequence.
5. LD4 pairs with AE3_motif, NOT the AE1 every other result in this project
   uses. The latent space is a different one. Asserted by filename.

Writes one npz per (task, spec, seed) with coordinates, the motif target and
full provenance. Scoring is a separate step so the expensive sampling is
never repeated to change a threshold.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import motif_env                                              # noqa: E402
motif_env.setup()

LD4 = REPO / "checkpoints" / "LD4_motif_idx_aa.ckpt"
AE3 = REPO / "checkpoints" / "AE3_motif.ckpt"
MOTIF_DICT = (REPO / "vendor" / "la-proteina" / "configs" / "generation"
              / "motif_dict.yaml")
VENDOR = REPO / "vendor" / "la-proteina"
OUT = REPO / "results" / "motif"


def load_task(task: str) -> dict:
    md = yaml.safe_load(MOTIF_DICT.read_text())["dataset"]["motif_dict_cfg"]
    if task not in md:
        raise SystemExit(f"unknown task {task!r}; have {len(md)} entries")
    c = dict(md[task])
    c["motif_pdb_path"] = str(VENDOR / str(c["motif_pdb_path"]).lstrip("./"))
    return c


def build_batch(cfg: dict, seed: int, which: int):
    """One motif sample's batch, built exactly as GenDataset does.

    Returns (batch, nres, motif_res_idx, x_motif_raw) where motif_res_idx is
    the 0-based residue index of every motif position, needed for scoring.
    """
    from proteinfoundation.utils.motif_utils import parse_motif
    # parse_motif draws the scaffold lengths with the stdlib `random` module
    # (motif_utils.py:152 uses random.choices), NOT torch and NOT numpy. Seeding
    # only those two left the realised length and motif placement
    # nondeterministic run to run, so a run could not be reproduced from its
    # own provenance. All three are seeded here.
    import random as _random
    _seed = seed * 100003 + which
    torch.manual_seed(_seed)
    np.random.seed(_seed % (2**31 - 1))
    _random.seed(_seed)
    lengths, motif_masks, x_motifs, residue_types, outstrs = parse_motif(
        nsamples=1, **cfg)
    L = int(np.asarray(lengths).ravel()[0])
    mm = motif_masks[0].bool()                      # (L, 37)
    xm = x_motifs[0].float()                        # (L, 37, 3)
    rt = residue_types[0]                           # (L,)

    # ---- upstream centering, gen_dataset.py:255-260 ----------------------
    flat_x, flat_m = xm.flatten(0, 1), mm.flatten(0, 1)
    center = flat_x[flat_m].mean(dim=0)
    xm = (xm - center) * mm[..., None]

    # ---- THE DATALOADER DIMENSION ---------------------------------------
    # `full_simulation` opens with
    #     for key, value in batch.items():
    #         if isinstance(value, torch.Tensor) and value.dim() > 0 \
    #                 and value.size(0) == 1:
    #             batch[key] = value.squeeze(0)
    # (product_space_flow_matcher.py:561-568). Upstream's dataset items are
    # ALREADY batched -- `__getitem__` returns shape (nsamples, num_res, ...)
    # -- and the DataLoader then wraps them in one more singleton dim, which
    # that loop strips. So a tensor arriving here must carry TWO leading
    # dims: (1, nsamples, ...). Passing the natural (nsamples, L, 37) gets
    # the SAMPLE dimension squeezed away instead, and the immediately
    # following `assert mask.shape == (nsamples, n)` catches it -- loudly,
    # which is the only reason this was cheap to find.
    def _dl(t):
        return t[None]                              # (1, nsamples, ...)

    batch = {
        "motif_mask": _dl(mm[None]),                    # (1, 1, L, 37)
        "x_motif": _dl(xm[None]),                       # (1, 1, L, 37, 3)
        "seq_motif_mask": _dl(mm.sum(-1).bool()[None]), # (1, 1, L)
        "seq_motif": _dl(rt[None]),                     # (1, 1, L)
        "mask": _dl(torch.ones(1, L, dtype=torch.bool)),# (1, 1, L)
    }
    idx = torch.nonzero(mm.sum(-1) > 0).flatten().numpy().astype(np.int32)
    return batch, L, idx, outstrs[0] if outstrs else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--spec", default="", help="e.g. 'bb=0.1,lat=1.0'")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nsteps", type=int, default=None)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()

    for p in (LD4, AE3):
        if not p.exists():
            raise SystemExit(f"missing checkpoint {p}")
    assert "AE3" in AE3.name, "LD4 must be paired with AE3_motif, not AE1"

    import a3_gen                                   # knob machinery, reused
    from laprot.flow import FlowSampler

    cfg = load_task(a.task)
    # TASK/CHECKPOINT GUARD. motif_dict.yaml holds 52 entries: 26 `all_atom`
    # and 26 `tip_atoms`. LD4 is the idx_AA model; the tip tasks belong to
    # LD5_motif_idx_tip. Feeding a tip task to LD4 conditions the all-atom
    # model on a tip-only motif -- silently out of distribution, no error.
    mode_ = cfg.get("atom_selection_mode")
    if mode_ != "all_atom":
        raise SystemExit(
            f"task {a.task!r} has atom_selection_mode={mode_!r}; "
            f"{LD4.name} is the ALL-ATOM indexed model. Tip-atom tasks "
            f"require LD5_motif_idx_tip.ckpt, which is not installed.")
    over = a3_gen.parse_spec(a.spec)
    arm = a3_gen.arm_name(over)
    tag = a.tag or f"{a.task}|{arm}|s{a.seed}"
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"m1_{a.task}_{arm}_s{a.seed}.npz"

    t0 = time.time()
    fs = FlowSampler(LD4, AE3, device="cpu", nsteps=a.nsteps,
                     config_name="inference_motif_idx_aa")
    real = a3_gen.apply_spec(fs, over)
    ces = fs.model.inf_cfg.model.bb_ca.simulation_step_params.get(
        "center_every_step", None)
    assert ces is False, (
        f"center_every_step must be False for motif sampling, got {ces!r}: "
        "absolute motif placement is incompatible with per-step zero-CoM")
    print(f"[m1] loaded in {time.time()-t0:.0f}s  arm={arm}  "
          f"bb={real['bb_ca']['simulation_step_params']['sc_scale_noise']} "
          f"lat={real['local_latents']['simulation_step_params']['sc_scale_noise']} "
          f"nsteps={fs.model.inf_cfg.args.nsteps}  center_every_step={ces}")

    store = {}
    for i in range(a.n):
        t1 = time.time()
        batch, L, midx, outstr = build_batch(cfg, a.seed, i)
        out = fs.sample(nres=L, nsamples=1, seed=a.seed * 1000 + i,
                        extra_batch=batch)
        # full_simulation squeezes its batch dict IN PLACE. We rely on
        # FlowSampler building a fresh dict, so ours keeps both leading dims.
        # If that ever changes, [0, 0] below would silently slice a (37, 3)
        # and store garbage, so it is checked rather than assumed.
        assert batch["x_motif"].ndim == 5, (
            f"batch was mutated by full_simulation: x_motif.ndim="
            f"{batch['x_motif'].ndim}, expected 5")
        k = f"{tag}|{i:03d}"
        store[f"{k}|coords"] = out["coords_ang"][0].astype(np.float32)
        store[f"{k}|aatype"] = out["aatype"][0].astype(np.int8)
        store[f"{k}|mask"] = out["mask"][0]
        store[f"{k}|motif_idx"] = midx
        # [0,0] strips BOTH the dataloader dim and the sample dim, so what is
        # stored is (L, 37, 3) / (L, 37) / (L,) for one protein.
        store[f"{k}|x_motif"] = batch["x_motif"][0, 0].numpy().astype(np.float32)
        store[f"{k}|motif_mask"] = batch["motif_mask"][0, 0].numpy()
        store[f"{k}|seq_motif"] = batch["seq_motif"][0, 0].numpy().astype(np.int8)
        store[f"{k}|L"] = np.int32(L)
        # the REALISED contig: the only record of which scaffold lengths were
        # actually drawn for this sample. The task's generic contig_string
        # contains ranges and cannot recover it.
        store[f"{k}|contig_realised"] = np.array(str(outstr), dtype=object)
        store[f"{k}|aatype_full"] = out["aatype"][0].astype(np.int8)
        print(f"[m1] {a.task} {arm} s{a.seed} #{i}  L={L} "
              f"motif_res={len(midx)}  {time.time()-t1:.0f}s")
    store["_provenance"] = np.array([repr(dict(
        task=a.task, arm=arm, spec=a.spec, seed=a.seed, n=a.n,
        nsteps=int(fs.model.inf_cfg.args.nsteps), ld=LD4.name, ae=AE3.name,
        realised=real, contig=cfg.get("contig_string"),
        atom_selection_mode=cfg.get("atom_selection_mode")))], dtype=object)
    np.savez_compressed(out_path, **store, allow_pickle=True)
    print(f"[m1] wrote {out_path}  ({a.n} samples, "
          f"{time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
