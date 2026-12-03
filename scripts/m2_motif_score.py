#!/usr/bin/env python
"""Direct motif RMSD for the samples m1 wrote. No folding model needed.

This is the DESIGN-SIDE measurement: how well the generated structure places
the motif it was conditioned on. It uses upstream's own `rmsd_metric`
(metrics/designability.py:223), pure torch + Kabsch, so it is exact and runs
on CPU in milliseconds.

IT IS NOT A SUCCESS RATE, and must not be reported as one. The paper's motif
success criterion is motif scRMSD -- the motif RMSD measured on an ESMFold
prediction of a ProteinMPNN sequence, jointly with designability gates. Our
own project established the distinction the hard way: chemistry measured on
the intended backbone did not survive folding, and two headline claims died
of it. The same caution applies here with the same force, which is why this
script reports "motif placed on the generated backbone" and nothing stronger.

Three modes are computed because they answer different questions:
  ca        did the motif's fold-level placement come out right
  bb3o      did the backbone geometry come out right
  all_atom  did the SIDE CHAINS come out right -- the only one that speaks to
            the all-atom claim, and the one most likely to be bad

Thresholds are reported as a sweep, not a single gate, and the paper's <1.0 A
and the looser <2.0 A are both shown.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import motif_env                                              # noqa: E402
motif_env.setup()

OUT = REPO / "results" / "motif"


def score_file(path: Path) -> list[dict]:
    from proteinfoundation.metrics.designability import rmsd_metric
    z = dict(np.load(path, allow_pickle=True))
    prov = {}
    if "_provenance" in z:
        try:
            prov = eval(z["_provenance"][0])      # our own repr, written by m1
        except Exception:
            prov = {}
    keys = sorted({k.rsplit("|", 1)[0] for k in z if "|coords" in k})
    rows = []
    for k in keys:
        coords = torch.from_numpy(z[f"{k}|coords"]).float()      # (L,37,3) ANG
        # UNITS. parse_motif returns x_motif in NANOMETRES -- it applies
        # ang_to_nm when reading the PDB (motif_utils.py:271 and :347) -- while
        # sample_formatting returns coordinates in ANGSTROM. Comparing them
        # directly is a silent factor-of-10 error that does not crash and
        # produces a plausible-looking RMSD of a few angstrom. It cost one
        # wrong reading of this very file: the first scored sample came back
        # at 4.70 A CA / 5.21 A all-atom, which looked like a failed pipeline
        # and was actually a failed comparison. nm_to_ang_scale = 10.0,
        # coors_utils.py:46.
        xmot = torch.from_numpy(z[f"{k}|x_motif"]).float() * 10.0  # nm -> ANG
        mmask = torch.from_numpy(z[f"{k}|motif_mask"]).bool()    # (L,37)
        midx = z[f"{k}|motif_idx"].tolist()
        r = dict(file=path.name, key=k, task=prov.get("task"),
                 arm=prov.get("arm"), seed=prov.get("seed"),
                 L=int(z[f"{k}|L"]), n_motif_res=len(midx),
                 n_motif_atoms=int(mmask.sum()))
        for mode in ("ca", "bb3o", "all_atom"):
            try:
                v = rmsd_metric(coords, xmot, mask_atom_37=mmask, mode=mode,
                                align=True, residue_indices=midx)
                r[f"rmsd_{mode}"] = float(v)
            except Exception as e:
                r[f"rmsd_{mode}"] = np.nan
                r[f"err_{mode}"] = f"{type(e).__name__}: {e}"[:80]
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="m1_*.npz")
    a = ap.parse_args()
    files = sorted(OUT.glob(a.glob))
    if not files:
        raise SystemExit(f"no files matching {OUT}/{a.glob}")
    rows = []
    for f in files:
        rows += score_file(f)
    d = pd.DataFrame(rows)
    dest = REPO / "results" / "m2_motif_rmsd.parquet"
    d.to_parquet(dest, index=False)
    print(f"scored {len(d)} samples from {len(files)} files -> {dest}\n")
    print("MOTIF RMSD ON THE GENERATED BACKBONE (design-side; NOT a success "
          "rate -- see module docstring)\n")
    for mode in ("ca", "bb3o", "all_atom"):
        c = f"rmsd_{mode}"
        if c not in d:
            continue
        g = d.groupby(["task", "arm"])[c].agg(["count", "median", "mean",
                                               "min"])
        g["frac<1.0"] = d.groupby(["task", "arm"])[c].apply(
            lambda s: float((s < 1.0).mean()))
        g["frac<2.0"] = d.groupby(["task", "arm"])[c].apply(
            lambda s: float((s < 2.0).mean()))
        print(f"--- mode={mode} ---")
        print(g.to_string(float_format=lambda v: f"{v:.3f}"))
        print()


if __name__ == "__main__":
    main()
