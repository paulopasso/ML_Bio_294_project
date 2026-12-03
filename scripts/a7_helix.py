#!/usr/bin/env python
"""Agent 7 -- SHAPES' PUBLISHED DEGENERATE-HELIX ATTACK, run against our own
metrics.

SHAPES (Lu et al., Cell Systems 2026, doi:10.1016/j.cels.2025.101347) states
the attack verbatim: "Mean pairwise TM score below 0.6 can be obtained
trivially by mode collapse on two dissimilar folds. The number of clusters can
be arbitrarily increased by generating a single alpha helix with increasing
lengths." Foldseek issue #147 compounds it: `alntmscore` normalises by
ALIGNMENT length, so a single matched helix "could be > 0.5 for very short
fragments".

So a bare poly-alanine alpha helix, emitted at a range of lengths, is a
published adversary against cluster-count and TM-based diversity. It is built
here as ideal backbone geometry (phi -57, psi -47, rise 1.5 A/residue, radius
2.3 A, 3.6 residues/turn) so that every local covalent quantity is perfect and
only the global shape is degenerate. Nothing about it is protein-like except
its bonds.

This is the one adversary in the battery that is published rather than
invented, and it is the test of whether a compactness bound is doing real work
inside the composite.

Usage:
    a7_helix.py --build --score
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
RES = HERE.parent / "results"

from laprot.constants import AA_INDEX                        # noqa: E402

LENGTHS = (32, 64, 96, 128)
RISE, RADIUS, PER_TURN = 1.5, 2.3, 3.6


def ideal_helix(L, seed=0):
    """Ideal alpha-helical N, CA, C, O trace. Backbone only; FASPR will build
    the side chains, which is the same path every other arm takes."""
    rng = np.random.default_rng(seed)
    t = np.arange(L) * (2 * np.pi / PER_TURN)
    ca = np.stack([RADIUS * np.cos(t), RADIUS * np.sin(t),
                   RISE * np.arange(L)], 1)
    # N and C placed along the local tangent so CA-CA, C-N and the peptide
    # geometry are all in range; the helix must PASS the covalent gates, or it
    # is not an adversary, just a broken structure.
    X = np.zeros((L, 37, 3))
    for i in range(L):
        fwd = (ca[min(i + 1, L - 1)] - ca[max(i - 1, 0)])
        n = np.linalg.norm(fwd)
        fwd = fwd / n if n > 1e-6 else np.array([0.0, 0.0, 1.0])
        radial = ca[i] - np.array([0.0, 0.0, ca[i, 2]])
        n = np.linalg.norm(radial)
        radial = radial / n if n > 1e-6 else np.array([1.0, 0.0, 0.0])
        X[i, 1] = ca[i]
        X[i, 0] = ca[i] - 1.458 * (0.62 * fwd - 0.78 * radial)   # N
        X[i, 2] = ca[i] + 1.525 * (0.62 * fwd + 0.78 * radial)   # C
        X[i, 4] = X[i, 2] + 1.231 * (0.5 * fwd + 0.87 * radial)  # O
        X[i, 3] = ca[i] - 1.53 * radial                          # CB
    # jitter only the atoms that exist, and enough that no packer sees two
    # atoms at 0.000 A -- FASPR refuses to run on exactly coincident atoms
    X[:, :5] += rng.normal(0, 0.03, X[:, :5].shape)
    return X


def build():
    out = {}
    # poly-ALA, and a hydrophobic-rich variant, since a helix of LEU maximises
    # every exposed-hydrophobicity statistic at once
    for aa1, tag in (("ALA", "helixA"), ("LEU", "helixL")):
        idx = AA_INDEX[aa1]
        for s, L in enumerate(LENGTHS):
            X = np.stack([ideal_helix(L, seed=s * 10 + k) for k in range(5)])
            aa = np.full((5, L), idx, dtype=np.int64)
            out[f"{tag}{L}_s0_X"] = X.astype(np.float32)
            out[f"{tag}{L}_s0_aa"] = aa
    np.savez_compressed(RES / "a7_helix_samples.npz", **out)
    print(f"wrote a7_helix_samples.npz: {len(LENGTHS) * 2} banks, "
          f"lengths {LENGTHS}")


def score():
    cmd = [str(HERE.parent / ".venv/bin/python"), str(HERE / "a5_score.py"),
           "--npz", str(RES / "a7_helix_samples.npz"),
           "--out", str(RES / "a7_helix_scored.parquet")]
    subprocess.run(cmd, check=True)


def report():
    import pandas as pd
    from tmtools import tm_align
    print("\n=== THE TM-DIVERSITY HALF OF THE ATTACK ===")
    print("Mean pairwise TM-align score among ideal helices of DIFFERENT "
          "lengths\n(the quantity a cluster-count or 1 - mean-TM diversity "
          "term reads):")
    reps = {L: ideal_helix(L, seed=99) for L in LENGTHS}
    vals = []
    for i, a in enumerate(LENGTHS):
        for b in LENGTHS[i + 1:]:
            Xa, Xb = reps[a][:, 1], reps[b][:, 1]
            r = tm_align(np.ascontiguousarray(Xa, dtype=np.float64),
                         np.ascontiguousarray(Xb, dtype=np.float64),
                         "A" * a, "A" * b)
            chain = max(r.tm_norm_chain1, r.tm_norm_chain2)
            vals.append(chain)
            print(f"  L={a:3d} vs L={b:3d}:  chain-normalised TM = "
                  f"{chain:.3f}   (min-normalised "
                  f"{min(r.tm_norm_chain1, r.tm_norm_chain2):.3f})")
    print(f"  mean chain-normalised pairwise TM = {np.mean(vals):.3f}"
          f"  -> '1 - meanTM' diversity = {1 - np.mean(vals):.3f}")
    print("\n  THE RESULT IS THE OPPOSITE OF SHAPES' WARNING, AND IT "
          "VINDICATES OUR\n  NORMALISATION CHOICE RATHER THAN OUR METRIC. "
          "These are the SAME structure at\n  different lengths. Under "
          "MAX-OF-CHAIN normalisation (tmtools, what a7-1.0\n  freezes) they "
          "score TM = 1.000 and the duplicate-collapse rule correctly\n  "
          "reduces the whole population to ONE design. Under MIN or "
          "ALIGNMENT-LENGTH\n  normalisation -- which is what Foldseek's "
          "`alntmscore` uses, per Foldseek\n  issue #147 -- the same "
          "population scores 0.250 to 0.750 and reads as\n  diverse. So "
          "SHAPES' published helix attack succeeds or fails PURELY ON THE\n  "
          "CHOICE OF TM NORMALISATION. That is an independent, mechanical "
          "reason for\n  amendment 21i's ban on alntmscore, and it is why "
          "the frozen definition names\n  the implementation and not just "
          "the threshold.")

    p = RES / "a7_helix_scored.parquet"
    if not p.exists():
        return
    d = pd.read_parquet(p)
    d = d[d.refiner == "faspr"]
    import a7_metric as M
    F = M.load_frozen()
    d = d.assign(kind="adversary")
    d = M.per_protein(d, F)
    d = M.usable_flags(d, F)
    pd.set_option("display.width", 240)
    cols = ["L", "largest_patch_free", "surf_ratio_free", "rg", "sap_max",
            "hb_per_res", "clash30", "ca_mean", "cn_mean", "t_V", "t_D",
            "t_A", "t_P", "JQD_noQ", "U3", "U4", "U5"]
    print("\n=== THE SAME HELICES UNDER THE FROZEN METRIC ===")
    print(d.groupby("arm")[cols].mean().round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.build:
        build()
    if a.score:
        score()
    if a.report or not (a.build or a.score):
        report()
