#!/usr/bin/env python
"""AGENT 4: negative alanine bias (exp 1) and MPNN temperature sweep (exp 2).

Exp 1 -- is the retraction final?  Re-run MPNN on HIGH-NOISE backbones with a
negative alanine bias (standard MPNN practice per Goverde, which makes our
unbiased run the unusual choice). If the identity-free patch gain vanishes, the
retraction is final and we have a clean negative about a gameable metric. If it
survives a bias that strips the ALA padding, the result is rehabilitated.

Exp 2 -- the brief's own question. We varied La-Proteina's noise while holding
MPNN at T=0.1, but MPNN's composition bias depends on ITS temperature too, so
we varied one of two temperature-like knobs and attributed the whole effect to
ours. Sweep MPNN T on B0 DEFAULT backbones and measure the same chemistry.

One sequence per backbone so rows stay independent (single-draw estimator).
Pre-registered in AGENT-4-redesign.md section 9.

    .venv/bin/python scripts/a4_biastemp.py --exp 1
    .venv/bin/python scripts/a4_biastemp.py --exp 2
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

# own implementations, from task 1 -- nothing from a5_*/a6_*
from a4_strictset import (SETS, KD, EIS, NBR_CUT, LINK, my_virtual_cb,
                          my_burial, my_single_linkage)
from laprot import knob                                        # noqa: E402
from laprot.constants import ATOM37_INDEX                      # noqa: E402

REPO = HERE.parent
RES = REPO / "results"
SCRATCH = Path(
    "/private/tmp/claude-501/-Users-paulruiz-Documents-ML-Bio-294-project/"
    "09167c41-c4bd-452e-b62b-c40a175bbad5/scratchpad/a4bt")
MPNN = REPO / "vendor" / "proteinmpnn" / "repo" / "protein_mpnn_run.py"
BB = [ATOM37_INDEX[a] for a in ("N", "CA", "C", "O")]

BANK = {"high": {0: "noise_global_1.0", 1: "noise_global_1.0_s1",
                 2: "noise_global_1.0_s2"},
        "b0": {0: "baseline", 1: "baseline_s1", 2: "baseline_s2"}}

# (tag, parent, temperature, ala_bias)
ARMS_E1 = [
    ("hi_T0.1_ala0.0",  "high", "0.1", None),   # anchor = the retracted arm
    ("hi_T0.1_ala-0.5", "high", "0.1", -0.5),
    ("hi_T0.1_ala-1.0", "high", "0.1", -1.0),
]
ARMS_E2 = [
    ("b0_T0.1", "b0", "0.1", None),
    ("b0_T0.2", "b0", "0.2", None),
    ("b0_T0.3", "b0", "0.3", None),
    ("b0_T0.5", "b0", "0.5", None),
    # the matched high-noise anchor at T=0.1, for the frontier comparison
    ("hi_T0.1", "high", "0.1", None),
]


def write_bb(parent, seed, i, X, aa):
    d = SCRATCH / "in"
    d.mkdir(parents=True, exist_ok=True)
    tag = f"{parent}_s{seed}_{i:02d}"
    p = d / f"{tag}.pdb"
    if not p.exists():
        m = np.zeros((X.shape[0], 37), dtype=bool)
        m[:, BB] = True
        knob.write_pdb(p, X, m, aa)
    return tag, p


def run_mpnn(arm, pdb, tag, temp, ala_bias):
    out = SCRATCH / "out" / arm / tag
    fa = out / "seqs" / f"{tag}.fa"
    if fa.exists():
        return fa
    cmd = [str(REPO / ".venv" / "bin" / "python"), str(MPNN),
           "--pdb_path", str(pdb), "--out_folder", str(out),
           "--model_name", "v_48_020",
           "--num_seq_per_target", "1",      # one draw per backbone
           "--sampling_temp", temp,
           "--seed", "0", "--batch_size", "1", "--suppress_print", "1"]
    if ala_bias is not None:
        bj = SCRATCH / f"bias_{ala_bias}.jsonl"
        if not bj.exists():
            bj.parent.mkdir(parents=True, exist_ok=True)
            bj.write_text(json.dumps({"A": float(ala_bias)}) + "\n")
        cmd += ["--bias_AA_jsonl", str(bj)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO),
                       env=dict(os.environ, OMP_NUM_THREADS="4"))
    if not fa.exists():
        print(f"  !! MPNN failed {arm}/{tag}\n{r.stdout[-400:]}{r.stderr[-400:]}")
        return None
    return fa


def parse_one(fa, L):
    lines = [x for x in fa.read_text().strip().split("\n") if x]
    for hdr, seq in zip(lines[::2], lines[1::2]):
        if "T=" in hdr and len(seq.strip()) == L:
            rec = {p.split("=")[0]: p.split("=")[1]
                   for p in hdr.lstrip(">").split(",") if "=" in p}
            return seq.strip(), float(rec.get("score", "nan"))
    return None, None


def metrics(X, seq):
    cb = my_virtual_cb(X)
    nb = my_burial(cb)
    exposed = nb <= NBR_CUT
    row = dict(exposed_frac=float(exposed.mean()),
               ala_frac=float(np.mean([c == "A" for c in seq])),
               gly_frac=float(np.mean([c == "G" for c in seq])),
               hyd_frac=float(np.mean([c in SETS["S9_project"] for c in seq])))
    for name in ("S9_project", "S8_noALA", "S6_VLIMFW"):
        hyd = np.array([c in SETS[name] for c in seq])
        sz = my_single_linkage(cb, hyd & exposed)
        row[f"lp_{name}"] = sz[0] if sz else 0
        row[f"n_{name}"] = int((hyd & exposed).sum())
    # weighted mass of the largest S9 cluster, and its composition
    hyd = np.array([c in SETS["S9_project"] for c in seq])
    sel = hyd & exposed
    idx = np.flatnonzero(sel)
    if len(idx):
        pts = cb[idx]
        d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
        adj = [set(np.flatnonzero(d[k] <= LINK)) - {k} for k in range(len(idx))]
        unseen, best = set(range(len(idx))), []
        while unseen:
            r0 = unseen.pop()
            comp, q = {r0}, [r0]
            while q:
                u = q.pop()
                for v in adj[u]:
                    if v not in comp:
                        comp.add(v)
                        unseen.discard(v)
                        q.append(v)
            if len(comp) > len(best):
                best = list(comp)
        res = [seq[idx[k]] for k in best]
        row.update(kd_mass=float(sum(KD[c] for c in res)),
                   eis_mass=float(sum(EIS[c] for c in res)),
                   kd_per_res=float(np.mean([KD[c] for c in res])),
                   ala_in_patch=float(np.mean([c == "A" for c in res])))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, required=True)
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    arms = ARMS_E1 if a.exp == 1 else ARMS_E2
    z = np.load(RES / "correction_samples.npz")
    rows = []
    for arm, parent, temp, bias in arms:
        for seed in (0, 1, 2):
            key = BANK[parent][seed]
            X_all, aa_all = z[f"{key}_X"], z[f"{key}_aa"]
            for i in range(min(a.n, len(X_all))):
                X = np.asarray(X_all[i], dtype=np.float64)
                aa = np.asarray(aa_all[i]).astype(int)
                tag, pdb = write_bb(parent, seed, i, X, aa)
                fa = run_mpnn(arm, pdb, tag, temp, bias)
                if fa is None:
                    continue
                seq, score = parse_one(fa, X.shape[0])
                if seq is None:
                    continue
                rows.append(dict(arm=arm, parent=parent, temp=float(temp),
                                 ala_bias=0.0 if bias is None else bias,
                                 seed=seed, index=i, tag=tag, seq=seq,
                                 mpnn_score=score, L=len(seq),
                                 **metrics(X, seq)))
            print(f"  {arm} seed {seed}: {len(rows)} rows", flush=True)
    df = pd.DataFrame(rows)
    out = RES / f"a4_biastemp_e{a.exp}.parquet"
    df.to_parquet(out, index=False)
    print(f"\nwrote {out} ({len(df)})\n")
    report(df, a.exp)


def boot_diff(c, b, B=6000, seed=1):
    rng = np.random.default_rng(seed)
    bs = (rng.choice(c, (B, len(c))).mean(1) - rng.choice(b, (B, len(b))).mean(1))
    return tuple(np.percentile(bs, [2.5, 97.5]))


def report(df, exp):
    print("=" * 108)
    print(f"EXPERIMENT {exp}")
    print("=" * 108)
    print(f"  {'arm':18s} {'n':>3s} {'%ALA':>6s} {'%ALA in patch':>13s} "
          f"{'hyd_frac':>8s} {'patch S9':>9s} {'patch noALA':>11s} "
          f"{'KD mass':>8s} {'KD/res':>7s} {'MPNN score':>10s}")
    for arm, g in df.groupby("arm", sort=False):
        print(f"  {arm:18s} {len(g):3d} {100 * g.ala_frac.mean():6.2f} "
              f"{100 * g.ala_in_patch.mean():13.1f} {g.hyd_frac.mean():8.4f} "
              f"{g.lp_S9_project.mean():9.3f} {g.lp_S8_noALA.mean():11.3f} "
              f"{g.kd_mass.mean():8.2f} {g.kd_per_res.mean():7.2f} "
              f"{g.mpnn_score.mean():10.4f}")
    print("\n  references: unredesigned high-noise parent patch_free 7.667; "
          "B4 (MPNN/B0 T=0.1) 6.833;\n              combination (MPNN/high "
          "T=0.1) 10.367; crystal 11.100 with 22.8% ALA in patch; "
          "crystal %ALA 7.8")

    base = df[df.arm == df.arm.iloc[0]]
    print(f"\n  contrasts against {df.arm.iloc[0]} (bootstrap difference of "
          f"means):")
    for arm, g in df.groupby("arm", sort=False):
        if arm == base.arm.iloc[0]:
            continue
        for k, lab in (("lp_S9_project", "patch_free S9"),
                       ("kd_mass", "KD-weighted mass"),
                       ("ala_frac", "%ALA overall")):
            lo, hi = boot_diff(g[k].values, base[k].values)
            d = g[k].mean() - base[k].mean()
            print(f"    {arm:18s} {lab:18s} {d:+8.3f} [{lo:+7.3f},{hi:+7.3f}] "
                  f"{'EXCLUDES 0' if (lo > 0 or hi < 0) else 'includes 0'}")


if __name__ == "__main__":
    main()
