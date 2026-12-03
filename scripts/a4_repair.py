#!/usr/bin/env python
"""AGENT 4: the revived selective-repair arm.

Protect the exposed HYD6 residues on high-noise backbones, redesign everything
else with full ProteinMPNN. Pre-registered in AGENT-4-redesign.md section 13,
including R1: HYD6 retention is 100% BY CONSTRUCTION (the selected set becomes
a superset of the protected set and single-linkage largest-cluster is monotone
under superset), so HYD6 >= the parent's value is a CORRECTNESS CHECK, not
evidence of merit. The question is what protection COSTS.

Three protection schemes at MATCHED COUNTS, which decompose the effect:

  rep_hyd6  protect the exposed HYD6 residues            <- the method
  rep_rexp  protect the same NUMBER of random EXPOSED positions
  rep_rand  protect the same NUMBER of uniformly random positions

rep_rexp is the tighter control: it matches count AND exposure, so the
rep_hyd6-vs-rep_rexp contrast isolates "these are the HYD6 residues" from
"these are exposed residues". rep_rand matches count only.

Verification, which the brief asks for and this project has never done:
every protected position is checked residue-by-residue against the parent
sequence. A fixed-position argument that silently failed would make the arm
meaningless, so this is an assertion, not a flag.

    .venv/bin/python scripts/a4_repair.py --n 10          # pilot, seed 0
    .venv/bin/python scripts/a4_repair.py --all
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

# own metric implementations (from task 1); a5_sap only for FASPR packing,
# which is not the independence-critical part (see section 7 disclosure)
from a4_strictset import (SETS, KD, NBR_CUT, LINK, my_burial,
                          my_single_linkage, my_virtual_cb)
import a5_b4 as A5B4                                           # noqa: E402
import a5_sap as SAP                                            # noqa: E402
from laprot import knob                                         # noqa: E402
from laprot.constants import AA3, ATOM37_INDEX, THREE_TO_ONE    # noqa: E402
from laprot.encoder import _add_paths                           # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc                 # noqa: E402

REPO = HERE.parent
RES = REPO / "results"
SCRATCH = Path(
    "/private/tmp/claude-501/-Users-paulruiz-Documents-ML-Bio-294-project/"
    "09167c41-c4bd-452e-b62b-c40a175bbad5/scratchpad/a4rep")
MPNN = REPO / "vendor" / "proteinmpnn" / "repo" / "protein_mpnn_run.py"
BB = [ATOM37_INDEX[a] for a in ("N", "CA", "C", "O")]
KEYS = {0: "noise_global_1.0", 1: "noise_global_1.0_s1",
        2: "noise_global_1.0_s2"}
HYD6 = SETS["S6_VLIMFW"]
SCHEMES = ("rep_hyd6", "rep_rexp", "rep_rand", "rep_full")


def protected_positions(scheme, seq, exposed, rng):
    """0-indexed positions to FIX. Counts are matched across schemes."""
    hyd6 = np.array([c in HYD6 for c in seq])
    target = np.flatnonzero(hyd6 & exposed)
    m = len(target)
    if scheme == "rep_hyd6":
        return target
    if scheme == "rep_full":
        return np.array([], dtype=int)
    if scheme == "rep_rexp":
        pool = np.flatnonzero(exposed)
    else:
        pool = np.arange(len(seq))
    return rng.choice(pool, size=min(m, len(pool)), replace=False)


def run_mpnn(tag, pdb, fixed0, outdir):
    """MPNN with the given 0-indexed positions FIXED (MPNN wants 1-indexed)."""
    # MPNN names its output after the PDB stem, NOT the out_folder, so the
    # filename is the backbone's name even though the folder is the arm's tag.
    fa = outdir / tag / "seqs" / f"{pdb.stem}.fa"
    if fa.exists():
        return fa
    cmd = [str(REPO / ".venv" / "bin" / "python"), str(MPNN),
           "--pdb_path", str(pdb), "--out_folder", str(outdir / tag),
           "--model_name", "v_48_020", "--num_seq_per_target", "1",
           "--sampling_temp", "0.1", "--seed", "0", "--batch_size", "1",
           "--suppress_print", "1"]
    if len(fixed0):
        fj = outdir / tag / "fixed.jsonl"
        fj.parent.mkdir(parents=True, exist_ok=True)
        fj.write_text(json.dumps(
            {pdb.stem: {"A": [int(i) + 1 for i in sorted(fixed0)]}}) + "\n")
        cmd += ["--fixed_positions_jsonl", str(fj)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO),
                       env=dict(os.environ, OMP_NUM_THREADS="4"))
    if not fa.exists():
        print(f"  !! MPNN failed {tag}\n{r.stdout[-400:]}{r.stderr[-400:]}")
        return None
    return fa


def parse_one(fa, L):
    lines = [x for x in fa.read_text().strip().split("\n") if x]
    for hdr, seq in zip(lines[::2], lines[1::2]):
        if "T=" in hdr and len(seq.strip()) == L:
            return seq.strip()
    return None


def hyd_metrics(X, seq):
    cb = my_virtual_cb(X)
    nb = my_burial(cb)
    exposed = nb <= NBR_CUT
    out = dict(hyd_frac=float(np.mean([c in SETS["S9_project"] for c in seq])),
               ala_frac=float(np.mean([c == "A" for c in seq])))
    for name in ("S9_project", "S6_VLIMFW"):
        hyd = np.array([c in SETS[name] for c in seq])
        sz = my_single_linkage(cb, hyd & exposed)
        out[f"lp_{name}"] = sz[0] if sz else 0
        out[f"n_{name}"] = int((hyd & exposed).sum())
    return out, exposed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seeds", type=str, default="0")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--nrand", type=int, default=3,
                    help="random-control replicates per protein")
    a = ap.parse_args()
    seeds = [0, 1, 2] if a.all else [int(x) for x in a.seeds.split(",")]

    z = np.load(RES / "correction_samples.npz")
    sapref = SAP.load_ref()
    geom = np.load(RES / "sidechain_geometry.npy", allow_pickle=True).item()
    din = SCRATCH / "in"
    din.mkdir(parents=True, exist_ok=True)
    rows = []
    n_checked = n_violations = 0

    for seed in seeds:
        X_all, aa_all = z[f"{KEYS[seed]}_X"], z[f"{KEYS[seed]}_aa"]
        for i in range(min(a.n, len(X_all))):
            X = np.asarray(X_all[i], dtype=np.float64)
            aa0 = np.asarray(aa_all[i]).astype(int)
            pseq = "".join(rc.restypes[int(x)] if x < 20 else "X" for x in aa0)
            base = f"hi_s{seed}_{i:02d}"
            pdb = din / f"{base}.pdb"
            if not pdb.exists():
                m = np.zeros((X.shape[0], 37), dtype=bool)
                m[:, BB] = True
                knob.write_pdb(pdb, X, m, aa0)
            pm, exposed = hyd_metrics(X, pseq)

            for scheme in SCHEMES:
                reps = (a.nrand if scheme in ("rep_rexp", "rep_rand") else 1)
                for rep in range(reps):
                    rng = np.random.default_rng(
                        99_000 + 1000 * seed + 10 * i + rep)
                    fixed = protected_positions(scheme, pseq, exposed, rng)
                    tag = f"{scheme}_{base}_r{rep}"
                    fa = run_mpnn(tag, pdb, fixed, SCRATCH / "out")
                    if fa is None:
                        continue
                    seq = parse_one(fa, X.shape[0])
                    if seq is None:
                        continue
                    # ---- VERIFICATION: every protected position, one by one
                    viol = [int(p) for p in fixed if seq[p] != pseq[p]]
                    n_checked += len(fixed)
                    n_violations += len(viol)
                    assert not viol, (
                        f"{tag}: MPNN CHANGED {len(viol)} of {len(fixed)} "
                        f"protected positions, e.g. {viol[:5]}")
                    mm, _ = hyd_metrics(X, seq)
                    row = dict(arm=scheme, seed=seed, index=i, rep=rep,
                               tag=tag, L=len(seq), seq=seq,
                               n_protected=int(len(fixed)),
                               frac_protected=len(fixed) / len(seq),
                               identity_to_parent=float(np.mean(
                                   [x == y for x, y in zip(seq, pseq)])),
                               parent_lp_S6=pm["lp_S6_VLIMFW"],
                               parent_lp_S9=pm["lp_S9_project"], **mm)
                    # physics on FASPR-packed coordinates
                    am0 = np.zeros((X.shape[0], 37), dtype=bool)
                    am0[:, BB] = True
                    Y, My, aay = SAP.faspr_with_seq(X, am0, aa0, seq,
                                                    f"a4rep_{tag}")
                    if Y is not None:
                        got = "".join(THREE_TO_ONE[AA3[int(x)]] for x in aay)
                        assert got == seq, f"{tag}: packed sequence mismatch"
                        row.update(A5B4.gates(Y, My, aay))
                        import audit_structural as AUD
                        dd = AUD.analyse(Y, My, aay, f"a4rep_{tag}", geom)
                        row.update(hb_per_res=float(dd.n_hbond.mean()),
                                   sb_per_res=float(dd.n_saltbridge.mean()),
                                   unsat_per_res=float(
                                       dd.n_unsat_buried.mean()))
                        row.update({k: v for k, v in SAP.summarise(
                            Y, My, aay, sapref, f"a4rep_{tag}", (10.0,)
                        ).items() if k.startswith("sap_")})
                    rows.append(row)
            print(f"  {base}: {len(rows)} rows", flush=True)

    df = pd.DataFrame(rows)
    df.to_parquet(RES / "a4_repair.parquet", index=False)
    print(f"\nwrote results/a4_repair.parquet ({len(df)})")
    print(f"\nVERIFICATION: {n_checked} protected positions checked "
          f"residue-by-residue, {n_violations} violations. "
          f"{'PASS' if n_violations == 0 else 'FAIL'}\n")
    report(df)


def boot(v, B=6000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return (np.nan, np.nan)
    return tuple(np.percentile(rng.choice(v, (B, len(v))).mean(1), [2.5, 97.5]))


def report(df):
    per = df.groupby(["arm", "seed", "index"]).mean(
        numeric_only=True).reset_index()
    print("=" * 104)
    print("SELECTIVE REPAIR: protection schemes at MATCHED COUNTS")
    print("=" * 104)
    cols = ["n_protected", "identity_to_parent", "lp_S6_VLIMFW",
            "lp_S9_project", "ala_frac", "hyd_frac", "clash", "clash30",
            "hb_per_res", "sap_max"]
    cols = [c for c in cols if c in per.columns]
    print(per.groupby("arm", sort=False)[cols].mean().round(4).to_string())
    pv = per[per.arm == "rep_full"]
    parent6 = per.parent_lp_S6.mean() if "parent_lp_S6" in per else np.nan
    print(f"\n  parent (LD1 high-noise) HYD6 = {parent6:.3f}; "
          f"natural HYD6 mean 5.850 [4.667,7.217], median 4.0")

    print("\n--- R1 CORRECTNESS CHECK ---")
    print("  The deduction (superset monotonicity) applies ONLY to rep_hyd6,")
    print("  whose protected set IS the parent's selected set. For the random")
    print("  schemes HYD6 may legitimately fall below the parent.")
    for arm, g in per.groupby("arm", sort=False):
        if arm == "rep_full":
            continue
        below = int((g.lp_S6_VLIMFW < g.parent_lp_S6).sum())
        if arm == "rep_hyd6":
            verdict = "(as deduced: none)" if not below else "<<< BUG, MPNN ignored fixed positions"
        else:
            verdict = "(deduction does not apply)"
        print(f"  {arm:10s} HYD6 {g.lp_S6_VLIMFW.mean():6.3f} vs parent "
              f"{g.parent_lp_S6.mean():6.3f}; proteins BELOW parent: "
              f"{below}/{len(g)} {verdict}")

    print("\n--- COST of protection, vs rep_full (unprotected MPNN) ---")
    for arm, g in per.groupby("arm", sort=False):
        if arm == "rep_full":
            continue
        for k in ("lp_S6_VLIMFW", "clash", "hb_per_res", "sap_max"):
            if k not in g.columns:
                continue
            d = g[k].mean() - pv[k].mean()
            lo, hi = boot((g[k].values[:, None]
                           - pv[k].values[None, :]).ravel())
            print(f"  {arm:10s} {k:16s} {g[k].mean():8.4f} "
                  f"diff {d:+8.4f} [{lo:+.4f},{hi:+.4f}] "
                  f"{'EXCL 0' if (lo > 0 or hi < 0) else 'incl 0'}")

    print("\n--- R3: does it matter WHICH positions? hyd6 vs matched controls ---")
    h = per[per.arm == "rep_hyd6"]
    for ctl in ("rep_rexp", "rep_rand"):
        c = per[per.arm == ctl]
        if not len(c):
            continue
        for k in ("lp_S6_VLIMFW", "clash", "identity_to_parent"):
            if k not in h.columns:
                continue
            d = h[k].mean() - c[k].mean()
            lo, hi = boot((h[k].values[:, None] - c[k].values[None, :]).ravel())
            print(f"  hyd6 - {ctl:9s} {k:18s} {d:+8.4f} [{lo:+.4f},{hi:+.4f}] "
                  f"{'EXCL 0' if (lo > 0 or hi < 0) else 'incl 0'}")


if __name__ == "__main__":
    main()
