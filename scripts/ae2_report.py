#!/usr/bin/env python
"""Collect AE2 runs into the comparison tables the pre-registration asks for.

    python scripts/ae2_report.py                      # everything found
    python scripts/ae2_report.py --diagnose eval_m0_local

Reads `results/ae2/*.json` (run summaries), `results/ae2/eval_*.json`
(scored checkpoints) and `results/ae2/eval_*.parquet` (per-residue rows), and
writes `results/ae2/summary.csv` plus the tables printed here.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from laprot.ae2.atoms import RESTYPE_ATOM37_MASK
from laprot.constants import ATOM37, AA_INDEX

OUT = Path("results/ae2")
BACKBONE = {"N", "CA", "C", "O"}

# AE1 on the same held-out proteins, by the same code (PREREG-ae2.md).
AE1 = dict(label="AE1", params=256_178_432, rmsd_A=0.07529,
           chi1_mae_deg=2.1097, seq_recovery=1.0)


def runs() -> pd.DataFrame:
    rows = []
    for p in sorted(OUT.glob("*.json")):
        if p.stem.startswith("eval_") or p.stem in ("summary",):
            continue
        d = json.loads(p.read_text())
        if "arm" not in d:
            continue
        rows.append(dict(
            run=p.stem, tag=d["tag"], arm=d["arm"], seed=d.get("seed", 0),
            params=d["params"], steps=d["steps"], batch=d["batch"],
            crop=d["crop"], token_dim=d["cfg"]["token_dim"],
            layers=f"{d['cfg']['enc_layers']}+{d['cfg']['dec_layers']}",
            train_secs=d["train_secs"],
            residues_seen=d["residues_seen"],
            best_val_loss=round(d["best_val_loss"], 6),
        ))
    return pd.DataFrame(rows)


def evals() -> pd.DataFrame:
    rows = []
    for p in sorted(OUT.glob("eval_*.json")):
        d = json.loads(p.read_text())
        rows.append({k: d.get(k) for k in
                     ("label", "params", "rotated", "n_proteins", "n_residues",
                      "rmsd_A", "res_rmsd_median_A", "seq_recovery",
                      "chi1_mae_deg", "chi2_mae_deg", "phi_mae_deg", "psi_mae_deg")})
    return pd.DataFrame(rows)


def matched_table(r: pd.DataFrame, e: pd.DataFrame) -> pd.DataFrame:
    """S1: paired by (tag, seed), local vs global at identical budget."""
    e = e.set_index("label")
    rows = []
    for (tag, seed), g in r.groupby(["tag", "seed"]):
        arms = {x["arm"]: x for _, x in g.iterrows()}
        if set(arms) != {"local", "global"}:
            continue
        rec = dict(tag=tag, seed=seed, params=arms["local"]["params"],
                   steps=arms["local"]["steps"])
        for a in ("local", "global"):
            lbl = arms[a]["run"]
            rec[f"{a}_secs"] = arms[a]["train_secs"]
            for m in ("rmsd_A", "chi1_mae_deg"):
                rec[f"{a}_{m}"] = e.loc[lbl, m] if lbl in e.index else np.nan
        if np.isfinite(rec.get("local_rmsd_A", np.nan)) and np.isfinite(rec.get("global_rmsd_A", np.nan)):
            rec["rmsd_ratio"] = rec["global_rmsd_A"] / rec["local_rmsd_A"]
            rec["chi1_ratio"] = rec["global_chi1_mae_deg"] / rec["local_chi1_mae_deg"]
        rows.append(rec)
    return pd.DataFrame(rows)


def diagnose(label: str) -> None:
    """Where the remaining error is: backbone vs side chain, by type, by depth."""
    p = OUT / f"eval_{label}.parquet"
    if not p.exists():
        print(f"no per-residue rows at {p}")
        return
    df = pd.read_parquet(p)
    print(f"\n=== where {label}'s error is ===")
    print(f"pooled RMSD {np.sqrt(df['sq_dev'].sum()/df['n_atoms'].sum()):.4f} A "
          f"over {len(df)} residues")

    print("\nby residue size (atoms the type has):")
    df["size"] = pd.cut(df["n_atoms"], [0, 5, 7, 9, 11, 40],
                        labels=["<=5", "6-7", "8-9", "10-11", "12+"])
    t = df.groupby("size", observed=True).apply(
        lambda g: pd.Series(dict(n=len(g),
                                 rmsd_A=np.sqrt(g["sq_dev"].sum()/g["n_atoms"].sum()),
                                 chi1=g["chi1_err"].mean())), include_groups=False)
    print(t.round(4).to_string())

    print("\nworst residue types by pooled RMSD:")
    t = df.groupby("aa3").apply(
        lambda g: pd.Series(dict(n=len(g),
                                 rmsd_A=np.sqrt(g["sq_dev"].sum()/g["n_atoms"].sum()),
                                 chi1=g["chi1_err"].mean())), include_groups=False)
    print(t.sort_values("rmsd_A", ascending=False).head(8).round(4).to_string())

    print("\nchi MAE by index (deg):")
    print({f"chi{k+1}": round(float(df[f'chi{k+1}_err'].mean()), 3)
           for k in range(4) if df[f"chi{k+1}_err"].notna().any()})
    print("backbone MAE (deg): "
          f"phi {df['phi_err'].mean():.3f}  psi {df['psi_err'].mean():.3f}")

    print("\nby pLDDT decile of the input structure:")
    df["pl"] = pd.qcut(df["plddt"], 4, duplicates="drop")
    t = df.groupby("pl", observed=True).apply(
        lambda g: pd.Series(dict(n=len(g),
                                 rmsd_A=np.sqrt(g["sq_dev"].sum()/g["n_atoms"].sum()),
                                 chi1=g["chi1_err"].mean())), include_groups=False)
    print(t.round(4).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diagnose", default=None)
    args = ap.parse_args()

    r, e = runs(), evals()
    if r.empty:
        print("no runs found in results/ae2")
        return

    pd.set_option("display.width", 200)
    print("=== runs ===")
    print(r.sort_values(["tag", "arm", "seed"]).to_string(index=False))

    if not e.empty:
        print("\n=== scored checkpoints (held-out proteins) ===")
        cols = ["label", "params", "rotated", "n_proteins", "rmsd_A",
                "res_rmsd_median_A", "chi1_mae_deg", "seq_recovery"]
        print(e[cols].sort_values("rmsd_A").to_string(index=False))
        print(f"\nAE1 reference: rmsd {AE1['rmsd_A']:.5f} A  "
              f"chi1 {AE1['chi1_mae_deg']:.3f} deg  params {AE1['params']/1e6:.1f}M")

        m = matched_table(r, e)
        if not m.empty and "rmsd_ratio" in m:
            print("\n=== S1: matched budget, local vs global ===")
            print(m.to_string(index=False))
            ok = m["rmsd_ratio"].dropna()
            if len(ok):
                print(f"\nglobal/local RMSD ratio: {ok.mean():.2f}x mean, "
                      f"min {ok.min():.2f}x over {len(ok)} seeds "
                      f"({'S1 MET' if (ok > 1).all() else 'S1 NOT met: a seed reversed'})")

    r.to_csv(OUT / "summary.csv", index=False)
    if args.diagnose:
        diagnose(args.diagnose)


if __name__ == "__main__":
    main()
