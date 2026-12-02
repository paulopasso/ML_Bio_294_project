#!/usr/bin/env python
"""Does removing the arbitrary global frame make the latent linearly readable?

Compares a LINEAR probe on raw z against the same probe on z read in each
residue's own backbone frame.

PROVENANCE, because this one bit us. `--proteins N` takes the first N entries
of `sorted(data/structures/*.pdb)`, and that directory GREW between runs: the
published results/canonicalised.parquet holds 375 proteins scattered across
indices 1-1078 of today's 4,217-file listing, because it was produced when the
directory held about 1,079 files. `--proteins 420` against the current
directory selects a different set entirely, so the command in the README could
not reproduce the artifact. Two things fix that:

  --pids results/canonicalised.parquet   reproduce an exact protein set
  --reuse                                recompute the TABLE from the stored
                                         latents, no encoder, no GPU

A manifest of the proteins actually used is written beside the parquet on
every run, so a future artifact can always be traced back.

Also note the population: this script's own filters are length 40-320 and
per-residue pLDDT >= 70, applied to whatever is in data/structures. That is
NOT the project's standard population -- 177 of the 375 proteins here are
absent from data/residues.parquet, which keeps only structures with MEAN
pLDDT >= 80. So the baselines in this table belong to this table, and section
3b must not borrow them for a probe scored on other rows.

    python scripts/canonicalise.py --pids results/canonicalised.parquet
    python scripts/canonicalise.py --reuse          # table only
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from laprot.canonical import canonical_latents
from laprot.circular import (angle_error, best_constant_mae, circ_mean,
                             from_sincos, to_sincos)
from laprot.constants import AA_INDEX, ROTAMER_RESIDUES
from laprot.encoder import Autoencoder
from laprot.features import chi_angles, load_atom37, rotamer_state

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

RAW = [f"raw{k}" for k in range(8)]
CAN = [f"can{k}" for k in range(8)]


def collect(ae, paths, per_protein, min_plddt, rng) -> pd.DataFrame:
    rows = []
    for n, path in enumerate(paths, 1):
        st = load_atom37(path)
        if not 40 <= len(st["resname"]) <= 320:
            continue
        aa = np.array([AA_INDEX[r] for r in st["resname"]])
        X, M = np.nan_to_num(st["coords"]), st["mask"]
        chi = chi_angles(X, M, st["resname"])
        z_raw = ae.encode(X, M, aa, st["resseq"])["mean"]

        ok = np.flatnonzero(np.isin(st["resname"], ROTAMER_RESIDUES)
                            & ~np.isnan(chi[:, 0]) & M[:, :3].all(1)
                            & (st["plddt"] >= min_plddt))
        if not len(ok):
            continue
        pick = rng.choice(ok, size=min(per_protein, len(ok)), replace=False)
        z_can = canonical_latents(ae, X, M, aa, st["resseq"], pick)
        for j, i in enumerate(pick):
            rows.append(dict(pid=path.stem, aa3=st["resname"][i], chi1=chi[i, 0],
                             **{f"raw{k}": z_raw[i, k] for k in range(8)},
                             **{f"can{k}": z_can[j, k] for k in range(8)}))
        if n % 20 == 0:
            print(f"  {n}/{len(paths)} proteins, {len(rows)} residues", flush=True)
    df = pd.DataFrame(rows).dropna()
    df["rotamer"] = rotamer_state(df.chi1.to_numpy())
    return df


def probe(df, cols, target, kind):
    X, groups = df[cols].to_numpy(float), df.pid.to_numpy()
    folds = list(GroupKFold(n_splits=5).split(X, None, groups))
    if kind == "class":
        y = df[target].to_numpy()
        pred = np.empty_like(y)
        for tr, te in folds:
            s = StandardScaler().fit(X[tr])
            pred[te] = LogisticRegression(max_iter=3000, class_weight="balanced").fit(
                s.transform(X[tr]), y[tr]).predict(s.transform(X[te]))
        return float((pred == y).mean())
    ang = df[target].to_numpy(float)
    Y, pred = to_sincos(ang), np.zeros((len(df), 2))
    for tr, te in folds:
        s = StandardScaler().fit(X[tr])
        pred[te] = Ridge(1.0).fit(s.transform(X[tr]), Y[tr]).predict(s.transform(X[te]))
    return float(np.abs(angle_error(from_sincos(pred), ang)).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures", type=Path, default=Path("data/structures"))
    ap.add_argument("--ckpt", type=Path, default=Path("checkpoints/AE1_ucond_512.ckpt"))
    ap.add_argument("--proteins", type=int, default=120)
    ap.add_argument("--per-protein", type=int, default=16)
    ap.add_argument("--min-plddt", type=float, default=70.0)
    ap.add_argument("--pids", type=Path, default=None,
                    help="a .parquet/.csv with a pid column: use exactly those "
                         "structures instead of the first --proteins of the "
                         "directory listing. The listing changes when new "
                         "structures are downloaded, so this is what makes a "
                         "result reproducible.")
    ap.add_argument("--reuse", action="store_true",
                    help="recompute the table from the stored latents in "
                         "canonicalised.parquet; no encoder, no GPU")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.reuse:
        df = pd.read_parquet(args.out / "canonicalised.parquet")
        print(f"reusing {args.out / 'canonicalised.parquet'}")
    else:
        paths = sorted(args.structures.glob("*.pdb"))
        if args.pids is not None:
            src = (pd.read_parquet(args.pids, columns=["pid"]) if
                   args.pids.suffix == ".parquet" else pd.read_csv(args.pids))
            want = set(src.pid)
            paths = [q for q in paths if q.stem in want]
            if len(paths) != len(want):
                print(f"WARNING: {len(want) - len(paths)} of {len(want)} pids "
                      f"are not in {args.structures}")
            print(f"{len(paths)} structures named by {args.pids}")
        else:
            paths = paths[: args.proteins]
        ae = Autoencoder(str(args.ckpt))
        df = collect(ae, paths, args.per_protein, args.min_plddt,
                     np.random.default_rng(0))
        df.to_parquet(args.out / "canonicalised.parquet", index=False)

    # the manifest is the point: whatever selected these proteins, the set
    # itself is now recorded and --pids can reproduce it.
    man = df.groupby("pid").size().rename("n_residues").reset_index()
    man.to_csv(args.out / "canonicalised_manifest.csv", index=False)
    print(f"\n{len(df)} residues from {df.pid.nunique()} proteins\n")

    res = []
    for name, cols in [("z, global frame", RAW),
                       ("z, local-frame canonicalised", CAN),
                       ("both", RAW + CAN)]:
        res.append(dict(features=name, n_features=len(cols),
                        rotamer_acc=probe(df, cols, "rotamer", "class"),
                        chi1_mae=probe(df, cols, "chi1", "angle")))
    # The trivial predictors, on THESE rows. Two of them, because the circular
    # mean minimises squared chordal error rather than MAE and is therefore the
    # looser bar -- see laprot.circular.best_constant_mae.
    maj = float(df.rotamer.value_counts(normalize=True).iloc[0])
    cm = float(circ_mean(df.chi1.to_numpy(float)))
    base = float(np.abs(angle_error(cm, df.chi1.to_numpy(float))).mean())
    best_deg, best = best_constant_mae(df.chi1.to_numpy(float))
    res.append(dict(features="majority / global circular mean", n_features=0,
                    rotamer_acc=maj, chi1_mae=base, constant_deg=cm))
    res.append(dict(features="majority / BEST constant (MAE-optimal)",
                    n_features=0, rotamer_acc=maj, chi1_mae=best,
                    constant_deg=best_deg))
    tab = pd.DataFrame(res)
    print(tab.round(4).to_string(index=False))
    tab.to_csv(args.out / "canonicalisation.csv", index=False)
    print("\nAll rows are LINEAR probes. If canonicalisation beats the raw latent,")
    print("the nonlinearity measured elsewhere was the arbitrary frame, not the code.")


if __name__ == "__main__":
    main()
