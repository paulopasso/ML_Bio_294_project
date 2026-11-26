#!/usr/bin/env python
"""Does removing the arbitrary global frame make the latent linearly readable?

Compares a LINEAR probe on raw z against the same probe on z read in each
residue's own backbone frame.

    python scripts/canonicalise.py --proteins 120 --per-protein 16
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
from laprot.circular import angle_error, from_sincos, to_sincos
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
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ae = Autoencoder(str(args.ckpt))
    paths = sorted(args.structures.glob("*.pdb"))[: args.proteins]
    df = collect(ae, paths, args.per_protein, args.min_plddt,
                 np.random.default_rng(0))
    df.to_parquet(args.out / "canonicalised.parquet", index=False)
    print(f"\n{len(df)} residues from {df.pid.nunique()} proteins\n")

    res = []
    for name, cols in [("z, global frame", RAW),
                       ("z, local-frame canonicalised", CAN),
                       ("both", RAW + CAN)]:
        res.append(dict(features=name, n_features=len(cols),
                        rotamer_acc=probe(df, cols, "rotamer", "class"),
                        chi1_mae=probe(df, cols, "chi1", "angle")))
    maj = df.rotamer.value_counts(normalize=True).iloc[0]
    base = float(np.abs(angle_error(
        from_sincos(to_sincos(df.chi1).mean(0)), df.chi1)).mean())
    res.append(dict(features="majority / global circular mean", n_features=0,
                    rotamer_acc=maj, chi1_mae=base))
    tab = pd.DataFrame(res)
    print(tab.round(4).to_string(index=False))
    tab.to_csv(args.out / "canonicalisation.csv", index=False)
    print("\nAll rows are LINEAR probes. If canonicalisation beats the raw latent,")
    print("the nonlinearity measured elsewhere was the arbitrary frame, not the code.")


if __name__ == "__main__":
    main()
