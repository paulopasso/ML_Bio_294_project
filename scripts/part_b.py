#!/usr/bin/env python
"""Part B: can we change a residue's chi1 rotamer by editing its latent?

The edit keeps the alpha-carbon trace fixed (exact: the decoder passes Ca
through) and is applied in the residue's own backbone frame. Directions are
fitted on one set of proteins and applied to a disjoint set.

Controls, all reported side by side:
  * a matched-norm RANDOM direction at every dose,
  * residue identity preservation (the binding constraint -- identity shares
    the same high-precision dimensions as conformation),
  * steric clashes against the rest of the structure,
  * backbone displacement, which should stay near zero.

    python scripts/part_b.py --test-proteins 60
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

from laprot import figures
from laprot.canonical import backbone_frame
from laprot.constants import AA_INDEX
from laprot.encoder import Autoencoder
from laprot.features import chi_angles, load_atom37, rotamer_state
from laprot.steering import backbone_shift, clash_count, state_direction

CAN = [f"can{k}" for k in range(8)]
DOSES = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0])


def fit_directions(train: pd.DataFrame, min_per_state: int = 40) -> dict:
    """Per residue type, a unit direction for each rotamer transition."""
    out = {}
    for aa, g in train.groupby("aa3"):
        Z, st = g[CAN].to_numpy(float), g.rotamer.to_numpy()
        for src, dst in (("m", "t"), ("t", "m"), ("m", "p"), ("p", "m")):
            if (st == src).sum() < min_per_state or (st == dst).sum() < min_per_state:
                continue
            d, sd = state_direction(Z, st, src, dst)
            if d is not None and sd > 0:
                out[(aa, src, dst)] = (d, sd)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures", type=Path, default=Path("data/structures"))
    ap.add_argument("--ckpt", type=Path, default=Path("checkpoints/AE1_ucond_512.ckpt"))
    ap.add_argument("--train", type=Path, default=Path("results/canonicalised.parquet"))
    ap.add_argument("--figures", type=Path, default=Path("figures"))
    ap.add_argument("--skip", type=int, default=160, help="structures used for fitting")
    ap.add_argument("--test-proteins", type=int, default=60)
    ap.add_argument("--per-protein", type=int, default=6)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    train = pd.read_parquet(args.train)
    dirs = fit_directions(train)
    print(f"fitted {len(dirs)} directions on {train.pid.nunique()} proteins: "
          + ", ".join(f"{a}:{s}->{d}" for (a, s, d) in dirs))

    ae = Autoencoder(str(args.ckpt))
    paths = sorted(args.structures.glob("*.pdb"))[args.skip: args.skip + args.test_proteins]
    train_pids = set(train.pid)
    rng = np.random.default_rng(0)
    rows = []

    for n, path in enumerate(paths, 1):
        if path.stem in train_pids:
            continue
        st = load_atom37(path)
        if not 40 <= len(st["resname"]) <= 320:
            continue
        aa = np.array([AA_INDEX[r] for r in st["resname"]])
        X, M = np.nan_to_num(st["coords"]), st["mask"]
        chi0 = chi_angles(X, M, st["resname"])
        rot0 = rotamer_state(chi0[:, 0])

        cand = [i for i in range(len(aa))
                if M[i, :3].all() and st["plddt"][i] >= 70
                and any((st["resname"][i], rot0[i], d) in dirs for d in "mtp")]
        if not cand:
            continue
        for i in rng.permutation(cand)[: args.per_protein]:
            aa3, src = st["resname"][i], rot0[i]
            targets = [k for k in dirs if k[0] == aa3 and k[1] == src]
            R = backbone_frame(X[i, 0], X[i, 1], X[i, 2])
            Xc = (X - X[i, 1]) @ R.T
            z = ae.encode(Xc, M, aa, st["resseq"])["mean"]
            ca_nm = Xc[:, 1, :] * 0.1
            ca_nm = ca_nm - ca_nm.mean(0)

            for key in targets:
                d, sd = dirs[key]
                rnd = rng.normal(size=8)
                rnd /= np.linalg.norm(rnd)
                for arm, vec in (("direction", d), ("random", rnd)):
                    Zb = np.repeat(z[None], len(DOSES), axis=0)
                    Zb[:, i, :] += DOSES[:, None] * sd * vec
                    dec = ae.decode(Zb, ca_nm)
                    for t, dose in enumerate(DOSES):
                        c = dec["coords_ang"][t]
                        am = dec["atom_mask"][t]
                        chi_new = chi_angles(c, am, st["resname"])[i, 0]
                        rows.append(dict(
                            pid=path.stem, resi=int(i), aa3=aa3,
                            transition=f"{key[1]}->{key[2]}", arm=arm, dose=float(dose),
                            chi1_true=chi0[i, 0], chi1_new=chi_new,
                            new_state=rotamer_state(np.array([chi_new]))[0],
                            target=key[2],
                            identity_ok=bool(dec["aatype"][t][i] == aa[i]),
                            clashes=clash_count(c, am, i),
                            bb_shift=backbone_shift(dec["coords_ang"][0], c, i),
                        ))
        if n % 10 == 0:
            print(f"  {n}/{len(paths)} proteins, {len(rows)} measurements", flush=True)

    df = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out / "steering.parquet", index=False)
    n_res = df.groupby(['pid', 'resi']).ngroups
    print(f"\n{n_res} residues from {df.pid.nunique()} held-out proteins\n")

    summ = (df.assign(hit=df.new_state == df.target, clash=df.clashes > 0)
              .groupby(["aa3", "transition", "arm", "dose"])
              .agg(n=("hit", "size"), reached_target=("hit", "mean"),
                   identity_kept=("identity_ok", "mean"),
                   any_clash=("clash", "mean"), bb_shift=("bb_shift", "mean"))
              .reset_index())
    summ.to_csv(args.out / "steering_summary.csv", index=False)

    print("=== pooled over residue types ===")
    pooled = (df.assign(hit=df.new_state == df.target, clash=df.clashes > 0)
                .groupby(["arm", "dose"])
                .agg(n=("hit", "size"), reached_target=("hit", "mean"),
                     identity_kept=("identity_ok", "mean"),
                     any_clash=("clash", "mean"), bb_shift=("bb_shift", "mean"))
                .reset_index())
    print(pooled.round(3).to_string(index=False))
    args.figures.mkdir(parents=True, exist_ok=True)
    print("\nwrote " + str(figures.steering_curves(
        pooled, args.figures / "steering_dose_response.png",
        "Steering chi1 in the latent, against a matched-norm random control")))
    print("\n=== per residue type and transition ===")
    print(summ.round(3).to_string(index=False))
    print("\n'reached_target' at dose 0 is the baseline: residues already in the")
    print("target state by reconstruction error. Compare 'direction' to 'random'")
    print("at equal dose -- that is the controlled effect.")


if __name__ == "__main__":
    main()
