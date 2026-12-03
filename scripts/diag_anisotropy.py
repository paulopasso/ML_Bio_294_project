"""DIAGNOSTIC 2: can decoder anisotropy be exploited to cut integration cost?

The premise is that ~92% of atomic movement lives in 3 of 8 latent
directions, so the other 5 could be integrated coarsely, or stopped early,
for free.

Hypothesis      : the low-eigenvalue directions of J^T J are structurally
                  inert, so error there is harmless.
Counter-hypothesis (the one that kills the idea): those directions are
                  geometrically quiet but carry AMINO-ACID IDENTITY. A latent
                  error that moves no atom but changes the residue type is
                  not harmless at all -- it changes the sequence, and the
                  atom-movement metric is blind to it because the decoder's
                  atom mask is indexed by the argmax.
Validity gate   : report identity-flip rate per direction at MATCHED latent
                  step size. If the quiet directions flip identity at a rate
                  comparable to the loud ones, the anisotropy cannot justify
                  coarse integration and the direction is abandoned.

    .venv/bin/python scripts/diag_anisotropy.py --residues 60
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from laprot import knob  # noqa: E402
from laprot.encoder import Autoencoder  # noqa: E402
from laprot.jacobian import latent_jacobian, pullback_metric  # noqa: E402

RES = Path("results")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--residues", type=int, default=60)
    ap.add_argument("--per-sample", type=int, default=3)
    ap.add_argument("--deltas", type=float, nargs="+", default=[1.0, 2.0])
    args = ap.parse_args()

    ae = Autoencoder("checkpoints/AE1_ucond_512.ckpt")
    bank = knob.load_bank(RES / "knob_samples.npz")
    zall = np.concatenate([s["z"] for s in bank], 0)
    sd = zall.std(0).mean()          # one global scale, so every direction
    print(f"global latent sd = {sd:.3f} (matched step size for all directions)")

    rng = np.random.default_rng(0)
    rows, n_done = [], 0
    for s in bank:
        if n_done >= args.residues:
            break
        z, ca, aa, m = s["z"], s["ca"], s["aa"], s["M"]
        L = len(aa)
        ca_nm = ca - ca.mean(0)
        base = ae.decode(z, ca_nm)
        for i in rng.permutation(L)[:args.per_sample]:
            if n_done >= args.residues:
                break
            i = int(i)
            if not m[i]:
                continue
            J = latent_jacobian(ae, z, ca_nm, i)
            M = pullback_metric(J, i, base["atom_mask"])   # 8x8 J^T J
            w, V = np.linalg.eigh(M)                 # ascending eigenvalues
            order = np.argsort(w)[::-1]              # loudest first
            w, V = w[order], V[:, order]
            tot = w.sum() + 1e-12
            for delta in args.deltas:
                Z = np.repeat(z[None], 8, axis=0)
                for k in range(8):
                    Z[k, i] += delta * sd * V[:, k]
                dec = ae.decode(Z, ca_nm)
                for k in range(8):
                    am0 = base["atom_mask"][i]
                    am1 = dec["atom_mask"][k][i]
                    both = am0 & am1
                    disp = (np.linalg.norm(
                        dec["coords_ang"][k][i][both] - base["coords_ang"][i][both],
                        axis=-1).mean() if both.any() else np.nan)
                    rows.append(dict(
                        sample=s["tag"], resi=i, rank=k, delta=delta,
                        eig_frac=float(w[k] / tot),
                        cum_frac=float(w[:k + 1].sum() / tot),
                        atom_disp=float(disp),
                        identity_flip=bool(dec["aatype"][k][i]
                                           != base["aatype"][i])))
            n_done += 1
            if n_done % 10 == 0:
                print(f"  {n_done}/{args.residues} residues", flush=True)

    df = pd.DataFrame(rows)
    df.to_parquet(RES / "diag_anisotropy.parquet", index=False)
    print(f"\nwrote results/diag_anisotropy.parquet: {len(df)} rows, "
          f"{df.groupby(['sample','resi']).ngroups} residues\n")
    g = df.groupby("rank").agg(
        eig_frac=("eig_frac", "mean"), cum_frac=("cum_frac", "mean"),
        atom_disp=("atom_disp", "mean"),
        identity_flip=("identity_flip", "mean"), n=("rank", "size"))
    print("per J^T J eigendirection, loudest (rank 0) to quietest (rank 7):")
    print(g.to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
