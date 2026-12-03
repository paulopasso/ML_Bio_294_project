#!/usr/bin/env python
"""MECHANISM: are LD1's generated latents over-concentrated?

PRE-REGISTERED HYPOTHESIS. Over-idealisation originates in the latent
distribution: LD1's samples occupy a narrower region of the 8-d latent space
than AE1's encodings of real proteins do. Since z determines the side chain,
a contracted latent distribution decodes to idealised, low-variance side
chains -- which would explain A1-A4 of the audit in one stroke.

COUNTER-HYPOTHESES, to be tested not assumed:
  C1 the latent distributions match and over-idealisation arises in DECODING
     (e.g. the decoder maps a faithful latent spread to a narrow structural
     spread). Then latent variance ratios are ~1.
  C2 the contraction is only in the per-residue-type MEANS, i.e. the flow gets
     composition wrong rather than spread. Controlled by conditioning on type.
  C3 the apparent contraction is an artifact of comparing a model's samples to
     encodings of a DIFFERENT protein set. Controlled by also encoding AFDB
     monomers (LD1's training distribution) and by conditioning on type.

PRIMARY METRIC, fixed in advance: the ratio of generalised variance (mean log
eigenvalue of the within-type covariance) between generated and encoded
latents, per residue type, pooled. Secondary: per-dimension sd ratio, and the
nearest-neighbour distance distribution, which detects mode concentration that
leaves gross variance intact.

VALIDITY GATES
  G1 encoded AFDB and encoded crystal latents must agree with each other far
     better than either agrees with generated, or the comparison is measuring
     dataset difference rather than model behaviour.
  G2 the estimator must be insensitive to sample size: variance estimates are
     computed on equal-sized subsamples per type.
  G3 a known-sign control: artificially scaling encoded latents by 0.5 about
     their type mean must register as contraction of the expected size.

    .venv/bin/python scripts/diag_latent_concentration.py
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
from laprot import knob  # noqa: E402
from laprot.constants import AA3, AA_INDEX, ATOM37_INDEX  # noqa: E402
from laprot.encoder import Autoencoder  # noqa: E402
from laprot.features import load_atom37  # noqa: E402

RES = Path("results")
iCA = ATOM37_INDEX["CA"]
MIN_PER_TYPE = 60          # G2: equal-sized subsamples
rng = np.random.default_rng(0)


def gen_var(Z):
    """Mean log eigenvalue of the covariance: log generalised variance / d."""
    if len(Z) < 12:
        return np.nan
    w = np.linalg.eigvalsh(np.cov(Z.T) + 1e-12 * np.eye(Z.shape[1]))
    w = np.clip(w, 1e-12, None)
    return float(np.mean(np.log(w)))


def nn_dist(Z, k=1):
    if len(Z) < k + 2:
        return np.nan
    d = np.linalg.norm(Z[:, None] - Z[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    return float(np.median(np.sort(d, axis=1)[:, k - 1]))


def collect_encoded(ae, paths, limit, min_plddt=None):
    rows = []
    n = 0
    for p in paths:
        if n >= limit:
            break
        try:
            st = load_atom37(p)
        except Exception:
            continue
        L = len(st["resname"])
        if not 40 <= L <= 320:
            continue
        aa = np.array([AA_INDEX.get(r, 20) for r in st["resname"]])
        if (aa >= 20).any():
            continue
        if min_plddt is not None and float(np.mean(st["plddt"])) < min_plddt:
            continue
        X, M = np.nan_to_num(st["coords"]), st["mask"]
        z = ae.encode(X, M, aa, st["resseq"])["mean"]
        for i in range(L):
            rows.append((p.stem, st["resname"][i], *z[i]))
        n += 1
        if n % 25 == 0:
            print(f"    encoded {n}/{limit}", flush=True)
    return pd.DataFrame(rows, columns=["pid", "aa3"]
                        + [f"z{k}" for k in range(8)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proteins", type=int, default=70)
    args = ap.parse_args()
    ae = Autoencoder("checkpoints/AE1_ucond_512.ckpt")
    Z = [f"z{k}" for k in range(8)]

    print("encoding crystals")
    cry = collect_encoded(ae, sorted(Path("data/crystal").glob("*.pdb")),
                          args.proteins)
    cry["arm"] = "encoded_crystal"
    print("encoding AFDB (LD1's training distribution)")
    afd = collect_encoded(ae, sorted(Path("data/structures").glob("*.pdb")),
                          args.proteins, min_plddt=80.0)
    afd["arm"] = "encoded_afdb"

    rows = []
    for s in knob.load_bank(RES / "knob_samples.npz"):
        for i in range(len(s["aa"])):
            rows.append((s["tag"], AA3[int(s["aa"][i])], *s["z"][i]))
    gen = pd.DataFrame(rows, columns=["pid", "aa3"] + Z)
    gen["arm"] = "generated"

    df = pd.concat([cry, afd, gen], ignore_index=True)
    df.to_parquet(RES / "latent_concentration.parquet", index=False)
    print(f"\nwrote results/latent_concentration.parquet: {len(df):,} residues")
    print(df.groupby("arm").size().to_string())

    # G3: a known-sign control -- encoded crystal latents contracted 0.5x
    # about each type mean must read as log(0.25) = -1.386 per dimension
    ctrl = cry.copy()
    for aa, g in cry.groupby("aa3"):
        mu = g[Z].to_numpy().mean(0)
        ctrl.loc[g.index, Z] = mu + 0.5 * (g[Z].to_numpy() - mu)
    ctrl["arm"] = "encoded_crystal_x0.5"
    df = pd.concat([df, ctrl], ignore_index=True)

    arms = ["encoded_crystal", "encoded_afdb", "generated",
            "encoded_crystal_x0.5"]
    types = [a for a in sorted(set(df.aa3))
             if all((df[(df.arm == m) & (df.aa3 == a)].shape[0]
                     >= MIN_PER_TYPE) for m in arms)]
    print(f"\n{len(types)} residue types with >= {MIN_PER_TYPE} residues in "
          f"every arm (gate G2: equal subsamples)")

    print("\n=== within-type latent spread, equal-n subsamples ===")
    print(f"{'arm':22s} {'mean log eigval':>16s} {'median NN dist':>15s}")
    res = {}
    for arm in arms:
        gv, nn = [], []
        for a in types:
            sub = df[(df.arm == arm) & (df.aa3 == a)][Z].to_numpy(float)
            idx = rng.choice(len(sub), MIN_PER_TYPE, replace=False)
            gv.append(gen_var(sub[idx]))
            nn.append(nn_dist(sub[idx]))
        res[arm] = (np.array(gv), np.array(nn))
        print(f"  {arm:20s} {np.nanmean(gv):16.4f} {np.nanmean(nn):15.4f}")

    print("\n=== paired over residue types, vs encoded_crystal ===")
    base = res["encoded_crystal"][0]
    for arm in arms[1:]:
        d = res[arm][0] - base
        d = d[np.isfinite(d)]
        bs = np.array([np.mean(rng.choice(d, len(d), replace=True))
                       for _ in range(4000)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        # mean log eigenvalue difference -> per-dimension sd ratio
        ratio = float(np.exp(d.mean() / 2))
        print(f"  {arm:20s} dlog = {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"
              f"   sd ratio {ratio:.3f}  ({len(d)} types)")
    print("\n  G3 expects encoded_crystal_x0.5 at dlog = "
          f"{8 * np.log(0.25) / 8:+.4f}, sd ratio 0.500")

    print("\n=== per-dimension sd ratio, generated / encoded_crystal ===")
    for k in range(8):
        a = df[df.arm == "generated"].groupby("aa3")[f"z{k}"].std()
        b = df[df.arm == "encoded_crystal"].groupby("aa3")[f"z{k}"].std()
        c = [x for x in types]
        r = float(np.nanmean((a[c] / b[c]).to_numpy()))
        print(f"  z{k}: {r:.3f}")


if __name__ == "__main__":
    main()
