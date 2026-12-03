"""Does the round-trip correction z' = z + a(E(D(z)) - z) fix real defects?

This is the one experiment that joins directions 1 and 3: the correction comes
from direction 1, the metric it must improve comes from direction 3.

The metric is deliberately NOT latent consistency. Making z more
self-consistent is trivially achievable and proves nothing -- the literature
already has a case where a corrector improves generation while INCREASING
reconstruction error. So success is defined only on independent structural
quantities:

    near-clash rate between spatial neighbours, stratum-weighted by CB-CB
    distance and pair composition, against the crystal baseline of 0.0225
    (generated starts at +0.0164 [+0.0136, +0.0193]).

Validity gates, all pre-registered:
  G1 the correction must not buy its gain by changing the SEQUENCE: identity
     retention is reported and a run that mangles identity does not count.
  G2 it must not buy its gain by moving the BACKBONE: Ca is passed through
     unchanged by construction, and N/CA/C displacement is reported.
  G3 a matched-norm RANDOM displacement must not achieve the same, or the
     effect is about perturbation size rather than direction.
  G4 the sign must matter: a = -0.5 should be worse, not better.
  G5 improvement must hold per-protein (paired), not only in the pooled mean.

    .venv/bin/python scripts/exp_correction.py --alphas 0 0.25 0.5 1.0 -0.5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from laprot import knob  # noqa: E402
from laprot.constants import ATOM37_INDEX  # noqa: E402
from laprot.encoder import Autoencoder  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diag_packing2 import pairs  # noqa: E402

RES = Path("results")
iN, iCA, iC = (ATOM37_INDEX[a] for a in ("N", "CA", "C"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", type=float, nargs="+",
                    default=[0.0, 0.25, 0.5, 1.0, -0.5])
    ap.add_argument("--near", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ae = Autoencoder("checkpoints/AE1_ucond_512.ckpt")
    bank = knob.load_bank(RES / "knob_samples.npz")
    rng = np.random.default_rng(args.seed)
    from openfold.np import residue_constants as rc

    rows = []
    for n, s in enumerate(bank, 1):
        z, ca, X0, aa0 = s["z"], s["ca"], s["X"], s["aa"]
        L = len(aa0)
        ca_nm = ca - ca.mean(0)
        am0 = rc.restype_atom37_mask[np.clip(aa0, 0, 20)].astype(bool)

        # the correction direction, from one encode of the decoded structure
        z2 = ae.encode(X0, am0, aa0, np.arange(L))["mean"]
        d = z2 - z
        # G3: a random displacement of the SAME per-residue norm
        g = rng.normal(size=d.shape)
        g *= (np.linalg.norm(d, axis=1, keepdims=True)
              / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12))

        for kind, vec in (("correction", d), ("random", g)):
            Z = np.stack([z + a * vec for a in args.alphas])
            dec = ae.decode(Z, ca_nm)
            for k, a in enumerate(args.alphas):
                Xk = dec["coords_ang"][k]
                amk = dec["atom_mask"][k]
                aak = dec["aatype"][k]
                pr = pairs(Xk, amk, aak)
                if pr.empty:
                    continue
                pr["near"] = pr.dmin < args.near
                pr["cb_bin"] = pd.cut(pr.cb, [0, 5, 6, 7, 8],
                                      labels=["<5", "5-6", "6-7", "7-8"])
                bb = np.linalg.norm(
                    Xk[:, [iN, iCA, iC]] - X0[:, [iN, iCA, iC]], axis=-1).mean()
                for (cb, nb), grp in pr.groupby(["cb_bin", "nbig"],
                                                observed=True):
                    rows.append(dict(
                        sample=s["tag"], L=L, kind=kind, alpha=a,
                        cb_bin=str(cb), nbig=int(nb),
                        near=float(grp.near.mean()), n_pairs=len(grp),
                        identity_kept=float((aak == aa0).mean()),
                        bb_shift=float(bb)))
        if n % 20 == 0:
            print(f"  {n}/{len(bank)} samples", flush=True)

    df = pd.DataFrame(rows)
    df.to_parquet(RES / "exp_correction.parquet", index=False)
    print(f"\nwrote results/exp_correction.parquet: {len(df)} rows\n")

    # weight strata by the EXPERIMENTAL distribution, so the headline is
    # comparable to the crystal baseline rather than to generated's own mix
    pk = pd.read_parquet(RES / "diag_packing_pairs.parquet")
    w = (pk[pk["pop"] == "experimental"]
         .groupby(["cb_bin", "nbig"], observed=True).size())
    w.index = pd.MultiIndex.from_tuples([(str(a), int(b)) for a, b in w.index])
    w = w / w.sum()

    def weighted(sub):
        r = sub.groupby(["cb_bin", "nbig"]).near.mean()
        c = r.index.intersection(w.index)
        return float((r[c] * w[c]).sum() / w[c].sum())

    print("=== stratum-weighted near-clash rate (crystal baseline 0.0225) ===")
    for kind in ("correction", "random"):
        for a in args.alphas:
            sub = df[(df.kind == kind) & (df.alpha == a)]
            if sub.empty:
                continue
            per = np.array([weighted(sub[sub["sample"] == t])
                            for t in sub["sample"].unique()])
            print(f"  {kind:10s} a={a:+.2f}  {weighted(sub):.4f}   "
                  f"identity {sub.identity_kept.mean():.4f}  "
                  f"bb_shift {sub.bb_shift.mean():.3f} A  "
                  f"per-protein mean {per.mean():.4f}")


if __name__ == "__main__":
    main()
