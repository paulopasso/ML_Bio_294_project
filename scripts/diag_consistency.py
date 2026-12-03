"""DIAGNOSTIC 1: does latent round-trip discrepancy predict real defects?

Hypothesis      : r_i = ||E(D(z))_i - z_i|| is large where the decoded
                  structure is actually bad (clashes, strained bonds, odd
                  rotamers), so r_i is a free, training-free defect detector.
Counter-hypothesis: r_i mostly reflects directions the DECODER IGNORES, in
                  which case it is a measure of encoder/decoder disagreement
                  with no structural meaning -- a large r along a null
                  direction of J changes no atom.
Validity gate   : r must (a) vary meaningfully across residues and (b) show a
                  protein-level-bootstrapped correlation with at least one
                  independent structural metric whose CI excludes zero.
                  Correlating r with itself, or with latent-space quantities,
                  does not count.

Decoder-aware control: r_J = ||J_i (E(D(z))_i - z_i)|| , the part of the
discrepancy the decoder can actually see. If r_J predicts and r does not, the
signal is real but needs the Jacobian; if neither does, the direction dies.

    .venv/bin/python scripts/diag_consistency.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from laprot import knob  # noqa: E402
from laprot.constants import AA3  # noqa: E402
from laprot.encoder import Autoencoder  # noqa: E402
from laprot.features import chi_angles  # noqa: E402
from laprot.jacobian import latent_jacobian  # noqa: E402

RES = Path("results")


def main() -> None:
    ae = Autoencoder("checkpoints/AE1_ucond_512.ckpt")
    geom = np.load(RES / "sidechain_geometry.npy", allow_pickle=True).item()
    bank = knob.load_bank(RES / "knob_samples.npz")
    print(f"{len(bank)} generated samples")

    rng = np.random.default_rng(0)
    rows = []
    for n, s in enumerate(bank, 1):
        z, ca, X, aa, m = s["z"], s["ca"], s["X"], s["aa"], s["M"]
        L = len(aa)
        resnames = np.array([AA3[int(x)] if int(x) < len(AA3) else "GLY"
                             for x in aa], dtype=object)
        from openfold.np import residue_constants as rc
        am = rc.restype_atom37_mask[np.clip(aa, 0, 20)].astype(bool)
        ca_nm = ca - ca.mean(0)

        # the round trip: encode the structure the decoder produced from z
        z2 = ae.encode(X, am, aa, np.arange(L))["mean"]
        d = z2 - z
        r = np.linalg.norm(d, axis=1)

        chi = chi_angles(X, am, resnames)[:, 0]
        # Jacobian is expensive, so sample a few residues per protein for the
        # decoder-aware version
        jidx = set(int(i) for i in rng.permutation(L)[:6])

        for i in range(L):
            if not m[i]:
                continue
            wb, wa = knob.geometry_violation(geom, X, am, resnames[i], i)
            rj = np.nan
            if i in jidx:
                # J is (L, 37, 3, 8): the WHOLE structure's response to z_i.
                # r_J is the atom movement the discrepancy at i actually
                # causes, i.e. the part of it the decoder is not blind to.
                J = latent_jacobian(ae, z, ca_nm, i)
                A = J[am].reshape(-1, 8)
                rj = float(np.linalg.norm(A @ d[i]))
            rows.append(dict(
                sample=s["tag"], L=L, resi=i, aa3=resnames[i],
                r=float(r[i]), r_rel=float(r[i] / (np.linalg.norm(z[i]) + 1e-9)),
                r_J=rj,
                clash=float(knob.adjacent_clashes(X, am, i)),
                worst_bond=wb, worst_angle=wa,
                well_dist=(knob.rotamer_well_distance(float(chi[i]))
                           if np.isfinite(chi[i]) else np.nan)))
        if n % 20 == 0:
            print(f"  {n}/{len(bank)} samples, {len(rows)} residues", flush=True)

    df = pd.DataFrame(rows)
    df.to_parquet(RES / "diag_consistency.parquet", index=False)
    print(f"\nwrote results/diag_consistency.parquet: {len(df)} residues")
    print(f"\nround-trip discrepancy on GENERATED latents: "
          f"mean r_rel = {df.r_rel.mean():.3f}")
    print(df[["r", "r_rel", "clash", "worst_bond", "worst_angle",
              "well_dist"]].describe().loc[["mean", "std", "50%", "max"]]
          .to_string())


if __name__ == "__main__":
    main()
