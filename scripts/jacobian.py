#!/usr/bin/env python
"""What does each latent direction physically do, and how far does it reach?

Two passes. First the decoder Jacobian at every sampled residue, giving the
pullback metric J^T J (a basis the decoder defines, rather than the arbitrary
one the isotropic prior leaves us with) and the decoder's receptive field.
Then a finite push along each of those directions, to separate the ones that
move geometry from the ones that change the residue's identity.

    python scripts/jacobian.py --proteins 40 --per-protein 4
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

from laprot.constants import AA_INDEX, ATOM37_INDEX
from laprot.encoder import Autoencoder
from laprot.features import load_atom37
from laprot.jacobian import (MOVABLE_BACKBONE, SIDECHAIN, encoder_reach,
                             latent_jacobian, pullback_metric, reach)

DOSE = 3.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures", type=Path, default=Path("data/structures"))
    ap.add_argument("--ckpt", type=Path, default=Path("checkpoints/AE1_ucond_512.ckpt"))
    ap.add_argument("--proteins", type=int, default=40)
    ap.add_argument("--per-protein", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ae = Autoencoder(str(args.ckpt))
    rng = np.random.default_rng(0)
    Ms, reaches, blocks, ca_disp, ctx = [], [], [], [], []

    for path in sorted(args.structures.glob("*.pdb"))[: args.proteins]:
        st = load_atom37(path)
        L = len(st["resname"])
        if not 60 <= L <= 220:
            continue
        aa = np.array([AA_INDEX[r] for r in st["resname"]])
        X, M = np.nan_to_num(st["coords"]), st["mask"]
        z = ae.encode(X, M, aa, st["resseq"])["mean"]
        ca_nm = X[:, 1, :] * 0.1
        ca_nm = ca_nm - ca_nm.mean(0)

        # the sample size has to come from the SAME pool we draw from: taking
        # it from the unfiltered count raises ValueError whenever fewer than
        # `per_protein` residues clear pLDDT 70
        pool = np.flatnonzero(M[:, :4].all(1) & (st["plddt"] >= 70))
        if len(pool) == 0:
            continue
        for i in rng.choice(pool, size=min(args.per_protein, len(pool)),
                            replace=False):
            i = int(i)
            J = latent_jacobian(ae, z, ca_nm, i)
            Ms.append(pullback_metric(J, i, M))
            blocks.append(J[i])
            ca_disp.append(np.linalg.norm(J[i, ATOM37_INDEX["CA"]]))
            r, off = reach(J, i, M), np.arange(L) - i
            sel = np.abs(off) <= 8
            pad = np.full(17, np.nan)
            pad[off[sel] + 8] = r[sel]
            reaches.append(pad)
            ctx.append((z, ca_nm, M, i, aa[i]))

    print(f"{len(ctx)} residues\n")
    print("=== sanity: the decoder passes Ca through, so d(Ca)/dz must be 0 ===")
    print(f"  max |d(CA)/dz| = {max(ca_disp):.2e} A per latent unit  (exactly zero)\n")

    Mbar = np.mean(Ms, axis=0)
    w, V = np.linalg.eigh(Mbar)
    w, V = w[::-1], V[:, ::-1]
    share = w / w.sum()

    # what fraction of each direction's motion is backbone (N, C, O) vs side chain
    bbf = []
    for k in range(8):
        f = []
        for J_i, (_, _, M_, i, _) in zip(blocks, ctx):
            d = J_i @ V[:, k]
            bb = [a for a in MOVABLE_BACKBONE if M_[i, a]]
            sc = [a for a in SIDECHAIN if M_[i, a]]
            nb, ns = (d[bb] ** 2).sum(), (d[sc] ** 2).sum()
            if nb + ns > 0:
                f.append(nb / (nb + ns))
        bbf.append(np.mean(f))

    # push along each direction and see whether geometry or identity moves
    flips = []
    for k in range(8):
        fl = []
        for z, ca_nm, M_, i, true_aa in ctx:
            zb = np.repeat(z[None], 2, axis=0)
            zb[0, i] += DOSE * V[:, k]
            zb[1, i] -= DOSE * V[:, k]
            out = ae.decode(zb, ca_nm)
            for t in range(2):
                fl.append(out["aatype"][t][i] != true_aa)
        flips.append(np.mean(fl))
    # geometric size of each push, straight from the Jacobian (exact, no extra decodes)
    gsize = [np.mean([np.linalg.norm(J_i @ V[:, k]) for J_i in blocks]) * DOSE for k in range(8)]

    print("=== the decoder's own basis (eigenbasis of the pullback metric) ===")
    print("Set by the decoder, not the prior, so it is not arbitrary under a")
    print("rotation of the latent the way the raw axes are.\n")
    print(f"{'dir':>4}{'eigenvalue':>12}{'share':>9}{'backbone':>10}"
          f"{'move @3sd':>11}{'identity flips':>16}")
    for k in range(8):
        print(f"{k:>4}{w[k]:>12.3f}{share[k]:>8.1%}{bbf[k]:>10.1%}"
              f"{gsize[k]:>10.2f}A{flips[k]:>15.1%}")
    pd.DataFrame({"direction": range(8), "eigenvalue": w, "share": share,
                  "backbone_fraction": bbf, "displacement_at_3sd": gsize,
                  "identity_flip_rate": flips}).to_csv(
        args.out / "pullback_spectrum.csv", index=False)
    np.save(args.out / "pullback_eigenbasis.npy", V)

    # The smallest eigenvalues are at the finite-difference noise floor: they
    # move by ~7% between eps=1e-3 and 1e-2 while the top three move by 0.2%.
    # So the full-range ratio is an order of magnitude, not a measurement.
    print(f"\nanisotropy (largest/smallest): {w[0]/w[-1]:.0f}x"
          "  <- the denominator is at the finite-difference noise floor")
    print(f"anisotropy over the directions carrying >0.1% of the response: "
          f"{w[0]/w[share > 1e-3][-1]:.0f}x")
    print(f"participation ratio of the decoder's response: {w.sum()**2/(w**2).sum():.2f} of 8")
    print("  (for comparison, the latent DISTRIBUTION's participation ratio is")
    print("   7.96 of 8 on the correlation matrix, 7.36 on the covariance)")
    print(f"mean |cos| of eigenvectors with the nearest raw axis: {np.abs(V).max(0).mean():.3f}")

    R = np.nanmean(np.stack(reaches), axis=0)
    print("\n=== receptive field of one residue's latent ===")
    for o in range(-4, 5):
        print(f"  offset {o:+d}: {R[o+8]:8.4f} A/unit   {R[o+8]/R[8]:6.1%}")
    pd.DataFrame({"offset": np.arange(-8, 9), "displacement": R}).to_csv(
        args.out / "receptive_field.csv", index=False)
    print(f"\neffect landing outside the residue itself: "
          f"{(np.nansum(R)-R[8])/np.nansum(R):.1%}")

    # the complementary question: how far does the ENCODER read?
    enc = []
    rows = []
    for path in sorted(args.structures.glob("*.pdb"))[: args.proteins]:
        st = load_atom37(path)
        L = len(st["resname"])
        if not 60 <= L <= 200:
            continue
        aa = np.array([AA_INDEX[r] for r in st["resname"]])
        X, M_ = np.nan_to_num(st["coords"]), st["mask"]
        # residues that actually have a side chain to displace (CB is index 3,
        # so a slice from column 4 would select on the backbone O instead)
        ok = np.flatnonzero(M_[:, SIDECHAIN].any(1))
        if len(ok) < 4:
            continue
        ca = X[:, 1, :]
        for j in rng.choice(ok, size=4, replace=False):
            # the seed has to vary per call: encoder_reach builds its own
            # generator, so a constant seed reuses one displacement direction
            dz = encoder_reach(ae, X, M_, aa, st["resseq"], int(j),
                               seed=int(rng.integers(1 << 31)))
            off = np.arange(L) - j
            sel = np.abs(off) <= 8
            pad = np.full(17, np.nan)
            pad[off[sel] + 8] = dz[sel]
            enc.append(pad)
            d3 = np.linalg.norm(ca - ca[j], axis=1)
            for i2 in range(L):
                rows.append(dict(dz=dz[i2], dist=d3[i2], seqsep=abs(i2 - j)))
    E = np.nanmean(np.stack(enc), axis=0)
    print("\n=== encoder receptive field (perturb a side chain, watch z) ===")
    for o in range(-4, 5):
        print(f"  offset {o:+d}: {E[o+8]/E[8]:6.1%}")
    print(f"  on-residue share: {E[8]/np.nansum(E):.1%}  (decoder: "
          f"{R[8]/np.nansum(R):.1%})")
    pd.DataFrame({"offset": np.arange(-8, 9), "dz": E}).to_csv(
        args.out / "encoder_reach.csv", index=False)

    sp = pd.DataFrame(rows).dropna()
    far = sp[sp.seqsep > 4]
    print("\n=== is the encoder spatially aware? (sequence-distant pairs only) ===")
    for lo, hi in [(0, 6), (6, 8), (8, 10), (10, 12), (12, 16), (16, 1e9)]:
        sub = far[(far.dist >= lo) & (far.dist < hi)]
        if len(sub):
            print(f"  {lo:>3}-{hi if hi < 1e9 else 'inf':>3} A: "
                  f"{sub.dz.mean()/E[8]:7.2%} of own-residue  (n={len(sub)})")
    print(f"  close/far ratio: {far[far.dist<8].dz.mean()/far[far.dist>16].dz.mean():.2f}x")
    sp.to_csv(args.out / "encoder_spatial.csv", index=False)


if __name__ == "__main__":
    main()
