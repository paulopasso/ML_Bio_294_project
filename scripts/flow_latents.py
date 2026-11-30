#!/usr/bin/env python
"""Does the FLOW MODEL pay for the frame-entanglement? (LD1, not just the AE)

Every other result in this project interprets the autoencoder. Section 1b
infers that because ~59% of the code's bits describe the global frame, the
latent flow model must spend capacity modelling pose -- but the autoencoder
cannot demonstrate that on its own. This samples LD1 (the latent diffusion
model that pairs with AE1) and tests three things.

1. DISTRIBUTION. Does the generated latent match the encoded latent in scale,
   correlation and effective rank? If the flow model under-fits the pose
   component, the generated code should be measurably narrower.

2. FRAME SELF-CONSISTENCY -- the test that bears on 1b directly. LD1 generates
   `z` and the Ca trace JOINTLY, and 1b says most of what `z` encodes is the
   frame. So a generated `z` has to agree with the frame implied by its own
   generated Ca trace. Decode the sample to all-atom, re-encode it with the
   AE, and compare: drift = |z_re - z_gen| / |z_gen|. The honest baseline is
   the same quantity for REAL structures (encode -> decode -> re-encode),
   which is the autoencoder's intrinsic round-trip drift and therefore the
   floor this can possibly reach. Generated drift above that floor is the
   flow model failing to place `z` in the frame its own backbone implies.

3. SIDE-CHAIN GEOMETRY. Does the generated rotamer distribution match the
   natives? Section 3a says side-chain state is the one thing only `z` knows,
   so it is where a capacity shortfall should surface first.

    python scripts/flow_latents.py --lengths 100 200 --nsamples 8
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

from laprot.constants import AA_INDEX, THREE_TO_ONE
from laprot.encoder import LATENT_DIM, Autoencoder
from laprot.features import chi_angles, load_atom37, rotamer_state

AA3 = {v: k for k, v in AA_INDEX.items()}
ZC = [f"z{k}" for k in range(LATENT_DIM)]


def atom37_mask(aatype: np.ndarray) -> np.ndarray:
    """Which atom37 slots exist for each residue type, (L, 37) bool.

    The flow model's `mask` is a RESIDUE mask of shape (L,), not the per-atom
    mask the encoder wants, so it cannot be passed straight through. Rather
    than inferring occupancy from zero coordinates -- which would silently
    drop any atom legitimately sitting at the origin -- take the canonical
    per-type atom set from the vendored openfold, the same source
    `laprot.constants` is verified against.
    """
    from openfold.np import residue_constants as rc
    return rc.restype_atom37_mask[np.clip(aatype, 0, 20)].astype(bool)


def spectrum(Z: np.ndarray) -> dict:
    S = np.cov(Z, rowvar=False)
    ev = np.sort(np.linalg.eigvalsh(S))[::-1]
    return dict(pr=float(ev.sum() ** 2 / (ev ** 2).sum()),
                top1=float(ev[0] / ev.sum()),
                aniso=float(ev[0] / max(ev[-1], 1e-12)),
                total_var=float(ev.sum()),
                ev=ev)


def chi1_table(coords, mask, resname) -> pd.DataFrame:
    chi = chi_angles(coords, mask, resname)
    return pd.DataFrame(dict(aa3=resname, chi1=chi[:, 0],
                             rot=rotamer_state(chi[:, 0])))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ld", type=Path,
                    default=Path("checkpoints/LD1_ucond_notri_512.ckpt"))
    ap.add_argument("--ae", type=Path,
                    default=Path("checkpoints/AE1_ucond_512.ckpt"))
    ap.add_argument("--lengths", type=int, nargs="+", default=[100, 200])
    ap.add_argument("--nsamples", type=int, default=8)
    ap.add_argument("--nsteps", type=int, default=400)
    ap.add_argument("--structures", type=Path, default=Path("data/structures"))
    ap.add_argument("--n-real", type=int, default=24,
                    help="real proteins for the round-trip floor and native stats")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from laprot.flow import FlowSampler
    ae = Autoencoder(str(args.ae))
    fs = FlowSampler(str(args.ld), str(args.ae), nsteps=args.nsteps)

    # ---- generate -------------------------------------------------------
    gen_z, gen_drift, gen_chi, cache = [], [], [], []
    for L in args.lengths:
        out = fs.sample(nres=L, nsamples=args.nsamples, seed=args.seed)
        print(f"sampled {args.nsamples} x L={L}")
        for b in range(out["z"].shape[0]):
            z, ca = out["z"][b], out["ca_nm"][b]
            coords, aat = out["coords_ang"][b], out["aatype"][b]
            res_ok = out["mask"][b]                      # (L,) residue mask
            am = atom37_mask(aat) & res_ok[:, None]
            resname = np.array([AA3[int(a)] for a in aat])
            # re-encode the model's own decoded structure
            zre = ae.encode(np.nan_to_num(coords), am, aat)["mean"]
            gen_drift.append(dict(
                source="generated", length=L, sample=b,
                drift=float(np.linalg.norm(zre - z, axis=1).mean()),
                znorm=float(np.linalg.norm(z, axis=1).mean())))

            # CONTROL. "Generated drift exceeds real drift" would also follow
            # if the AE simply handles non-native geometry worse, with the flow
            # model placing z perfectly. So measure the AE's OWN round-trip
            # drift on this same generated structure: encode it, decode that,
            # re-encode. Any excess of the flow's drift over THIS is the flow
            # model failing to place z in the frame its own backbone implies.
            ca_g = coords[:, 1, :] * 0.1
            dec_g = ae.decode(zre, ca_g - ca_g.mean(0))
            zre2 = ae.encode(np.nan_to_num(dec_g["coords_ang"]),
                             dec_g["atom_mask"], dec_g["aatype"])["mean"]
            gen_drift.append(dict(
                source="AE round trip on generated geometry", length=L, sample=b,
                drift=float(np.linalg.norm(zre2 - zre, axis=1).mean()),
                znorm=float(np.linalg.norm(zre, axis=1).mean())))
            gen_z.append(z)
            cache.append(dict(z=z, ca=ca, coords=coords, aatype=aat, mask=am))
            gen_chi.append(chi1_table(coords, am, resname).assign(source="generated"))

    # ---- real structures: the round-trip floor and the native stats -----
    real_z, real_chi = [], []
    for p in sorted(args.structures.glob("*.pdb"))[: args.n_real]:
        st = load_atom37(p)
        coords, mask, resname = np.nan_to_num(st["coords"]), st["mask"], st["resname"]
        aat = np.array([AA_INDEX[r] for r in resname])
        z = ae.encode(coords, mask, aat, st["resseq"])["mean"]
        ca = coords[:, 1, :] * 0.1
        dec = ae.decode(z, ca - ca.mean(0))
        zre = ae.encode(np.nan_to_num(dec["coords_ang"]), dec["atom_mask"],
                        dec["aatype"])["mean"]
        gen_drift.append(dict(
            source="real (AE round trip)", length=len(aat), sample=p.stem,
            drift=float(np.linalg.norm(zre - z, axis=1).mean()),
            znorm=float(np.linalg.norm(z, axis=1).mean())))
        real_z.append(z)
        real_chi.append(chi1_table(coords, mask, resname).assign(source="native"))

    np.savez_compressed(args.out / "flow_samples.npz",
                        **{f"{k}_{i}": v[k] for i, v in enumerate(cache)
                           for k in v})
    GZ, RZ = np.concatenate(gen_z), np.concatenate(real_z)
    drift = pd.DataFrame(gen_drift)
    drift["drift_rel"] = drift.drift / drift.znorm
    drift.to_csv(args.out / "flow_drift.csv", index=False)

    # ---- 1. distribution ------------------------------------------------
    sg, sr = spectrum(GZ), spectrum(RZ)
    print(f"\n== 1. generated vs encoded latent distribution ==")
    print(f"{'':22s} {'generated':>12s} {'encoded':>12s}")
    print(f"{'residues':22s} {len(GZ):12,d} {len(RZ):12,d}")
    for k, lab in (("total_var", "total variance"), ("pr", "participation ratio"),
                   ("top1", "top-1 share"), ("aniso", "anisotropy")):
        print(f"{lab:22s} {sg[k]:12.3f} {sr[k]:12.3f}")
    print(f"{'per-dim std (gen)':22s} {np.round(GZ.std(0), 3)}")
    print(f"{'per-dim std (enc)':22s} {np.round(RZ.std(0), 3)}")

    # ---- 2. frame self-consistency --------------------------------------
    print("\n== 2. frame self-consistency: re-encode the decoded structure ==")
    g = drift.groupby("source").agg(n=("drift", "size"),
                                    drift=("drift", "mean"),
                                    drift_rel=("drift_rel", "mean"))
    print(g.round(4).to_string())
    gd = float(drift[drift.source == "generated"].drift_rel.mean())
    rd = float(drift[drift.source == "real (AE round trip)"].drift_rel.mean())
    cd = float(drift[drift.source
                     == "AE round trip on generated geometry"].drift_rel.mean())
    print(f"\ngenerated drift / AE floor on REAL geometry      = {gd/max(rd,1e-9):.2f}x")
    print(f"generated drift / AE floor on GENERATED geometry = {gd/max(cd,1e-9):.2f}x"
          f"   <- the confound-free comparison")

    # ---- 3. side-chain geometry -----------------------------------------
    chi = pd.concat(gen_chi + real_chi, ignore_index=True)
    chi = chi[chi.chi1.notna() & (chi.rot != "")]
    tab = (chi.groupby(["source", "rot"]).size()
              .groupby(level=0).apply(lambda s: s / s.sum())
              .unstack(fill_value=0.0))
    print("\n== 3. chi1 rotamer distribution ==")
    print(tab.round(4).to_string())
    chi.groupby(["source", "aa3", "rot"]).size().to_csv(
        args.out / "flow_rotamers.csv")

    pd.DataFrame([dict(
        n_gen_res=len(GZ), n_real_res=len(RZ), nsteps=args.nsteps,
        gen_pr=sg["pr"], real_pr=sr["pr"],
        gen_total_var=sg["total_var"], real_total_var=sr["total_var"],
        gen_drift_rel=gd, real_drift_rel=rd, ae_on_gen_drift_rel=cd,
        drift_ratio_vs_real=gd / max(rd, 1e-9),
        drift_ratio_vs_gen_geometry=gd / max(cd, 1e-9),
    )]).to_csv(args.out / "flow_latents.csv", index=False)
    print(f"\nwrote {args.out/'flow_latents.csv'}, {args.out/'flow_drift.csv'}")


if __name__ == "__main__":
    main()
