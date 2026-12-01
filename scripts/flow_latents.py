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
   so it is where a capacity shortfall should surface first. The POOLED
   comparison is not the right one: `p` (gauche+) is concentrated in Ser, Thr
   and Pro, and LD1 does not generate the native amino acid composition, so a
   pooled deficit can be pure composition. The honest figure re-weights each
   type's WITHIN-type `p` share by the native composition, which is the same
   matching discipline section 3a's baselines needed.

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


def load_cache(path: Path) -> list[dict]:
    """Reload the generated samples written by a previous run.

    The sampler is seeded, so a re-run reproduces these exactly; this exists so
    the analysis can be redone without paying for 400 CPU integration steps.
    """
    d = np.load(path)
    n = sum(1 for k in d.files if k.startswith("z_"))
    keys = ("z", "ca", "coords", "aatype", "mask")
    return [{k: d[f"{k}_{i}"] for k in keys} for i in range(n)]


def rotamer_composition(chi: pd.DataFrame, min_n: int = 1):
    """Separate "wrong rotamer" from "wrong sequence" in the chi1 comparison.

    `p` (gauche+) lives almost entirely in Ser, Thr and Pro, so a pooled `p`
    deficit is dominated by whatever composition LD1 happens to generate. This
    returns (per-type table, matched summary); the matched `p` share weights
    each type's own `p` rate by the NATIVE composition, so both numbers answer
    "how often is chi1 in p, for a native-looking protein".

    The standard error is the native-weighted binomial one on the generated
    side, which is the side with the small per-type counts.
    """
    n = (chi.groupby(["source", "aa3"]).size().unstack(0, fill_value=0)
         .rename(columns={"generated": "n_gen", "native": "n_nat"}))
    pshare = (chi.assign(is_p=chi.rot.eq("p"))
              .groupby(["source", "aa3"]).is_p.mean().unstack(0)
              .rename(columns={"generated": "p_gen", "native": "p_nat"}))
    t = n.join(pshare).reset_index()
    t = t[(t.n_gen >= min_n) & (t.n_nat >= min_n)].copy()
    t["f_gen"] = t.n_gen / t.n_gen.sum()
    t["f_nat"] = t.n_nat / t.n_nat.sum()
    t["comp_ratio"] = t.f_gen / t.f_nat

    rows = []
    for lab, m in (("all", t.n_gen >= 1), ("n_gen>=30", t.n_gen >= 30),
                   ("n_gen>=60", t.n_gen >= 60)):
        s = t[m]
        w = s.n_nat / s.n_nat.sum()
        g, nat = float((s.p_gen * w).sum()), float((s.p_nat * w).sum())
        se = float(np.sqrt(((w ** 2) * s.p_gen * (1 - s.p_gen) / s.n_gen).sum()))
        rows.append(dict(subset=lab, n_types=len(s), matched_p_gen=g,
                         matched_p_nat=nat, deficit=nat / max(g, 1e-9),
                         se_gen=se, sd_from_equal=(nat - g) / max(se, 1e-9)))
    pooled_g = float(chi[chi.source.str.startswith("gen")].rot.eq("p").mean())
    pooled_n = float(chi[chi.source.str.startswith("nat")].rot.eq("p").mean())
    rows.insert(0, dict(subset="POOLED (confounded)", n_types=len(t),
                        matched_p_gen=pooled_g, matched_p_nat=pooled_n,
                        deficit=pooled_n / max(pooled_g, 1e-9),
                        se_gen=float("nan"), sd_from_equal=float("nan")))
    return t.sort_values("n_nat", ascending=False), pd.DataFrame(rows)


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
    ap.add_argument("--reuse", action="store_true",
                    help="load flow_samples.npz instead of sampling LD1 again; "
                         "sampling is seeded and reproducible, but 400 steps on "
                         "CPU is the expensive part, so the analysis downstream "
                         "of it can be re-derived without a GPU")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ae = Autoencoder(str(args.ae))
    if args.reuse:
        samples = load_cache(args.out / "flow_samples.npz")
        print(f"reusing {len(samples)} cached samples from "
              f"{args.out / 'flow_samples.npz'}")
    else:
        from laprot.flow import FlowSampler
        fs = FlowSampler(str(args.ld), str(args.ae), nsteps=args.nsteps)
        samples = []
        for L in args.lengths:
            out = fs.sample(nres=L, nsamples=args.nsamples, seed=args.seed)
            print(f"sampled {args.nsamples} x L={L}")
            for b in range(out["z"].shape[0]):
                res_ok = out["mask"][b]                  # (L,) residue mask
                aat = out["aatype"][b]
                samples.append(dict(
                    z=out["z"][b], ca=out["ca_nm"][b],
                    coords=out["coords_ang"][b], aatype=aat,
                    mask=atom37_mask(aat) & res_ok[:, None]))

    # ---- generate -------------------------------------------------------
    gen_z, gen_drift, gen_chi, cache = [], [], [], []
    for b, smp in enumerate(samples):
        z, ca = smp["z"], smp["ca"]
        coords, aat, am = smp["coords"], smp["aatype"], smp["mask"]
        L = len(aat)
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
    tab = pd.crosstab(chi.source, chi.rot, normalize="index")
    print("\n== 3. chi1 rotamer distribution (POOLED -- confounded) ==")
    print(tab.round(4).to_string())
    chi.groupby(["source", "aa3", "rot"]).size().to_csv(
        args.out / "flow_rotamers.csv")
    comp, matched = rotamer_composition(chi)
    comp.to_csv(args.out / "flow_composition.csv", index=False)
    print("\n-- amino acid composition (generated vs native) --")
    print(comp.round(4).to_string(index=False))
    print(f"\ncomposition total-variation distance = "
          f"{0.5 * (comp.f_gen - comp.f_nat).abs().sum():.3f}")
    print("\n-- `p` share, pooled vs composition-matched --")
    print(matched.round(4).to_string(index=False))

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
