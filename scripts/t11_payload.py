#!/usr/bin/env python
"""T11: the non-conformational payload, and the backbone share of the latent.

GLY and ALA have no chi angles, so any structure in their latent clouds beyond
identity is by construction not side-chain conformation. They are the one clean
null probe in the project: a positive result on them cannot be explained away
as rotamer information leaking through.

Separately, the decoder receives only Calpha and must place N, C, O and Cbeta.
Some of that comes from the latent and some the Calpha trace already
determines; the ablation ladder separates them.

A note on frames. Steps 1 and 4 read the latent linearly, so they use the
canonical frame like everything else in Part B. Steps 2 and 3 ablate the latent
and decode a whole chain, which is not a linear readout at all --- there is no
direction being projected, so there is nothing for the frame entanglement to
corrupt --- and they therefore run on the global-frame latent, the one the
decoder was trained to consume. Running an ablation in a per-residue rotated
frame would require decoding each chain once per residue in a different
orientation, would measure a different quantity, and would still leave the
answer frame-dependent.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from laprot.circular import angle_error
from laprot.constants import AA3, AA_INDEX, ATOM37_INDEX
from laprot.features import backbone_torsions
from latentrot import dataset as D
from latentrot import payload as P
from latentrot import rotamers as R
from latentrot.io import write_table
from latentrot.model import Model, ca_nm, centred_native, checkpoint_sha256

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t9_budget import load_canon  # noqa: E402

NULL_TYPES = ("GLY", "ALA")
COMPARE_TYPES = ("LEU", "MET")
iCB = ATOM37_INDEX["CB"]


# --------------------------------------------------------------------------
# step 1: probes on the null types
# --------------------------------------------------------------------------
def probe_suite(Z, sub, groups, n_perm: int, seed: int) -> dict:
    """Every probe step 1 asks for, each with its shuffled-label control."""
    out = {}
    circ = {"phi": sub.phi.to_numpy(), "psi": sub.psi.to_numpy(),
            "ca_dihedral": sub.ca_dihedral.to_numpy()}
    for name, v in circ.items():
        out[name] = P.circular_probe(Z, v, groups)
        out[name]["shuffled"] = P.shuffled_control(
            lambda X, y, g: P.circular_probe(X, y, g), Z, v, groups,
            n_perm=n_perm, seed=seed)
    cat = {"dssp": sub.ss_dssp.to_numpy(),
           "nb_prev": sub.nb_prev.to_numpy(), "nb_next": sub.nb_next.to_numpy()}
    for name, v in cat.items():
        out[name] = P.categorical_probe(Z, v, groups, seed=seed)
        out[name]["shuffled"] = P.shuffled_control(
            lambda X, y, g: P.categorical_probe(X, y, g, seed=seed),
            Z, v, groups, n_perm=n_perm, seed=seed)
    cont = {"sasa_rel": sub.sasa_rel.to_numpy(),
            "bfactor": sub.bfactor_mean.to_numpy(),
            "ca_tau": sub.ca_tau.to_numpy()}
    for name, v in cont.items():
        out[name] = P.continuous_probe(Z, v, groups)
        out[name]["shuffled"] = P.shuffled_control(
            lambda X, y, g: P.continuous_probe(X, y, g), Z, v, groups,
            n_perm=n_perm, seed=seed)
    return out


# --------------------------------------------------------------------------
# steps 2-3: the ablation ladder
# --------------------------------------------------------------------------
def score_chain(ae, z, ca, native, mask, resname, resseq, rsa, ss3,
                tor_nat, label: str, ablated_dim=None, seed: int = 0) -> list:
    """Decode one chain under one ablation and score every residue."""
    dec = ae.decode_full(z, ca)
    dc = dec["coords_ang"]
    dec_aa = np.array([AA3[k] for k in dec["aatype"]])
    tor = backbone_torsions(dc, mask, resseq)
    chi_dec = R.label(dc, dec["atom_mask"], dec_aa)["chi"]
    chi_nat = R.label(native, mask, resname)["chi"]
    rows = []
    for i in range(len(resname)):
        if not (mask[i, ATOM37_INDEX["N"]] and mask[i, ATOM37_INDEX["C"]]):
            continue
        acc = P.backbone_accuracy(dc, native, mask, i)
        rows.append(dict(
            resi=int(i), resseq=int(resseq[i]), native_aa=resname[i],
            decoded_aa=dec_aa[i], ablation=label,
            ablated_dim=(-1 if ablated_dim is None else int(ablated_dim)),
            identity_kept=bool(dec_aa[i] == resname[i]),
            bb_rmsd_NCO=acc["bb_rmsd_NCO"], cb_dev=acc["cb_dev"],
            ca_shift=acc["ca_shift"],
            dev_N=acc["dev_N"], dev_C=acc["dev_C"], dev_O=acc["dev_O"],
            phi_err=float(abs(angle_error(tor["phi"][i], tor_nat["phi"][i]))),
            psi_err=float(abs(angle_error(tor["psi"][i], tor_nat["psi"][i]))),
            chi1_err=float(abs(angle_error(chi_dec[i, 0], chi_nat[i, 0])))
            if np.isfinite(chi_dec[i, 0]) and np.isfinite(chi_nat[i, 0]) else np.nan,
            sasa_rel=float(rsa[i]), ss_dssp=str(ss3[i]), seed=seed,
        ))
    return rows


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--chains", default="data/chains.parquet")
    p.add_argument("--ckpt", default="checkpoints/AE1_ucond_512.ckpt")
    p.add_argument("--cache", default="cache/canon")
    p.add_argument("--n-chains", type=int, default=0, help="probes: all chains")
    p.add_argument("--ablate-chains", type=int, default=60,
                   help="chains used for the ablation ladder (decodes)")
    p.add_argument("--n-perm", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/payload.parquet")
    p.add_argument("--meta", default="results/payload_meta.json")
    a = p.parse_args()

    df, Z = load_canon(a.cache, "canon")
    groups = (df.pdb_id + "_" + df.chain).to_numpy()
    cfg = dict(seed=a.seed, ckpt=a.ckpt, ckpt_sha256=checkpoint_sha256(a.ckpt),
               cache=a.cache, n_residues=int(len(df)),
               n_chains=int(len(set(groups))), ablate_chains=a.ablate_chains,
               n_perm=a.n_perm, null_types=list(NULL_TYPES),
               compare_types=list(COMPARE_TYPES),
               note="T11; probes canonical frame, ablations global frame")
    meta = dict(config=cfg)

    # ------------------------------------------------------------- step 1
    print("=== step 1: probes on the chi-less types (canonical frame)")
    meta["probes"] = {}
    for label, types in (("null_GLY_ALA", NULL_TYPES),
                         ("compare_LEU_MET", COMPARE_TYPES)) + \
                       tuple((f"single_{t}", (t,)) for t in NULL_TYPES + COMPARE_TYPES):
        m = np.isin(df.native_aa.to_numpy(), types)
        if m.sum() < 100:
            continue
        print(f"  -- {label}  n={int(m.sum())}")
        suite = probe_suite(Z[m], df[m], groups[m], a.n_perm, a.seed)
        meta["probes"][label] = suite
        for k, v in suite.items():
            if "error" in v:
                continue
            if "mae_deg" in v:
                sh = v["shuffled"].get("skill_mean", np.nan)
                print(f"     {k:12s} MAE={v['mae_deg']:6.1f} deg  "
                      f"baseline={v['baseline_mae_deg']:6.1f}  "
                      f"skill={v['skill']:+.3f}  shuffled_skill={sh:+.3f}")
            elif "balanced_accuracy" in v:
                sh = v["shuffled"].get("balanced_accuracy_mean", np.nan)
                print(f"     {k:12s} bal_acc={v['balanced_accuracy']:.3f}  "
                      f"majority={v['majority_balanced_accuracy']:.3f}  "
                      f"shuffled={sh:.3f}  ({v['n_classes']} classes)")
            else:
                sh = v["shuffled"].get("r2_mean", np.nan)
                print(f"     {k:12s} r2={v['r2']:+.3f}  shuffled={sh:+.3f}")

    # ------------------------------------------------------------- steps 2-3
    print("\n=== steps 2-3: the ablation ladder (global frame)")
    chains = pd.read_parquet(a.chains)
    if a.n_chains:
        chains = chains.head(a.n_chains)
    chains = chains.head(a.ablate_chains)
    ae = Model(a.ckpt)
    class_mu = P.class_conditional_means(Z, df.native_aa.to_numpy())
    # the resampler is built on the GLOBAL-frame latents, because that is the
    # distribution the per-dimension ablation perturbs
    df_g, Zg = load_canon(a.cache, "global")
    draw = P.marginal_resampler(Zg, seed=a.seed)
    class_mu_g = P.class_conditional_means(Zg, df_g.native_aa.to_numpy())

    rows = []
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    for ci, (_, ch) in enumerate(chains.iterrows()):
        cp = Path(a.cache) / f"{ch.pdb_id}_{ch.chain}.npz"
        if not cp.exists():
            continue
        d = np.load(cp, allow_pickle=True)
        try:
            st = D.load_chain(ch.path, ch.chain)
        except Exception as exc:
            print(f"  skip {ch.pdb_id}_{ch.chain}: {exc!r}"[:140])
            continue
        coords, mask, resname = st["coords"], st["mask"], st["resname"]
        native = centred_native(coords)
        ca = ca_nm(coords)
        z = d["z"].astype(float)
        resseq, rsa, ss3 = d["resseq"], d["rsa"], d["ss3"].astype(str)
        tor_nat = backbone_torsions(native, mask, resseq)
        common = dict(ae=ae, ca=ca, native=native, mask=mask, resname=resname,
                      resseq=resseq, rsa=rsa, ss3=ss3, tor_nat=tor_nat,
                      seed=a.seed)

        variants = [("full", z)]
        zm = np.stack([class_mu_g.get(r, np.zeros(8)) for r in resname])
        variants.append(("class_mean", zm))
        variants.append(("zero", np.zeros_like(z)))
        variants.append(("prior_sample", rng.standard_normal(z.shape)))
        for k in range(z.shape[1]):
            zz = z.copy()
            zz[:, k] = 0.0
            variants.append((f"dim{k}_zero", zz))
            zr = z.copy()
            zr[:, k] = draw(k, len(zr))
            variants.append((f"dim{k}_resample", zr))

        for label, zv in variants:
            dim = None
            if label.startswith("dim"):
                dim = int(label[3:].split("_")[0])
            for r in score_chain(z=zv, label=label, ablated_dim=dim, **common):
                r.update(pdb_id=ch.pdb_id, chain=ch.chain, frame="global",
                         condition="ablation", direction_id="none",
                         step=0.0, alpha=0.0)
                rows.append(r)
        if (ci + 1) % 10 == 0:
            el = time.time() - t0
            print(f"  {ci+1}/{len(chains)} chains, {len(rows)} rows, {el:.0f}s")

    out = pd.DataFrame(rows)
    write_table(out, a.out, cfg)
    print(f"\nwrote {a.out}: {len(out)} rows, "
          f"{out.ablation.nunique()} ablation variants")

    # ------------------------------------------------------------- summaries
    def agg(g):
        return dict(n=int(len(g)),
                    bb_rmsd_NCO=float(g.bb_rmsd_NCO.mean()),
                    cb_dev=float(g.cb_dev.mean()),
                    phi_err=float(g.phi_err.mean()),
                    psi_err=float(g.psi_err.mean()),
                    chi1_err=float(g.chi1_err.mean()),
                    identity_kept=float(g.identity_kept.mean()),
                    ca_shift_max=float(g.ca_shift.max()))

    meta["ablation_overall"] = {k: agg(g) for k, g in out.groupby("ablation")}
    full = meta["ablation_overall"]["full"]
    floor = meta["ablation_overall"]["zero"]
    cm = meta["ablation_overall"]["class_mean"]
    meta["backbone_share"] = dict(
        definition=("(class_mean - full) / (zero - full) on N/C/O RMSD: the "
                    "fraction of what the latent contributes to backbone "
                    "placement that is residue-specific rather than "
                    "type-generic"),
        nco=P.share(full["bb_rmsd_NCO"], cm["bb_rmsd_NCO"], floor["bb_rmsd_NCO"]),
        cb=P.share(full["cb_dev"], cm["cb_dev"], floor["cb_dev"]),
        full_nco_rmsd=full["bb_rmsd_NCO"], class_mean_nco_rmsd=cm["bb_rmsd_NCO"],
        zero_nco_rmsd=floor["bb_rmsd_NCO"],
        prior_sample_nco_rmsd=meta["ablation_overall"]["prior_sample"]["bb_rmsd_NCO"],
    )
    meta["ablation_by_type"] = {
        f"{k[0]}|{k[1]}": agg(g) for k, g in out.groupby(["ablation", "native_aa"])
        if len(g) >= 20}
    meta["ablation_by_ss"] = {
        f"{k[0]}|{k[1]}": agg(g) for k, g in out.groupby(["ablation", "ss_dssp"])
        if len(g) >= 20}

    # ------------------------------------------------------------- step 3 table
    print("\n=== step 3: the 8 x 3 per-dimension attribution")
    attr = {}
    for k in range(8):
        attr[k] = {}
        for mode in ("zero", "resample"):
            g = out[out.ablation == f"dim{k}_{mode}"]
            if not len(g):
                continue
            s = agg(g)
            attr[k][mode] = dict(
                backbone=P.share(full["bb_rmsd_NCO"], s["bb_rmsd_NCO"],
                                 floor["bb_rmsd_NCO"]),
                sidechain=P.share(full["chi1_err"], s["chi1_err"],
                                  floor["chi1_err"]),
                identity=P.share(1 - full["identity_kept"],
                                 1 - s["identity_kept"],
                                 1 - floor["identity_kept"]),
                raw=s)
    meta["dimension_attribution"] = attr
    print("  dim | zero: bb / sc / id      | resample: bb / sc / id")
    for k in range(8):
        if k not in attr or "zero" not in attr[k]:
            continue
        z0, r0 = attr[k]["zero"], attr[k].get("resample", {})
        print(f"   {k}  | {z0['backbone']:+.3f} / {z0['sidechain']:+.3f} / "
              f"{z0['identity']:+.3f}  | "
              f"{r0.get('backbone', float('nan')):+.3f} / "
              f"{r0.get('sidechain', float('nan')):+.3f} / "
              f"{r0.get('identity', float('nan')):+.3f}")

    # ------------------------------------------------------------- step 4
    print("\n=== step 4: loop vs regular secondary structure")
    ss_share = {}
    for ss in sorted(out.ss_dssp.dropna().unique()):
        f = out[(out.ablation == "full") & (out.ss_dssp == ss)]
        c = out[(out.ablation == "class_mean") & (out.ss_dssp == ss)]
        zo = out[(out.ablation == "zero") & (out.ss_dssp == ss)]
        if min(len(f), len(c), len(zo)) < 20:
            continue
        ss_share[ss] = dict(
            n=int(len(f)),
            full=float(f.bb_rmsd_NCO.mean()),
            class_mean=float(c.bb_rmsd_NCO.mean()),
            zero=float(zo.bb_rmsd_NCO.mean()),
            backbone_share=P.share(f.bb_rmsd_NCO.mean(), c.bb_rmsd_NCO.mean(),
                                   zo.bb_rmsd_NCO.mean()),
            latent_gain=float(zo.bb_rmsd_NCO.mean() - f.bb_rmsd_NCO.mean()),
        )
        print(f"  {ss}: n={ss_share[ss]['n']:5d}  full={ss_share[ss]['full']:.3f}  "
              f"class_mean={ss_share[ss]['class_mean']:.3f}  "
              f"zero={ss_share[ss]['zero']:.3f}  "
              f"latent_gain={ss_share[ss]['latent_gain']:.3f} A  "
              f"share={ss_share[ss]['backbone_share']:+.3f}")
    meta["by_secondary_structure"] = ss_share

    Path(a.meta).write_text(json.dumps(meta, indent=1, default=str))
    print(f"\nwrote {a.meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
