#!/usr/bin/env python
"""T8: read out and analyse shadow atoms.

The decoder's coordinate head emits all 37 atom37 slots and the identity head
only selects among them, so every decode already contains a gamma position for
residue types the residue is not. atom37 puts those gammas in *different*
slots --- CG, CG1, OG, OG1, SG --- so they are free to disagree about chi1, and
whether they do is the question.

Step 1 is a hard gate: if the coordinate head masked internally, the whole task
would be ill-posed and the plan says to stop and report rather than
reconstruct the shadows some other way. The gate is checked numerically against
the live model here, not inferred from reading the source.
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

from laprot.circular import circ_mean, circ_std
from laprot.constants import AA3, AA_INDEX
from latentrot import dataset as D
from latentrot import rotamers as R
from latentrot import shadow as S
from latentrot.io import write_table
from latentrot.model import Model, ca_nm, centred_native, checkpoint_sha256
from latentrot.steer import edited_latents

from laprot.constants import ATOM37_INDEX

AA_CB = ATOM37_INDEX["CB"]

CHI1_SLOTS = list(S.SHADOW_CHI1_GROUPS)
CHI2_SLOTS = list(S.SHADOW_CHI2_GROUPS)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--chains", default="data/chains.parquet")
    p.add_argument("--ckpt", default="checkpoints/AE1_ucond_512.ckpt")
    p.add_argument("--cache", default="cache/latents")
    p.add_argument("--ceiling", default="results/ceiling.parquet")
    p.add_argument("--directions", default="results/probes/directions.json")
    p.add_argument("--aa", default="LEU")
    p.add_argument("--n-chains", type=int, default=0)
    p.add_argument("--operating-alpha", type=float, default=4.92,
                   help="T3's headline dose for the canonical LEU direction")
    p.add_argument("--steer-residues", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-perm", type=int, default=200,
                   help="permutation null for the across-slot agreement")
    p.add_argument("--per-chain-other", type=int, default=12,
                   help="residues of OTHER types sampled per chain, so that "
                        "step 4's native-slot population covers every gamma "
                        "slot and not only CG")
    p.add_argument("--out", default="results/shadow.parquet")
    p.add_argument("--meta", default="results/shadow_meta.json")
    a = p.parse_args()

    chains = pd.read_parquet(a.chains)
    if a.n_chains:
        chains = chains.head(a.n_chains)
    ae = Model(a.ckpt)
    cfg = dict(seed=a.seed, ckpt=a.ckpt, ckpt_sha256=checkpoint_sha256(a.ckpt),
               aa=a.aa, n_chains=len(chains), operating_alpha=a.operating_alpha,
               chi1_slots=CHI1_SLOTS, chi2_slots=CHI2_SLOTS,
               note="shadow-atom readout; one row per (residue, slot, condition)")

    # ---------------------------------------------------------------- step 1
    print("=== T8 step 1: the gate")
    first = chains.iloc[0]
    st0 = D.load_chain(first.path, first.chain)
    aat0 = np.array([AA_INDEX[r] for r in st0["resname"]])
    z0 = ae.encode(st0["coords"], st0["mask"], aat0, st0["resseq"])["mean"]
    gate = S.gate_report(ae, z0, ca_nm(st0["coords"]))
    print(json.dumps(gate, indent=1))
    if not gate["passed"]:
        print("\nGATE FAILED: the coordinate head does not emit an unmasked "
              "[L, 37, 3] tensor, or identity enters the coordinates. T8's "
              "premise does not hold and the task must be redesigned, not "
              "worked around. Stopping, as the plan requires.")
        Path(a.meta).write_text(json.dumps(dict(gate=gate, config=cfg), indent=1))
        return 2
    print("gate passed\n")

    # ---------------------------------------------------------------- steps 2-4
    rows = []
    dirs = json.load(open(a.directions))
    pick = [d for d in dirs
            if d["frame"] == "canonical" and d["kind"] == "d_raw_mean"
            and d["aa"] == a.aa]
    # the dominant transition, ranked by min(n_src, n_dst) as T5/T6 do, so the
    # cross-check runs on the same direction the headline result used
    pick = [d for d in pick if d["source_rotamer"] != "outlier"
            and d["target_rotamer"] != "outlier"]
    pick.sort(key=lambda d: -min(d["n_src"], d["n_dst"]))
    if not pick:
        raise SystemExit("no canonical d_raw_mean direction found for " + a.aa)
    head = pick[0]
    d_vec = np.array(head["direction"], dtype=float)
    d_scale = float(head["latent_scale"])
    print(f"=== steps 2-4: unedited shadow readout "
          f"(steer direction {head['direction_id']})")

    t0 = time.time()
    n_steer = 0
    sep_parts = []
    for ci, (_, ch) in enumerate(chains.iterrows()):
        cpath = Path(a.cache) / f"{ch.pdb_id}_{ch.chain}.npz"
        if not cpath.exists():
            continue
        cache = np.load(cpath, allow_pickle=True)
        try:
            st = D.load_chain(ch.path, ch.chain)
        except Exception as exc:
            print(f"  skip {ch.pdb_id}_{ch.chain}: {exc!r}"[:140])
            continue
        coords, mask, resname = st["coords"], st["mask"], st["resname"]
        native = centred_native(coords)
        ca = ca_nm(coords)
        z = cache["z"]
        targets = np.flatnonzero(cache["target"] & (resname == a.aa))
        if not len(targets):
            continue

        # Step 4 asks whether each gamma slot sits at ITS OWN covalent radius.
        # Answering that for OG, OG1, SG and CG1 needs residues whose decoded
        # type owns those slots, so a capped sample of other types rides along
        # on the same decode at no extra cost. Steps 2-3 stay restricted to
        # `--aa`, because the across-slot agreement is a statement about one
        # type's residues and pooling types would confound it with composition.
        rng_ch = np.random.default_rng(a.seed + ci)
        own_slots = {aa_: s_ for s_, tt in S.SHADOW_CHI1_GROUPS.items()
                     for aa_ in tt}
        other = [i for i in range(len(resname))
                 if resname[i] != a.aa and resname[i] in own_slots
                 and mask[i, AA_CB] and R.sidechain_complete(
                     mask[i:i + 1], resname[i:i + 1])[0]]
        if len(other) > a.per_chain_other:
            other = list(rng_ch.choice(other, a.per_chain_other, replace=False))

        # --- unedited, global frame
        dec = ae.decode_full(z, ca)
        nat_chi = R.label(coords, mask, resname)["chi"]

        def record(dc, cond, alpha, frame, resi_list, rot_idx_map=None):
            sh = S.shadow_chi(dc["coords_ang"])
            rad = S.gamma_radii(dc["coords_ang"])
            dec_aa = np.array([AA3[k] for k in dc["aatype"]])
            for i in resi_list:
                m1 = np.array([sh["chi1"][s][i] for s in CHI1_SLOTS])
                sd = float(circ_std(m1))
                mn = float(circ_mean(m1))
                for s in CHI1_SLOTS:
                    rows.append(dict(
                        pdb_id=ch.pdb_id, chain=ch.chain, resi=int(i),
                        resseq=int(st["resseq"][i]), native_aa=resname[i],
                        decoded_aa=dec_aa[i], condition=cond, frame=frame,
                        direction_id=(head["direction_id"] if cond != "reconstruction"
                                      else "none"),
                        step=float(alpha), alpha=float(alpha), seed=a.seed,
                        shadow_slot=s,
                        shadow_type="|".join(S.SHADOW_CHI1_GROUPS[s]),
                        shadow_chi1=float(sh["chi1"][s][i]),
                        shadow_chi2=float(
                            sh["chi2"].get(f"{s}-CD1", np.full(len(resname), np.nan))[i]
                            if s in ("CG", "CG1") else np.nan),
                        shadow_bond_len=float(rad[s][i]),
                        shadow_circ_sd=sd, shadow_circ_mean=mn,
                        shadow_agrees=bool(sd < S.SHADOW_AGREEMENT_LINE),
                        shadow_n_slots=len(CHI1_SLOTS),
                        chi1_native=float(nat_chi[i, 0]),
                        chi2_native=float(nat_chi[i, 1]),
                        native_rotamer=cache["rotamer"][i] if "rotamer" in cache.files
                        else "", gate_passed=True,
                    ))

        record(dec, "reconstruction", 0.0, "global", targets)
        sep_parts.append(S.slot_separation(dec["coords_ang"], targets))
        if other:
            record(dec, "reconstruction_other", 0.0, "global",
                   [int(i) for i in other])

        # --- step 5: the steering cross-check, canonical frame, operating dose
        rot_idx = list(cache["rot_idx"])
        for i in targets:
            if n_steer >= a.steer_residues or i not in rot_idx:
                continue
            k = rot_idx.index(i)
            Zrot = cache["rot_Z"][k]
            for alpha in (0.0, a.operating_alpha):
                Zb = edited_latents(Zrot, int(i), d_vec, np.array([alpha]), d_scale)
                dc = ae.decode_full(Zb[0], ca)
                record(dc, "edit" if alpha else "canon_reconstruction",
                       alpha, "canonical", [int(i)])
            n_steer += 1

        if (ci + 1) % 20 == 0:
            el = time.time() - t0
            print(f"  {ci+1}/{len(chains)} chains, {len(rows)} rows, "
                  f"{n_steer} steered, {el:.0f}s")

    # pool the per-chain slot-separation summaries, weighted by residue count
    tot = sum(p["n"] for p in sep_parts) or 1
    sep_acc = dict(
        n=tot,
        mean_pairwise=float(sum(p["mean_pairwise"] * p["n"] for p in sep_parts) / tot),
        pairs={k: dict(mean=float(sum(p["pairs"][k]["mean"] * p["n"]
                                      for p in sep_parts) / tot),
                       min=float(min(p["pairs"][k]["min"] for p in sep_parts)),
                       max=float(max(p["pairs"][k]["max"] for p in sep_parts)))
               for k in sep_parts[0]["pairs"]} if sep_parts else {},
        radius_from_cb={s_: float(sum(p["radius_from_cb"][s_] * p["n"]
                                      for p in sep_parts) / tot)
                        for s_ in sep_parts[0]["radius_from_cb"]} if sep_parts else {},
    )

    df = pd.DataFrame(rows)
    write_table(df, a.out, cfg)
    print(f"\nwrote {a.out}: {len(df)} rows "
          f"({df.resi.groupby([df.pdb_id, df.resi]).ngroups} residue-instances)")

    # ------------------------------------------------------- summaries
    meta = dict(gate=gate, config=cfg, direction=head)
    per_res = (df[df.condition == "reconstruction"]
               .drop_duplicates(["pdb_id", "chain", "resi"]))
    meta["headline_global"] = dict(
        n=int(len(per_res)),
        median_circ_sd=float(per_res.shadow_circ_sd.median()),
        mean_circ_sd=float(per_res.shadow_circ_sd.mean()),
        q25=float(per_res.shadow_circ_sd.quantile(.25)),
        q75=float(per_res.shadow_circ_sd.quantile(.75)),
        frac_below_line=float(per_res.shadow_agrees.mean()),
        line=float(S.SHADOW_AGREEMENT_LINE),
        verdict=("type-agnostic" if per_res.shadow_circ_sd.median()
                 < S.SHADOW_AGREEMENT_LINE else "type-conditional"),
    )
    rec = df[df.condition == "reconstruction"]
    rec_all = df[df.condition.isin(["reconstruction", "reconstruction_other"])]
    wide = rec.pivot_table(index=["pdb_id", "chain", "resi"],
                           columns="shadow_slot",
                           values=["shadow_chi1", "shadow_bond_len"])
    chi_by_slot = {s: wide["shadow_chi1"][s].to_numpy() for s in CHI1_SLOTS}
    rad_by_slot = {s: wide["shadow_bond_len"][s].to_numpy() for s in CHI1_SLOTS}
    # which gamma slot belongs to the residue the decoder actually emitted ---
    # step 4 is only interpretable with the two populations kept apart
    dec_aa = (rec.drop_duplicates(["pdb_id", "chain", "resi"])
              .set_index(["pdb_id", "chain", "resi"])
              .loc[wide.index, "decoded_aa"].to_numpy())
    slot_of = {aa: s for s, types in S.SHADOW_CHI1_GROUPS.items() for aa in types}
    native_slot = np.array([slot_of.get(aa, "") for aa in dec_aa])

    meta["agreement"] = {k: v for k, v in
                         S.agreement(chi_by_slot, n_perm=a.n_perm,
                                     seed=a.seed).items()
                         if k not in ("circ_sd", "circ_mean")}
    meta["pairwise_offsets"] = S.pairwise_slot_offsets(chi_by_slot)
    # agreement (steps 2-3) on `--aa` only; the radius diagnostic (step 4) on
    # every sampled type, so each slot has a native population of its own
    wide_all = rec_all.pivot_table(index=["pdb_id", "chain", "resi"],
                                   columns="shadow_slot",
                                   values="shadow_bond_len")
    dec_all = (rec_all.drop_duplicates(["pdb_id", "chain", "resi"])
               .set_index(["pdb_id", "chain", "resi"])
               .loc[wide_all.index, "decoded_aa"].to_numpy())
    native_all = np.array([slot_of.get(aa, "") for aa in dec_all])
    meta["radius_diagnostic"] = S.radius_diagnostic(
        {s: wide_all[s].to_numpy() for s in CHI1_SLOTS}, native_all)
    meta["radius_diagnostic_leu_only"] = S.radius_diagnostic(
        rad_by_slot, native_slot)
    meta["native_slot_counts"] = {k: int(v) for k, v in
                                   pd.Series(native_all).value_counts().items()}
    meta["slot_separation"] = sep_acc
    # per-slot agreement with the NATIVE chi1 of the real residue type
    meta["vs_native_chi1"] = {
        s: dict(n=int(len(g)),
                circ_mean_err=float(circ_mean(g.shadow_chi1 - g.chi1_native)),
                circ_sd_err=float(circ_std(g.shadow_chi1 - g.chi1_native)),
                mae=float(np.nanmean(np.abs(
                    ((g.shadow_chi1 - g.chi1_native + 180) % 360) - 180))))
        for s, g in rec.groupby("shadow_slot")}
    ed = df[df.condition == "edit"]
    base = df[df.condition == "canon_reconstruction"]
    if len(ed) and len(base):
        key = ["pdb_id", "chain", "resi", "shadow_slot"]
        j = base.merge(ed, on=key, suffixes=("_0", "_a"))
        meta["steering_crosscheck"] = {
            s: dict(n=int(len(g)),
                    mean_shift_deg=float(circ_mean(g.shadow_chi1_a - g.shadow_chi1_0)),
                    sd_shift_deg=float(circ_std(g.shadow_chi1_a - g.shadow_chi1_0)),
                    frac_moved_over_60=float(np.mean(np.abs(
                        ((g.shadow_chi1_a - g.shadow_chi1_0 + 180) % 360) - 180) > 60)))
            for s, g in j.groupby("shadow_slot")}
        meta["steering_crosscheck"]["n_residues"] = int(
            j.drop_duplicates(["pdb_id", "resi"]).shape[0])
        meta["steering_crosscheck"]["operating_alpha"] = a.operating_alpha
    Path(a.meta).write_text(json.dumps(meta, indent=1, default=str))
    print(f"wrote {a.meta}")
    print(f"\nheadline: median across-slot circular SD of shadow chi1 = "
          f"{meta['headline_global']['median_circ_sd']:.1f} deg "
          f"({meta['headline_global']['verdict']}, line = 15 deg)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
