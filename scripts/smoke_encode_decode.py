#!/usr/bin/env python
"""T0 smoke test: encode, decode, and verify every architectural fact.

Each check is a claim the plan says to confirm before relying on it. The
script prints a table and exits non-zero if any hard check fails, so it can be
used as a gate.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from laprot.constants import AA_INDEX, ATOM37_INDEX
from latentrot import dataset as D
from latentrot import rotamers as R
from latentrot.model import Model, ca_nm, centred_native, checkpoint_sha256

# Five chains picked only for being small, monomeric, high resolution and
# outside the training set; they are not part of any measurement.
DEFAULT_PDBS = ["1UBQ", "2IGD", "1CSP", "1PGA", "5PTI"]


def one(ae: Model, pdb_path: Path) -> dict:
    st = D.load_chain(pdb_path)
    coords, mask, resname = st["coords"], st["mask"], st["resname"]
    aatype = np.array([AA_INDEX[r] for r in resname])

    enc = ae.encode(coords, mask, aatype, st["resseq"])
    z = enc["mean"]
    ca = ca_nm(coords)
    dec = ae.decode_full(z, ca)

    native = centred_native(coords)
    both = mask & dec["atom_mask"]
    per_atom = np.linalg.norm(dec["coords_ang"][both] - native[both], axis=-1)

    # Calpha is copied, not predicted: check it bit-for-bit, in nm.
    ca_out = dec["coords_ang"][:, ATOM37_INDEX["CA"], :] * 0.1
    ca_err = float(np.abs(ca_out - ca).max())

    # Forced-sequence decoding must leave coordinates untouched.
    dec_f = ae.decode_full(z, ca, force_aatype=aatype)
    coord_delta = float(np.abs(dec_f["coords_ang"] - dec["coords_ang"]).max())

    # Sequence recovery is reported over residues whose side chain is actually
    # present. A crystal structure routinely has disordered side chains with
    # zero atoms modelled; the encoder sees a bare backbone there and decodes
    # ALA, which is the right answer to the question it was asked. Scoring
    # those as errors would measure the crystallography, not the model.
    full = R.sidechain_complete(mask, resname) | np.array(
        [r in ("ALA", "GLY") for r in resname])

    chi_n = R.label(native, mask, resname)
    chi_d = R.label(dec["coords_ang"], both, resname)
    leu = resname == "LEU"
    ok1 = ~np.isnan(chi_n["chi"][:, 0]) & ~np.isnan(chi_d["chi"][:, 0])

    return dict(
        pdb=pdb_path.stem, L=len(resname),
        seq_recovery=float((dec["aatype"] == aatype)[full].mean()),
        seq_recovery_all=float((dec["aatype"] == aatype).mean()),
        n_sc_missing=int((~full).sum()),
        all_atom_rmsd=float(np.sqrt((per_atom ** 2).mean())),
        chi1_mae=float(np.nanmean(R.circ_dist(chi_d["chi"][ok1, 0],
                                              chi_n["chi"][ok1, 0]))),
        n_leu=int(leu.sum()),
        leu_rotamer_match=float(
            (chi_d["rotamer"][leu] == chi_n["rotamer"][leu]).mean()) if leu.any() else np.nan,
        ca_max_err_nm=ca_err,
        forced_seq_coord_delta=coord_delta,
        latent_dim=int(z.shape[1]),
        z_abs_max=float(np.abs(z).max()),
        log_scale_mean=float(enc["log_scale"].mean()),
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/AE1_ucond_512.ckpt")
    p.add_argument("--pdbs", nargs="*", default=DEFAULT_PDBS)
    p.add_argument("--dir", default="data/pdb")
    a = p.parse_args()

    print(f"checkpoint sha256 = {checkpoint_sha256(a.ckpt)}")
    ae = Model(a.ckpt)

    rows = []
    for pid in a.pdbs:
        rows.append(one(ae, D.download_pdb(pid, a.dir)))

    hdr = ["pdb", "L", "n_sc_missing", "seq_recovery", "seq_recovery_all",
           "all_atom_rmsd", "chi1_mae", "n_leu", "leu_rotamer_match",
           "ca_max_err_nm", "forced_seq_coord_delta"]
    w = [6, 4, 13, 13, 17, 14, 9, 6, 18, 14, 22]
    print("".join(h.rjust(x) for h, x in zip(hdr, w)))
    for r in rows:
        print("".join(
            (f"{r[h]:.4g}" if isinstance(r[h], float) else str(r[h])).rjust(x)
            for h, x in zip(hdr, w)))

    checks = {
        "latent dim is 8": all(r["latent_dim"] == 8 for r in rows),
        "sequence recovery == 1.0 where the side chain is present":
            all(r["seq_recovery"] == 1.0 for r in rows),
        "all-atom RMSD < 0.3 A": all(r["all_atom_rmsd"] < 0.3 for r in rows),
        "chi1 MAE < 10 deg": all(r["chi1_mae"] < 10 for r in rows),
        "Ca copied exactly (< 1e-5 nm)": all(r["ca_max_err_nm"] < 1e-5 for r in rows),
        "forced sequence leaves coords identical":
            all(r["forced_seq_coord_delta"] == 0.0 for r in rows),
    }
    print()
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
