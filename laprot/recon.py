"""Round-trip reconstruction: the ground truth for what `z` actually contains.

A probe can only report what is *linearly* readable. Decoding tells us what is
present at all: run structure -> z -> structure and measure how well each
geometric property survives. The gap between the two is the finding -- a
property the decoder recovers but a linear probe cannot read is present but
nonlinearly embedded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .circular import angle_error
from .constants import AA_INDEX, CHI_ATOMS, CHI_PI_PERIODIC, THREE_TO_ONE
from .features import backbone_torsions, chi_angles, load_atom37


def roundtrip(ae, pdb_path, pid: str | None = None, R=None,
              with_z: bool = False) -> pd.DataFrame:
    """Encode then decode one structure; report per-residue recovery.

    Chi angles are recomputed from the decoded coordinates using the TRUE
    residue identities, so a chi error is a geometry error and never a
    mislabelled atom. Pi-periodic chi angles are compared modulo 180 degrees.

    `R` rotates the input structure first. Every quantity reported here is a
    dihedral, a within-residue RMSD or an identity, so all of them are
    rotation-invariant by construction -- which is what makes the rotated
    round-trip directly comparable to the unrotated one, with no alignment
    step. `with_z` attaches the latent itself as z0..z7.
    """
    st = load_atom37(pdb_path)
    coords, mask, resname = st["coords"], st["mask"], st["resname"]
    if R is not None:
        coords = coords @ np.asarray(R, dtype=float).T
    aatype = np.array([AA_INDEX[r] for r in resname])

    z = ae.encode(coords, mask, aatype, st["resseq"])["mean"]
    ca_nm = coords[:, 1, :] * 0.1
    ca_nm = ca_nm - ca_nm.mean(0)
    dec = ae.decode(z, ca_nm)

    # common frame: both centred on the Ca centroid
    true_c = np.nan_to_num(coords) - coords[:, 1, :].mean(0)
    rec = dec["coords_ang"]
    both = mask & dec["atom_mask"]

    chi_t = chi_angles(true_c, mask, resname)
    chi_r = chi_angles(rec, both, resname)
    bb_t = backbone_torsions(true_c, mask, st["resseq"])
    bb_r = backbone_torsions(rec, both, st["resseq"])

    per_res_rmsd = np.full(len(resname), np.nan)
    for i in range(len(resname)):
        m = both[i]
        if m.any():
            per_res_rmsd[i] = np.sqrt(((rec[i, m] - true_c[i, m]) ** 2).sum(-1).mean())

    out = pd.DataFrame(dict(
        pid=pid or str(pdb_path).split("/")[-1].split(".")[0],
        resi=np.arange(len(resname)),
        aa3=resname,
        aa=[THREE_TO_ONE[r] for r in resname],
        plddt=st["plddt"],
        n_atoms=both.sum(1),
        res_rmsd=per_res_rmsd,
        seq_ok=dec["aatype"] == aatype,
        n_chi=[len(CHI_ATOMS[r]) for r in resname],
    ))
    for k in range(4):
        period = np.array([180.0 if k in CHI_PI_PERIODIC.get(r, []) else 360.0
                           for r in resname])
        out[f"chi{k+1}_true"] = chi_t[:, k]
        out[f"chi{k+1}_dec"] = chi_r[:, k]
        out[f"chi{k+1}_err"] = np.abs(angle_error(chi_r[:, k], chi_t[:, k], period))
    for a in ("phi", "psi"):
        out[f"{a}_true"] = bb_t[a]
        out[f"{a}_err"] = np.abs(angle_error(bb_r[a], bb_t[a], 360.0))
    if with_z:
        for k in range(z.shape[1]):
            out[f"z{k}"] = z[:, k]
    return out


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Per-residue-type reconstruction quality, with chi1 as the headline.

    `n` counts every residue of the type; `n_chi1` counts only those with a
    chi1 at all. The distinction is not bookkeeping: pooling the per-type chi1
    errors with `n` as the weight divides by 609,906 residues while summing
    over the 519,772 that have a chi1 -- ALA and GLY have none -- which
    understates the pooled error by exactly their 14.8% share (2.15 deg
    reported as 1.85 deg). Weight chi1 and chi2 by `n_chi1`/`n_chi2`.
    """
    g = df.groupby("aa3")
    tab = pd.DataFrame(dict(
        n=g.size(),
        n_chi1=g.chi1_err.count(),
        n_chi2=g.chi2_err.count(),
        n_phi=g.phi_err.count(),
        n_psi=g.psi_err.count(),
        n_chi=g.n_chi.first(),
        seq_recovery=g.seq_ok.mean(),
        res_rmsd=g.res_rmsd.mean(),
        chi1_mae=g.chi1_err.mean(),
        chi1_within20=g.chi1_err.apply(
            lambda s: (s.dropna() < 20).mean() if s.notna().any() else np.nan),
        chi2_mae=g.chi2_err.mean(),
        phi_mae=g.phi_err.mean(),
        psi_mae=g.psi_err.mean(),
    ))
    return tab.reset_index()
