#!/usr/bin/env python
"""Score an AE2 checkpoint the way this project scores AE1.

The metrics and their conventions are `laprot.recon.roundtrip`'s, so the
numbers are directly comparable to the README's reproduction of La-Proteina
(0.064 A all-atom RMSD, 1.0000 sequence recovery, 2.15 deg chi1 MAE):

  * chi angles are recomputed from the DECODED coordinates using the TRUE
    residue identities, so a chi error is a geometry error and never a
    mislabelled atom, and pi-periodic angles are folded;
  * everything reported is a dihedral, a within-residue RMSD or an identity,
    all rotation-invariant, which is what makes `--rotate` directly
    comparable with no alignment step;
  * full proteins, never crops, so nothing is scored on a context it would
    not have at inference.

    python scripts/ae2_eval.py --ckpt checkpoints/ae2/pilot_local.pt --n 60
    python scripts/ae2_eval.py --ae1 --n 60          # the reference ceiling
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from laprot.ae2.data import Cache, collate
from laprot.ae2.model import AE2, AEConfig, n_params
from laprot.circular import angle_error
from laprot.constants import AA3, CHI_PI_PERIODIC
from laprot.features import backbone_torsions, chi_angles
from laprot.ae2.atoms import RESTYPE_ATOM37_MASK
from laprot.constants import ATOM37 as _ATOM37

_BB = {"N", "CA", "C", "O"}
ATOM_CLASS = np.array(["bb" if a in _BB else ("cb" if a == "CB" else "sc")
                       for a in _ATOM37])

I_CA = 1


def load(ckpt: Path, device: str, weights: str = "auto") -> tuple[AE2, dict]:
    """Load a checkpoint's raw or EMA weights.

    `auto` follows the flag the trainer stored, which it chose by validation
    LOSS. That is not the same as choosing by RMSD: the loss carries KL and
    sequence terms, and the two differ markedly between raw and EMA weights.
    Observed on FRESH at step 80,000 -- raw had the lower loss and was
    therefore marked as the better model, while its RMSD was 0.16895 A against
    the EMA's 0.14415 A. Reporting `auto` there would have understated the
    result by 17% for no reason other than a selection criterion mismatch.

    So `ema` and `raw` are explicit, and the honest way to report a final
    number is to score both and say which was used.
    """
    blob = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = AEConfig(**blob["cfg"])
    model = AE2(cfg).to(device)
    model.load_state_dict(blob["model"])
    use_ema = {"auto": blob.get("use_ema", True), "ema": True,
               "raw": False}[weights]
    if use_ema:
        if not blob.get("ema"):
            raise SystemExit("--weights ema asked for, but this checkpoint "
                             "stores no EMA shadow")
        model.load_state_dict({k: v.to(device) for k, v in blob["ema"].items()},
                              strict=False)
    model.eval()
    blob["weights_used"] = "ema" if use_ema else "raw"
    return model, blob


def per_protein_rows(coords_ang_true, mask, resname, resseq, rec_ang, dec_aatype,
                     aatype, plddt, pid) -> pd.DataFrame:
    """One row per residue: RMSD, identity, chi and backbone errors."""
    both = mask & np.ones_like(mask)
    per_res = np.full(len(resname), np.nan)
    for i in range(len(resname)):
        m = mask[i]
        if m.any():
            per_res[i] = np.sqrt(((rec_ang[i, m] - coords_ang_true[i, m]) ** 2)
                                 .sum(-1).mean())
    chi_t = chi_angles(coords_ang_true, mask, resname)
    chi_r = chi_angles(rec_ang, mask, resname)
    bb_t = backbone_torsions(coords_ang_true, mask, resseq)
    bb_r = backbone_torsions(rec_ang, mask, resseq)
    out = pd.DataFrame(dict(
        pid=pid, resi=np.arange(len(resname)), aa3=resname, plddt=plddt,
        n_atoms=mask.sum(1), res_rmsd=per_res,
        sq_dev=[((rec_ang[i, mask[i]] - coords_ang_true[i, mask[i]]) ** 2).sum(-1).sum()
                for i in range(len(resname))],
        seq_ok=dec_aatype == aatype,
    ))
    for k in range(4):
        period = np.array([180.0 if k in CHI_PI_PERIODIC.get(r, []) else 360.0
                           for r in resname])
        out[f"chi{k+1}_err"] = np.abs(angle_error(chi_r[:, k], chi_t[:, k], period))
    for a in ("phi", "psi"):
        out[f"{a}_err"] = np.abs(angle_error(bb_r[a], bb_t[a], 360.0))
    return out


def summarise(df: pd.DataFrame) -> dict:
    """All-atom RMSD is pooled over ATOMS, not averaged over residues.

    Averaging per-residue RMSDs weights a glycine the same as a tryptophan
    and is not the quantity the README quotes.
    """
    rmsd = float(np.sqrt(df["sq_dev"].sum() / df["n_atoms"].sum()))
    return dict(
        n_proteins=int(df["pid"].nunique()), n_residues=int(len(df)),
        rmsd_A=rmsd,
        res_rmsd_median_A=float(df["res_rmsd"].median()),
        seq_recovery=float(df["seq_ok"].mean()),
        chi1_mae_deg=float(df["chi1_err"].mean()),
        chi1_median_deg=float(df["chi1_err"].median()),
        chi2_mae_deg=float(df["chi2_err"].mean()),
        phi_mae_deg=float(df["phi_err"].mean()),
        psi_mae_deg=float(df["psi_err"].mean()),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--ae1", action="store_true", help="score La-Proteina AE1 instead")
    ap.add_argument("--ae1-ckpt", type=Path, default=Path("checkpoints/AE1_ucond_512.ckpt"))
    ap.add_argument("--cache", type=Path, default=Path("data/ae2_cache.npz"))
    ap.add_argument("--n", type=int, default=60, help="held-out proteins to score")
    ap.add_argument("--max-len", type=int, default=320)
    ap.add_argument("--rotate", action="store_true", help="random global rotation first")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--label", default=None)
    ap.add_argument("--weights", choices=("auto", "ema", "raw"), default="auto",
                    help="which weights to score; auto follows the trainer's "
                         "loss-based flag, which can pick the worse-RMSD model")
    args = ap.parse_args()

    val = Cache(args.cache, "val")
    rng = np.random.default_rng(args.seed)
    keep = [i for i in range(len(val)) if val.lengths[i] <= args.max_len]
    pick = rng.choice(keep, size=min(args.n, len(keep)), replace=False)

    if args.ae1:
        from laprot.encoder import Autoencoder
        ae1 = Autoencoder(str(args.ae1_ckpt), device="cpu")
        model = None
        label = args.label or "AE1"
        params = sum(p.numel() for p in ae1.model.parameters())
    else:
        model, blob = load(args.ckpt, args.device, args.weights)
        label = args.label or args.ckpt.stem
        params = n_params(model)

    frames, t0 = [], time.time()
    cls_sq = {c: 0.0 for c in ("bb", "cb", "sc")}
    cls_n = {c: 0 for c in ("bb", "cb", "sc")}
    for j, i in enumerate(pick, 1):
        p = val.protein(int(i))
        coords = p["coords"].astype(np.float64)
        if args.rotate:
            q = rng.normal(size=(3, 3))
            Q, _ = np.linalg.qr(q)
            Q = Q * np.sign(np.linalg.det(Q))
            coords = coords @ Q.T
        # Score only atoms the residue type has: OXT is real but no decoder
        # can emit it, and it otherwise swamps the pooled RMSD (see
        # `laprot.ae2.atoms`).
        mask = (p["mask"] & p["mask"][:, I_CA][:, None]
                & RESTYPE_ATOM37_MASK[np.clip(p["aatype"], 0, 20)])
        keep_res = p["mask"][:, I_CA]
        resname = np.array([AA3[a] for a in p["aatype"]], dtype=object)

        if args.ae1:
            z = ae1.encode(coords, p["mask"], p["aatype"], p["resseq"])["mean"]
            ca_nm = coords[:, I_CA, :] * 0.1
            ca_nm = ca_nm - ca_nm.mean(0)
            dec = ae1.decode(z, ca_nm)
            rec = dec["coords_ang"]
            dec_aa = dec["aatype"]
            true_c = np.nan_to_num(coords) - coords[:, I_CA, :].mean(0)
        else:
            item = dict(p, coords=coords.astype(np.float32))
            b = collate([item], device=args.device)
            with torch.no_grad():
                enc, d = model(b, sample=False)
            rec = d["coords_nm"][0].cpu().numpy().astype(np.float64) * 10.0
            dec_aa = d["seq_logits"][0].argmax(-1).cpu().numpy()
            true_c = b["coords_nm"][0].cpu().numpy().astype(np.float64) * 10.0

        rows = per_protein_rows(true_c, mask, resname, p["resseq"], rec, dec_aa,
                                p["aatype"], p["plddt"], p["pid"])
        frames.append(rows[keep_res])
        d2 = ((rec - true_c) ** 2).sum(-1)
        for c in ("bb", "cb", "sc"):
            sel = mask & (ATOM_CLASS[None, :] == c)
            cls_sq[c] += float(d2[sel].sum()); cls_n[c] += int(sel.sum())
        if j % 20 == 0:
            print(f"  {j}/{len(pick)}", flush=True)

    df = pd.concat(frames, ignore_index=True)
    s = summarise(df)
    # Where the error is, by atom class. This is the budget that says whether
    # a remaining gap is a backbone problem or a side-chain problem; AE1 sits
    # at bb 0.0602 / cb 0.0604 / sc 0.0991 A (PREREG-ae2.md).
    for c in ("bb", "cb", "sc"):
        s[f"rmsd_{c}_A"] = float(np.sqrt(cls_sq[c] / max(cls_n[c], 1)))
        s[f"frac_{c}"] = cls_n[c] / max(sum(cls_n.values()), 1)
    s.update(label=label, params=params, rotated=bool(args.rotate),
             eval_secs=round(time.time() - t0, 1))
    print(json.dumps(s, indent=2))
    out = args.out or Path("results/ae2") / f"eval_{label}{'_rot' if args.rotate else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(s, indent=2))
    df.to_parquet(out.with_suffix(".parquet"))


if __name__ == "__main__":
    main()
