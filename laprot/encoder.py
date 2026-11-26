"""Wrapper around La-Proteina's partial autoencoder.

Only the autoencoder is needed: the encoder maps an all-atom structure to a
per-residue 8-d latent, the decoder maps (latent, Ca) back to all-atom.

Two things matter for faithfulness and are easy to get wrong:
  * the encoder consumes coordinates in NANOMETRES, centred on the Ca centroid,
    while the Angstrom `coords` entry feeds only the rotation-invariant torsion
    features and is deliberately left uncentred (as in the training transforms);
  * `residue_type` indices follow OpenFold's `restype_order`, which
    `laprot.constants.AA_INDEX` reproduces exactly (verified against the
    vendored openfold).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent / "vendor" / "la-proteina"
SHIMS = Path(__file__).resolve().parent.parent / "vendor" / "shims"
LATENT_DIM = 8


def _add_paths() -> None:
    for p in (str(SHIMS), str(REPO)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _load_checkpoint_note() -> None:
    """Why this loads with `weights_only=False`.

    torch >= 2.6 defaults to the restricted unpickler, which cannot load this
    checkpoint at all: Lightning stored a `collections.defaultdict` inside
    `hyper_parameters`, and the restricted unpickler refuses SETITEM on it
    regardless of which globals are allowlisted. The file's integrity is
    established instead by checking its SHA-256 against the digest NGC
    publishes for the blob (see README), which is the check that actually
    matters here.
    """


def build_batch(coords_ang, atom_mask, aatype, resseq=None, device="cpu") -> dict:
    """Assemble the encoder's batch dict for a single protein.

    coords_ang: (L, 37, 3) Angstrom, NaN or anything where absent
    atom_mask:  (L, 37) bool, which atom37 slots really exist
    aatype:     (L,) int in 0..19, OpenFold restype_order
    resseq:     (L,) residue numbers; torsions are zeroed across numbering gaps
    """
    coords = torch.as_tensor(np.nan_to_num(coords_ang, nan=0.0),
                             dtype=torch.float32, device=device)[None]
    mask = torch.as_tensor(np.asarray(atom_mask), dtype=torch.bool, device=device)[None]
    coords = coords * mask[..., None]

    # nm, then centre on the Ca centroid exactly as CenterStructureTransform does
    coords_nm = coords * 0.1
    coords_nm = coords_nm - coords_nm[:, :, 1, :].mean(dim=1, keepdim=True)[:, :, None, :]

    L = coords.shape[1]
    if resseq is None:
        resseq = np.arange(1, L + 1)
    batch = {
        "coords": coords,                                    # Angstrom, uncentred
        "coords_nm": coords_nm * mask[..., None],            # nm, Ca-centred
        "coord_mask": mask,
        "residue_type": torch.as_tensor(np.asarray(aatype), dtype=torch.long,
                                        device=device)[None],
        "residue_pdb_idx": torch.as_tensor(np.asarray(resseq), dtype=torch.long,
                                           device=device)[None],
        # b=1, so nothing is padding: every residue is real.
        "mask_dict": {
            "coords": torch.ones(1, L, 37, 3, dtype=torch.bool, device=device),
            "residue_type": torch.ones(1, L, dtype=torch.bool, device=device),
        },
    }
    return batch


class Autoencoder:
    """La-Proteina AE1. Deterministic latents by default (the posterior mean)."""

    def __init__(self, ckpt: str | Path, device: str = "cpu"):
        _add_paths()
        from proteinfoundation.partial_autoencoder.autoencoder import AutoEncoder

        self.device = device
        store = Path(ckpt).resolve().parent / "_ae_tmp"
        self.model = AutoEncoder.load_from_checkpoint(
            str(ckpt), map_location=device, strict=False, store_dir=str(store),
            weights_only=False)  # see _load_checkpoint_note
        self.model.eval().to(device)
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode(self, coords_ang, atom_mask, aatype, resseq=None) -> dict:
        """-> dict of (L, 8) arrays: `mean`, `log_scale`, `z_latent` (sampled)."""
        batch = build_batch(coords_ang, atom_mask, aatype, resseq, self.device)
        out = self.model.encode(batch)
        return {k: v[0].float().cpu().numpy() for k, v in out.items()}

    @torch.no_grad()
    def decode(self, z, ca_nm) -> dict:
        """Latents + Ca (nm) -> all-atom structure and sequence.

        `z` is (L, 8) or (B, L, 8); the Ca trace is shared across the batch.
        Batching matters for steering, where only one residue's latent changes
        across many doses, so the rest of the forward pass is identical work.
        """
        z = np.asarray(z)
        batched = z.ndim == 3
        z = torch.as_tensor(z, dtype=torch.float32, device=self.device)
        if not batched:
            z = z[None]
        B, L = z.shape[0], z.shape[1]
        ca = torch.as_tensor(np.asarray(ca_nm), dtype=torch.float32,
                             device=self.device).expand(B, L, 3).contiguous()
        mask = torch.ones(B, L, dtype=torch.bool, device=self.device)
        out = self.model.decode(z_latent=z, ca_coors_nm=ca, mask=mask)
        res = {
            "coords_ang": out["coors_nm"].cpu().numpy() * 10.0,
            "aatype": out["residue_type"].cpu().numpy(),
            "atom_mask": out["atom_mask"].bool().cpu().numpy(),
        }
        return res if batched else {k: v[0] for k, v in res.items()}
