"""Autoencoder access, with the two things T0 needed that the base wrapper lacks.

`laprot.encoder.Autoencoder` (Part A, validated against the paper's reported
fidelity) handles featurisation and the checkpoint. This module adds:

  * `seq_logits` on the way out, so identity can be reported as a margin and
    not only as an argmax;
  * `force_aatype`, the forced-sequence ablation T3 step 5 asks for.

The forced-sequence ablation needs no patch to La-Proteina, and the reason is
worth stating because it is a fact about the architecture rather than a
convenience. In `decoder.py:164-184` the coordinate head and the sequence head
are two independent linear maps off the same trunk representation:

    logits_out    = self.logit_linear(seqs)
    coors_flat_nm = self.struct_linear(seqs)

and `atom_mask = RESTYPE_ATOM37_MASK[argmax(logits_out)]`. So the decoded
sequence does not enter the coordinates at all --- it only selects which of
the 37 slots are declared to exist. Forcing a sequence is therefore exactly a
re-selection of slots on unchanged coordinates, and is bit-identical to what a
patched decoder with a supplied sequence would produce.

That also sharpens what the ablation can and cannot show. It separates "the
edit moved the atoms" from "the edit relabelled the residue and the atom set
followed". It does not create a decoder that was *told* the identity: this
decoder is never told, in training or at inference.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from laprot.encoder import Autoencoder as _Base
from laprot.encoder import build_batch

LATENT_DIM = 8


def checkpoint_sha256(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class Model(_Base):
    """AE1. Deterministic latents (posterior mean) unless `sample=True`."""

    @torch.no_grad()
    def decode_full(self, z, ca_nm, force_aatype=None) -> dict:
        """Decode, returning coordinates, logits, and both atom masks.

        z:            (L, 8) or (B, L, 8)
        ca_nm:        (L, 3) Calpha trace in nm, shared across the batch
        force_aatype: (L,) ints. When given, `atom_mask` is rebuilt from this
                      sequence instead of the decoded one. Coordinates are
                      untouched --- see the module docstring.

        Returns `coords_ang`, `aatype` (decoded argmax), `atom_mask`,
        `seq_logits`, and `atom_mask_decoded` (always the decoded-sequence
        mask, so the forced run can still report what the decoder believed).

        Unlike `AutoEncoder.decode`, coordinates are returned UNMASKED. The
        decoder emits all 37 slots whatever the sequence, and zeroing the
        absent ones would make `coords_ang` depend on `force_aatype` --- which
        would hide the very fact the ablation rests on, that the coordinate
        head is independent of the identity head. Every consumer indexes with
        `atom_mask`, so nothing needs the zeros.
        """
        z = np.asarray(z)
        batched = z.ndim == 3
        zt = torch.as_tensor(z, dtype=torch.float32, device=self.device)
        if not batched:
            zt = zt[None]
        B, L = zt.shape[0], zt.shape[1]
        ca = torch.as_tensor(np.asarray(ca_nm), dtype=torch.float32,
                             device=self.device).expand(B, L, 3).contiguous()
        mask = torch.ones(B, L, dtype=torch.bool, device=self.device)

        dec = self.model.decoder({"z_latent": zt, "ca_coors_nm": ca,
                                  "residue_mask": mask, "mask": mask})
        logits = dec["seq_logits"]
        aatype = torch.argmax(logits, dim=-1)
        from proteinfoundation.partial_autoencoder.decoder import get_atom_mask
        a37 = get_atom_mask(device=logits.device)          # [21, 37]
        am_dec = a37[aatype, :] & mask[..., None]
        if force_aatype is None:
            am = am_dec
        else:
            forced = torch.as_tensor(np.asarray(force_aatype), dtype=torch.long,
                                     device=self.device).expand(B, L)
            am = a37[forced, :] & mask[..., None]

        out = dict(
            coords_ang=(dec["coors_nm"] * 10.0).cpu().numpy(),
            aatype=aatype.cpu().numpy(),
            atom_mask=am.cpu().numpy().astype(bool),
            atom_mask_decoded=am_dec.cpu().numpy().astype(bool),
            seq_logits=logits.cpu().numpy(),
        )
        return out if batched else {k: v[0] for k, v in out.items()}


def ca_nm(coords_ang: np.ndarray) -> np.ndarray:
    """Calpha trace in nm, centred on its own centroid --- the decoder's input.

    Centring matches `CenterStructureTransform`, which is what the encoder
    sees, so an encode/decode round trip stays in one frame.
    """
    ca = coords_ang[:, 1, :] * 0.1
    return ca - ca.mean(0)


def centred_native(coords_ang: np.ndarray) -> np.ndarray:
    """Native atom37 coordinates in Angstrom, in the decoder's output frame."""
    return np.nan_to_num(coords_ang) - coords_ang[:, 1, :].mean(0)


__all__ = ["Model", "build_batch", "ca_nm", "centred_native",
           "checkpoint_sha256", "LATENT_DIM"]
