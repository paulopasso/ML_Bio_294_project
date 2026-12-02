"""T3: the edit-and-decode harness.

`z' = z + alpha * d` at one residue only, decode with Calpha held fixed, and
measure everything. Two frames are supported and both are run, because Part A
measured that this latent is frame-entangled:

  global     edit the latent as the encoder produced it, in whatever
             orientation the deposited structure happens to be in. This is the
             literal reading of the plan.
  canonical  edit the latent of the protein re-encoded so that the target
             residue has the identity backbone frame. A direction fitted in
             one global orientation is close to meaningless in another, so
             this is the variant expected to work --- and reporting both is
             what demonstrates that the frame, not the latent, was the
             obstacle.

The Calpha trace is held fixed by construction: the decoder adds
`ca_coors_nm` to every atom slot and zeroes slot 1 beforehand
(`decoder.py:173-176`), so Calpha is the input exactly. `metrics` asserts it
rather than trusting it.

Decoding is batched over the alpha grid. One residue's sweep is one decoder
call per chunk, because the only thing that differs between doses is eight
numbers at one position --- so the rest of the forward pass is identical work
that there is no reason to repeat.
"""
from __future__ import annotations

import numpy as np

from laprot.constants import AA3, AA_INDEX


def alpha_grid(n: int = 13, lo: float = 0.1, hi: float = 5.0,
               signed: bool = True) -> np.ndarray:
    """Geometric grid in units of the per-dimension latent std, both signs.

    The deliverable is a tradeoff curve, so the grid always includes 0 (the
    unedited reconstruction, which ties every sweep back to the T1 ceiling)
    and is geometric rather than linear, because the interesting behaviour is
    spread over an order of magnitude.
    """
    pos = np.geomspace(lo, hi, n)
    return np.concatenate([[0.0], pos, -pos]) if signed else np.concatenate([[0.0], pos])


def edited_latents(Z: np.ndarray, i: int, d: np.ndarray,
                   alphas: np.ndarray, scale: float) -> np.ndarray:
    """(B, L, 8) latents, one per alpha, differing only at residue i.

    `scale` converts alpha from latent-std units into raw latent units, so
    that a dose means the same thing for every direction and the
    norm-matched random control in T5 is matched by construction.
    """
    B = len(alphas)
    out = np.repeat(np.asarray(Z, dtype=np.float32)[None], B, axis=0)
    out[:, i, :] = Z[i] + np.asarray(alphas)[:, None] * (d * scale)[None, :]
    return out


class Harness:
    """Steer one residue and decode the whole alpha grid.

    Holds the structure, the latent matrix and the Calpha trace for one
    (chain, frame) pair; `sweep` is then called once per direction.
    """

    def __init__(self, model, Z, ca_nm, native_coords, native_mask,
                 native_resname, resseq, chunk: int = 14):
        self.m = model
        self.Z = np.asarray(Z, dtype=np.float32)
        self.ca = np.asarray(ca_nm, dtype=np.float32)
        self.nat = native_coords
        self.nat_mask = native_mask
        self.nat_resname = native_resname
        self.resseq = resseq
        self.chunk = chunk

    def decode_many(self, Zb, force_aatype=None):
        """Decode a (B, L, 8) stack in chunks; returns a list of per-dose dicts."""
        outs = []
        for k in range(0, len(Zb), self.chunk):
            part = Zb[k:k + self.chunk]
            dec = self.m.decode_full(part, self.ca, force_aatype=force_aatype)
            for b in range(len(part)):
                outs.append({kk: vv[b] for kk, vv in dec.items()})
        return outs

    def sweep(self, i: int, d: np.ndarray, alphas: np.ndarray, scale: float,
              force_native_seq: bool = False):
        """Decode residue i's edit at every alpha. Returns (alphas, decodes)."""
        Zb = edited_latents(self.Z, i, d, alphas, scale)
        forced = None
        if force_native_seq:
            forced = np.array([AA_INDEX[r] for r in self.nat_resname])
        return alphas, self.decode_many(Zb, force_aatype=forced)


def decoded_resname(aatype) -> np.ndarray:
    return np.array([AA3[k] for k in aatype])


def neighbour_sets(ca_ang: np.ndarray, i: int, seq_window: int = 4,
                   space_cut: float = 8.0):
    """Sequence-adjacent (+/-1..4) and spatially adjacent (<= 8 A Calpha) neighbours.

    The spatial set excludes the sequence set, so collateral damage reported
    as "spatial" is genuinely about 3D contacts and not about being next door.
    """
    L = len(ca_ang)
    seq = [j for j in range(max(0, i - seq_window), min(L, i + seq_window + 1))
           if j != i]
    dist = np.linalg.norm(ca_ang - ca_ang[i], axis=-1)
    space = [j for j in np.flatnonzero(dist <= space_cut)
             if j != i and j not in seq]
    return seq, space
