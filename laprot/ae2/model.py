"""AE2: La-Proteina's partial autoencoder, re-trained small, in two arms.

The autoencoder's job is La-Proteina's: compress an all-atom structure into an
8-d per-residue latent `z` such that a decoder given only the Ca trace and `z`
recovers every heavy atom and the sequence.

The two arms differ in ONE idea, applied consistently in the three places it
touches:

                        arm `global` (La-Proteina)        arm `local` (ours)
  encoder atom input    absolute nm + offset-from-Ca      offset-from-Ca read
                        both in the deposited frame       in the residue's own
                                                          Ca-trace frame
  decoder Ca input      absolute Ca in nm                 neighbour Ca offsets
                                                          in that same frame
  decoder output        37 offsets in the global frame    37 offsets in the
                                                          local frame, rotated
                                                          out by it

Everything else -- the pair representation, the trunk, widths, depths, the
latent, the losses -- is shared code and identical by construction, so a
difference between the arms cannot be a capacity or a feature-count
difference. Arm `local` is SE(3)-invariant in `z` and equivariant in its
output, exactly; `tests/test_ae2_equivariance` checks it numerically.

Why a Ca-trace frame and not the residue's N-CA-C frame: the decoder is only
ever given the Ca trace, because La-Proteina's generative model produces
(Ca, z) and never N or C. See `laprot.ae2.frames`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .frames import ca_frames, to_local, to_global

N_ATOM, N_AA = 37, 20
I_N, I_CA, I_C, I_CB = 0, 1, 2, 3


# --------------------------------------------------------------------------
# config


@dataclass
class AEConfig:
    arm: str = "local"            # "local" | "global"
    latent_dim: int = 8
    token_dim: int = 256
    pair_dim: int = 64
    enc_layers: int = 6
    dec_layers: int = 6
    nheads: int = 8
    expansion: int = 2
    seq_sep_dim: int = 33         # odd; |sep| clipped to seq_sep_dim//2
    n_rbf: int = 16
    normalize_latent: bool = True
    n_neighbour_ca: int = 4       # +-k Ca offsets fed to the local decoder
    offset_prior: bool = False    # predict mean conformer + residual
    offset_prior_scale: bool = True   # scale the residual by the per-atom std
    offset_prior_learnable: bool = False  # let the mean table be tuned

    def __post_init__(self):
        if self.arm not in ("local", "global"):
            raise ValueError(f"arm must be local|global, got {self.arm!r}")
        if self.seq_sep_dim % 2 == 0:
            raise ValueError("seq_sep_dim must be odd")
        if self.offset_prior and self.arm != "local":
            # In the global arm the mean offset of an atom from its Ca is zero
            # by symmetry over deposited orientations, so the prior is not
            # merely useless there, it is undefined. See
            # scripts/ae2_offset_stats.py.
            raise ValueError("offset_prior needs a canonical frame: arm must be local")


# --------------------------------------------------------------------------
# trunk


class Block(nn.Module):
    """Pre-LN transformer block with an additive pair bias on the logits."""

    def __init__(self, d: int, pair_dim: int, nheads: int, expansion: int):
        super().__init__()
        self.nheads, self.d = nheads, d
        self.ln_in = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.q_ln = nn.LayerNorm(d // nheads)
        self.k_ln = nn.LayerNorm(d // nheads)
        self.proj = nn.Linear(d, d, bias=False)
        self.pair_bias = nn.Linear(pair_dim, nheads, bias=False)
        self.ln_ff = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, expansion * d), nn.GELU(), nn.Linear(expansion * d, d)
        )
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.ff[-1].weight)
        nn.init.zeros_(self.ff[-1].bias)

    def forward(self, x, pair, mask):
        b, n, _ = x.shape
        h = self.nheads
        q, k, v = self.qkv(self.ln_in(x)).chunk(3, dim=-1)
        q = self.q_ln(q.view(b, n, h, -1)).transpose(1, 2)
        k = self.k_ln(k.view(b, n, h, -1)).transpose(1, 2)
        v = v.view(b, n, h, -1).transpose(1, 2)
        bias = self.pair_bias(pair).permute(0, 3, 1, 2)          # b h n n
        bias = bias.masked_fill(~mask[:, None, None, :], -1e4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.proj(a.transpose(1, 2).reshape(b, n, self.d))
        x = x + self.ff(self.ln_ff(x))
        return x * mask[..., None]


class Trunk(nn.Module):
    def __init__(self, cfg: AEConfig, nlayers: int):
        super().__init__()
        self.layers = nn.ModuleList(
            [Block(cfg.token_dim, cfg.pair_dim, cfg.nheads, cfg.expansion)
             for _ in range(nlayers)]
        )
        self.ln_out = nn.LayerNorm(cfg.token_dim)

    def forward(self, x, pair, mask):
        for layer in self.layers:
            x = layer(x, pair, mask)
        return self.ln_out(x) * mask[..., None]


# --------------------------------------------------------------------------
# features


def rbf(d: torch.Tensor, n: int, lo: float = 0.0, hi: float = 2.0) -> torch.Tensor:
    """Gaussian radial basis over a distance in nm. Returns (..., n)."""
    centres = torch.linspace(lo, hi, n, device=d.device, dtype=d.dtype)
    width = (hi - lo) / (n - 1)
    return torch.exp(-(((d[..., None] - centres) / width) ** 2))


def pair_features(ca_nm, coords_nm, atom_mask, resseq, mask, cfg: AEConfig):
    """The pair representation. Identical in both arms, and rotation-invariant.

    Sequence separation (one-hot, clipped) plus RBFs of the four backbone
    pair distances N/Ca/C/Cb x themselves. Nothing here sees an absolute
    orientation, so the pair stack cannot smuggle the frame into either arm.
    """
    sep = resseq[:, None, :] - resseq[:, :, None]
    half = cfg.seq_sep_dim // 2
    sep = sep.clamp(-half, half) + half
    feats = [F.one_hot(sep, cfg.seq_sep_dim).to(ca_nm.dtype)]

    for idx in (I_N, I_CA, I_C, I_CB):
        x = coords_nm[:, :, idx, :]
        ok = atom_mask[:, :, idx]
        d = (x[:, None, :, :] - x[:, :, None, :]).norm(dim=-1)
        feats.append(rbf(d, cfg.n_rbf) * (ok[:, None, :] & ok[:, :, None])[..., None])
    d_ca_cb = (coords_nm[:, None, :, I_CB, :] - coords_nm[:, :, None, I_CA, :]).norm(dim=-1)
    ok = atom_mask[:, :, I_CB][:, None, :] & atom_mask[:, :, I_CA][:, :, None]
    feats.append(rbf(d_ca_cb, cfg.n_rbf) * ok[..., None])

    pair = torch.cat(feats, dim=-1)
    pair = pair * (mask[:, None, :] & mask[:, :, None])[..., None]
    return pair


def sincos(angles: torch.Tensor) -> torch.Tensor:
    """(..., k) radians -> (..., 2k). NaN (undefined angle) becomes zero."""
    ok = torch.isfinite(angles)
    a = torch.where(ok, angles, torch.zeros_like(angles))
    return torch.cat([torch.sin(a) * ok, torch.cos(a) * ok], dim=-1)


def neighbour_ca(ca_nm, R, mask, k: int):
    """(b, n, 6k) the +-1..k Ca offsets, each read in residue i's own frame.

    This is what replaces the decoder's absolute Ca input in arm `local`: the
    same geometric information the global arm reads off absolute positions,
    minus the orientation.
    """
    outs = []
    for shift in range(1, k + 1):
        for sign in (+1, -1):
            rolled = torch.roll(ca_nm, sign * shift, dims=1)
            valid = torch.roll(mask, sign * shift, dims=1) & mask
            if sign > 0:
                valid[:, :shift] = False
            else:
                valid[:, -shift:] = False
            d = (rolled - ca_nm)[:, :, None, :]
            loc = torch.einsum("bnaj,bnij->bnai", d, R).squeeze(2)
            outs.append(loc * valid[..., None])
    return torch.cat(outs, dim=-1)


# --------------------------------------------------------------------------
# the autoencoder


class AE2(nn.Module):
    def __init__(self, cfg: AEConfig):
        super().__init__()
        self.cfg = cfg
        d, zd = cfg.token_dim, cfg.latent_dim
        pair_in = cfg.seq_sep_dim + 5 * cfg.n_rbf

        # ---- encoder
        enc_in = (
            N_AA + 1                      # aatype one-hot (+1 unknown slot)
            + N_ATOM                      # atom presence mask
            + N_ATOM * 3                  # coordinates, framed per arm
            + (N_ATOM * 3 if cfg.arm == "global" else 0)   # absolute, arm G only
            + 6                           # phi/psi/omega sin-cos
            + 8                           # chi1..4 sin-cos
        )
        self.enc_in = nn.Sequential(nn.LayerNorm(enc_in), nn.Linear(enc_in, d))
        self.enc_pair = nn.Sequential(nn.LayerNorm(pair_in), nn.Linear(pair_in, cfg.pair_dim))
        self.enc_trunk = Trunk(cfg, cfg.enc_layers)
        self.to_latent = nn.Linear(d, 2 * zd, bias=False)
        self.ln_z = nn.LayerNorm(zd, elementwise_affine=False) if cfg.normalize_latent else nn.Identity()

        # ---- decoder
        dec_in = zd + (3 if cfg.arm == "global" else 6 * cfg.n_neighbour_ca)
        self.dec_in = nn.Sequential(nn.LayerNorm(dec_in), nn.Linear(dec_in, d))
        self.dec_pair = nn.Sequential(nn.LayerNorm(cfg.seq_sep_dim + cfg.n_rbf),
                                      nn.Linear(cfg.seq_sep_dim + cfg.n_rbf, cfg.pair_dim))
        self.dec_trunk = Trunk(cfg, cfg.dec_layers)
        self.to_coords = nn.Linear(d, N_ATOM * 3, bias=False)
        self.to_logits = nn.Linear(d, N_AA, bias=False)
        nn.init.zeros_(self.to_coords.weight)

        if cfg.offset_prior:
            from .offsets import load_offset_stats
            mean, std = load_offset_stats()
            mean_t = torch.as_tensor(mean[:N_AA], dtype=torch.float32)
            std_t = torch.as_tensor(std[:N_AA], dtype=torch.float32)
            if cfg.offset_prior_learnable:
                self.prior_mean = nn.Parameter(mean_t)
            else:
                self.register_buffer("prior_mean", mean_t)
            self.register_buffer("prior_std", std_t)

    # -- parts

    def encode(self, batch, sample: bool = True):
        """-> dict with mean, log_scale, z (sampled or mean), and the frames."""
        cfg = self.cfg
        coords = batch["coords_nm"]
        # The encoder reads every atom the structure has (`atom_mask_in`);
        # only the LOSS is restricted to atoms the decoder can represent.
        atom_mask = batch.get("atom_mask_in", batch["atom_mask"])
        mask, aatype = batch["mask"], batch["aatype"]
        ca = coords[:, :, I_CA, :]
        R, frame_ok = ca_frames(ca, mask)

        local = to_local(coords, ca, R) * atom_mask[..., None]
        feats = [
            F.one_hot(aatype.clamp(min=0), N_AA + 1).to(coords.dtype),
            atom_mask.to(coords.dtype),
            local.flatten(-2),
            sincos(batch["bb_angles"]),
            sincos(batch["chi_angles"]),
        ]
        if cfg.arm == "global":
            # La-Proteina's own parameterisation: the deposited-frame offsets
            # from Ca, PLUS absolute Ca-centred nm coordinates. This is the
            # feature that makes the published code frame-entangled.
            offset = (coords - ca[:, :, None, :]) * atom_mask[..., None]
            feats[2] = offset.flatten(-2)
            feats.insert(3, (coords * atom_mask[..., None]).flatten(-2))

        x = self.enc_in(torch.cat(feats, dim=-1)) * mask[..., None]
        pair = self.enc_pair(pair_features(ca, coords, atom_mask, batch["resseq"],
                                           mask, cfg))
        h = self.enc_trunk(x, pair, mask)
        mean, log_scale = self.to_latent(h).chunk(2, dim=-1)
        log_scale = log_scale.clamp(-10.0, 3.0)
        z = mean + torch.randn_like(mean) * log_scale.exp() if sample else mean
        z = self.ln_z(z) * mask[..., None]
        return dict(mean=mean * mask[..., None], log_scale=log_scale,
                    z=z, R=R, frame_ok=frame_ok)

    def decode(self, z, ca_nm, mask, resseq, R=None):
        """(z, Ca trace) -> all-atom coordinates in nm and sequence logits."""
        cfg = self.cfg
        if R is None:
            R, _ = ca_frames(ca_nm, mask)
        if cfg.arm == "global":
            feats = [z, ca_nm]
        else:
            feats = [z, neighbour_ca(ca_nm, R, mask, cfg.n_neighbour_ca)]
        x = self.dec_in(torch.cat(feats, dim=-1)) * mask[..., None]

        sep = resseq[:, None, :] - resseq[:, :, None]
        half = cfg.seq_sep_dim // 2
        d = (ca_nm[:, None, :, :] - ca_nm[:, :, None, :]).norm(dim=-1)
        pair = torch.cat([F.one_hot(sep.clamp(-half, half) + half, cfg.seq_sep_dim).to(z.dtype),
                          rbf(d, cfg.n_rbf)], dim=-1)
        pair = pair * (mask[:, None, :] & mask[:, :, None])[..., None]
        pair = self.dec_pair(pair)

        h = self.dec_trunk(x, pair, mask)
        logits = self.to_logits(h) * mask[..., None]
        offset = self.to_coords(h).view(*h.shape[:2], N_ATOM, 3)

        if cfg.offset_prior:
            # Predict the mean conformer plus a scaled residual, in the
            # residue's own frame. The prior is indexed by the decoder's OWN
            # predicted sequence -- a soft mixture over types, so nothing here
            # peeks at the true identity, which the decoder is never given.
            p = logits.softmax(-1)
            mean = torch.einsum("bna,aij->bnij", p, self.prior_mean)
            if cfg.offset_prior_scale:
                # Per-atom residual scale equalises gradients across a 56x
                # spread of displacement scales (N at 0.014 nm, lysine NZ at
                # 0.178). It also SHRINKS the gradient for tight atoms, which
                # slows the large early corrections the blurred soft mixture
                # needs -- hence the unscaled variant.
                scale = torch.einsum("bna,ai->bni", p, self.prior_std)[..., None]
                offset = mean + offset * scale
            else:
                offset = mean + offset

        offset = offset.clone()
        offset[:, :, I_CA, :] = 0.0                      # Ca is given, not predicted
        if cfg.arm == "global":
            coords = offset + ca_nm[:, :, None, :]
        else:
            coords = to_global(offset, ca_nm, R)
        coords = coords * mask[..., None, None]
        return dict(coords_nm=coords, seq_logits=logits)

    def forward(self, batch, sample: bool = True):
        enc = self.encode(batch, sample=sample)
        ca = batch["coords_nm"][:, :, I_CA, :]
        dec = self.decode(enc["z"], ca, batch["mask"], batch["resseq"], R=enc["R"])
        return enc, dec

    # -- loss

    def loss(self, batch, enc, dec, kl_weight: float = 1e-4, seq_weight: float = 1.0):
        """La-Proteina's objective: L2 on atoms, cross-entropy on sequence, KL.

        The structure term is a plain mean over real atoms in nm^2, so it is
        the same number in both arms -- the arms differ in how the prediction
        is parameterised, never in what it is scored against.
        """
        atom_mask, mask = batch["atom_mask"], batch["mask"]
        sq = (dec["coords_nm"] - batch["coords_nm"]).pow(2).sum(-1)
        n_atom = atom_mask.sum().clamp_min(1)
        struct = (sq * atom_mask).sum() / n_atom

        logits = dec["seq_logits"][mask]
        seq = F.cross_entropy(logits, batch["aatype"][mask].long())

        mean, log_scale = enc["mean"], enc["log_scale"]
        kl = 0.5 * (mean.pow(2) + (2 * log_scale).exp() - 1.0 - 2 * log_scale)
        kl = (kl.sum(-1) * mask).sum() / mask.sum().clamp_min(1)

        total = struct + seq_weight * seq + kl_weight * kl
        with torch.no_grad():
            rmsd_a = (sq[atom_mask].mean().sqrt() * 10.0)
            acc = (logits.argmax(-1) == batch["aatype"][mask]).float().mean()
        return total, dict(loss=total.detach(), struct=struct.detach(),
                           seq=seq.detach(), kl=kl.detach(),
                           rmsd_A=rmsd_a.detach(), seq_acc=acc.detach())


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build(**kw) -> AE2:
    return AE2(AEConfig(**kw))
