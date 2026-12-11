"""Conditional flow matching over (Ca trace, per-residue latent).

What this generates
-------------------
La-Proteina's generative half produces a Ca trace together with the
per-residue latent `z`; the frozen decoder then turns (Ca, z) into all atoms.
This module is the same factorisation: a flow model over the pair
`(x, z)` with `x` the Ca coordinates in nm and `z` the 8-d latent produced by
a trained AE2 encoder. The AE is frozen here -- nothing in this file trains
it.

Why no equivariance machinery
-----------------------------
A sample's global orientation is arbitrary, so a generative model does not
need to be equivariant to be correct -- it needs its training distribution to
be orientation-consistent. Training structures are therefore canonicalised
onto their Ca principal axes (`canonicalise`), which removes the rotational
degree of freedom from the data instead of building it into the network. That
is the same move the local-frame autoencoder makes, applied to generation,
and it is the reason this trunk can be a plain transformer.

The sign of a principal axis is not determined by the covariance, so the
canonical frame is fixed further by requiring a positive third moment along
each axis, and finally made right-handed. Without that, the same structure
could canonicalise to any of four reflections and the model would have to
waste capacity learning their equivalence.

Verified and measured
---------------------
`canonicalise` is rotation-invariant to 1e-14 (float64) and preserves
pairwise Ca distances to 6e-15 over valid residues, including for shapes with
degenerate inertia -- exact degeneracy is measure-zero because `eigh` of a
rotated covariance returns rotated eigenvectors.

Its real weakness is NEAR-degeneracy, not degeneracy: when two principal
eigenvalues are close the frame is unstable, and on a synthetic helix a
1e-3 nm perturbation swapped an axis and moved the canonical coordinates by
2.4 nm. No canonicalisation can avoid this -- there is no continuous section
of SO(3) over shape space -- so the question is only how often it bites.
Measured on 1,500 real proteins from the cache:

    top-2 eigenvalue ratio < 1.10 :  0.8% of proteins
    mid-2 eigenvalue ratio < 1.10 :  1.9%
    median top-2 ratio 2.67, median mid-2 ratio 1.86

So roughly 98% of real chains have well-separated axes and a stable frame.
The remaining ~2% receive an effectively arbitrary orientation, which is a
small amount of label noise in the flow objective rather than a correctness
bug. If it ever needs fixing, the options are to drop near-degenerate chains
or to fall back to rotation augmentation for them.

Flow matching
-------------
Linear (rectified) paths, as in Lipman et al. / Liu et al.:
    x_t = (1-t) * noise + t * data,     target velocity = data - noise
with t ~ U(0,1) per example and an isotropic Gaussian prior. Sampling is
Euler integration of the learned velocity from t=0 to t=1.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import AEConfig, Trunk, rbf, sincos


def canonicalise(ca_nm: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Rotate each Ca trace onto a deterministic, right-handed principal frame.

    Returns the rotated coordinates. Centring is assumed to have happened
    already (the collate does it), but is redone here so the function is
    correct on its own.
    """
    m = mask[..., None].to(ca_nm.dtype)
    n = m.sum(dim=1, keepdim=True).clamp(min=1.0)
    x = (ca_nm - (ca_nm * m).sum(dim=1, keepdim=True) / n) * m

    cov = torch.einsum("bni,bnj->bij", x, x) / n
    # eigenvectors of a symmetric matrix, ascending eigenvalue; take descending.
    # float64 matters here: the eigenvectors of a near-degenerate covariance are
    # ill-conditioned, and float32 visibly perturbs the frame. MPS cannot do
    # float64 at all, so the 3x3 decomposition is done on the CPU and the result
    # moved back -- the tensor is B x 3 x 3, so the transfer is negligible next
    # to being unable to run on the GPU at all.
    if cov.device.type == "mps":
        # cast back to float32 BEFORE returning to the device: a float64 tensor
        # cannot even be moved onto MPS.
        _, vecs = torch.linalg.eigh(cov.cpu().double())
        vecs = vecs.to(x.dtype).to(cov.device)
    else:
        _, vecs = torch.linalg.eigh(cov.double())
        vecs = vecs.to(x.dtype)
    R = vecs.flip(-1).transpose(-1, -2)                   # rows = axes

    y = torch.einsum("bni,bij->bnj", x, R.transpose(-1, -2))
    # Fix each axis' sign by the third moment: a reflection flips its sign, so
    # requiring it positive picks one representative out of the four.
    skew = ((y ** 3) * m).sum(dim=1)
    sign = torch.where(skew.abs() > 1e-12, skew.sign(), torch.ones_like(skew))
    y = y * sign[:, None, :]
    # Make the frame right-handed; a reflection is not a rotation.
    det = torch.linalg.det(torch.diag_embed(sign) @ R)
    y[..., 2] = y[..., 2] * det[:, None].to(y.dtype)
    return y * m


@dataclass
class FlowConfig:
    latent_dim: int = 8
    token_dim: int = 384
    pair_dim: int = 96
    nlayers: int = 12
    nheads: int = 8
    expansion: int = 2
    seq_sep_dim: int = 33
    n_rbf: int = 16
    time_dim: int = 64
    sigma_min: float = 1e-4
    # a Trunk wants an AEConfig; this mirrors the fields it reads
    _ae: AEConfig = field(default=None, repr=False)

    def ae_view(self) -> AEConfig:
        if self._ae is None:
            self._ae = AEConfig(
                arm="local", latent_dim=self.latent_dim,
                token_dim=self.token_dim, pair_dim=self.pair_dim,
                enc_layers=self.nlayers, dec_layers=self.nlayers,
                nheads=self.nheads, expansion=self.expansion,
                seq_sep_dim=self.seq_sep_dim, n_rbf=self.n_rbf)
        return self._ae


def time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Fourier features of t in [0,1]; t is (b,)."""
    half = dim // 2
    freqs = torch.exp(torch.linspace(0, 6, half, device=t.device))
    ang = t[:, None] * freqs[None, :] * 2 * torch.pi
    return torch.cat([ang.sin(), ang.cos()], dim=-1)


class FlowModel(nn.Module):
    """Predicts the velocity of (Ca, z) along a linear probability path."""

    def __init__(self, cfg: FlowConfig):
        super().__init__()
        self.cfg = cfg
        aev = cfg.ae_view()
        d = cfg.token_dim
        self.inp = nn.Linear(3 + cfg.latent_dim, d)
        self.time = nn.Sequential(nn.Linear(cfg.time_dim, d), nn.GELU(),
                                  nn.Linear(d, d))
        self.pair = nn.Sequential(
            nn.Linear(cfg.seq_sep_dim + cfg.n_rbf, cfg.pair_dim), nn.GELU(),
            nn.Linear(cfg.pair_dim, cfg.pair_dim))
        self.trunk = Trunk(aev, cfg.nlayers)
        self.out = nn.Linear(d, 3 + cfg.latent_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _pair(self, x, resseq, mask):
        sep = (resseq[:, :, None] - resseq[:, None, :]).clamp(
            -(self.cfg.seq_sep_dim // 2), self.cfg.seq_sep_dim // 2)
        sep = F.one_hot(sep + self.cfg.seq_sep_dim // 2,
                        self.cfg.seq_sep_dim).to(x.dtype)
        d = (x[:, :, None, :] - x[:, None, :, :]).norm(dim=-1)
        return self.pair(torch.cat([sep, rbf(d, self.cfg.n_rbf)], dim=-1))

    def forward(self, x_t, z_t, t, resseq, mask):
        h = self.inp(torch.cat([x_t, z_t], dim=-1))
        h = h + self.time(time_embedding(t, self.cfg.time_dim))[:, None, :]
        h = self.trunk(h, self._pair(x_t, resseq, mask), mask)
        v = self.out(h) * mask[..., None].to(h.dtype)
        return v[..., :3], v[..., 3:]

    def loss(self, x1, z1, resseq, mask, t=None, x0=None, z0=None,
             bond_weight: float = 0.0, bond_target_nm: float = 0.38413,
             ca_scale: float = 1.0):
        """Rectified-flow objective: regress the straight-line velocity.

        `t`, `x0` and `z0` can be supplied to make the estimate deterministic.
        Validation does so: with random t and random noise, two successive
        validations differ by which path was sampled as much as by the model,
        and the curve is unreadable.
        """
        b = x1.shape[0]
        if t is None:
            t = torch.rand(b, device=x1.device)
        if x0 is None:
            x0 = torch.randn_like(x1)
        if z0 is None:
            z0 = torch.randn_like(z1)
        tt = t[:, None, None]
        x_t = (1 - tt) * x0 + tt * x1
        z_t = (1 - tt) * z0 + tt * z1
        vx, vz = self.forward(x_t, z_t, t, resseq, mask)
        m = mask[..., None].to(x1.dtype)
        n = m.sum().clamp(min=1.0)
        lx = (((vx - (x1 - x0)) ** 2) * m).sum() / (n * 3)
        lz = (((vz - (z1 - z0)) ** 2) * m).sum() / (n * z1.shape[-1])
        parts = {"loss_x": lx.detach(), "loss_z": lz.detach()}
        total = lx + lz

        if bond_weight > 0.0:
            # Why this term exists. The two losses above are per-coordinate MSE
            # on the velocity, and nothing in them mentions the distance between
            # neighbouring residues. Measured at step 80k: generated Ca-Ca
            # spacing 3.638 A with sd 0.614 against a real 3.8413 +- 0.0433, and
            # the tight-helix band holding 16.4% of the mass against a real
            # 34.1%. Both are fine local geometry; in standardised units the
            # spacing error squares to ~1.6e-03 against an x-loss of ~0.46, so
            # the gradient pressure on the bond is three orders of magnitude
            # below the pressure on everything else and the model never learns
            # it. Designability is 17.2 A with 0% under the 2 A bar as a result.
            #
            # The velocity is an affine reparameterisation of the data estimate:
            #   x1_hat = x_t + (1 - t) * v
            # so a penalty on x1_hat's bond lengths is a penalty on v, and it
            # gives the bond its own gradient at every t instead of none.
            x1_hat = x_t + (1 - tt) * vx
            d = (x1_hat[:, 1:, :] - x1_hat[:, :-1, :]).norm(dim=-1)
            link = mask[:, 1:] * mask[:, :-1]
            target = bond_target_nm / ca_scale        # standardised units
            nb = link.sum().clamp(min=1.0)
            lb = ((((d - target) ** 2) * link).sum() / nb)
            parts["loss_bond"] = lb.detach()
            total = total + bond_weight * lb

        return total, parts

    @torch.no_grad()
    def sample(self, n_res: torch.Tensor, steps: int = 100,
               device="cpu", latent_dim: int | None = None,
               generator: torch.Generator | None = None):
        """Euler-integrate the velocity field from the prior to t=1."""
        k = latent_dim or self.cfg.latent_dim
        b = len(n_res)
        nmax = int(n_res.max())
        mask = (torch.arange(nmax, device=device)[None, :] < n_res[:, None].to(device))
        resseq = torch.arange(nmax, device=device)[None, :].expand(b, nmax).contiguous()
        x = torch.randn(b, nmax, 3, device=device, generator=generator)
        z = torch.randn(b, nmax, k, device=device, generator=generator)
        m = mask[..., None].to(x.dtype)
        x, z = x * m, z * m
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((b,), i * dt, device=device)
            vx, vz = self.forward(x, z, t, resseq, mask)
            x = (x + dt * vx) * m
            z = (z + dt * vz) * m
        return x, z, mask


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
