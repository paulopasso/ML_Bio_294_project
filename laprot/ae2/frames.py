"""Per-residue frames built from the Ca trace alone.

The frame has to be computable from exactly what the decoder is given --
the Ca trace and nothing else -- because La-Proteina's generative model
produces (Ca, z) and never N or C. A frame from the residue's own N-CA-C
would therefore be unusable at generation time, however much cleaner it is
to canonicalise with (that is what `laprot.canonical` does, at inference,
on real structures).

So: Gram-Schmidt on the two Ca-Ca bond vectors around residue i.

    e1 = normalise(Ca_{i+1} - Ca_{i-1})          "chain direction"
    e2 = normalise(reject(Ca_{i+1} + Ca_{i-1} - 2 Ca_i, e1))   "curvature"
    e3 = e1 x e2

This is right-handed, smooth along a chain, and equivariant: rotate the
trace by R and every frame rotates by R. At chain ends (and across chain
breaks) one neighbour is missing; those residues fall back to a one-sided
frame, and if that is degenerate too, to the identity. `frame_ok` reports
which residues got a real two-sided frame so losses can be weighted or
audited by it.
"""
from __future__ import annotations

import torch

EPS = 1e-8


def _norm(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp_min(EPS)


def _fill_nearest(R: torch.Tensor, good: torch.Tensor) -> torch.Tensor:
    """Replace each bad frame with the nearest good one along the chain.

    Equivariant, because it only ever copies a frame that was itself built
    from the coordinates. A chain with no good frame at all (fewer than three
    residues) keeps the identity; `ca_frames` reports those as not ok.
    """
    b, n = good.shape
    idx = torch.arange(n, device=R.device).expand(b, n)
    big = n * 2
    fwd = torch.where(good, idx, torch.zeros_like(idx)).cummax(dim=1).values
    had_fwd = good.cummax(dim=1).values
    rev = torch.where(good, idx, torch.full_like(idx, big)).flip(1).cummin(dim=1).values.flip(1)
    had_rev = good.flip(1).cummax(dim=1).values.flip(1)
    d_f = torch.where(had_fwd, (idx - fwd).abs(), torch.full_like(idx, big))
    d_r = torch.where(had_rev, (rev - idx).abs(), torch.full_like(idx, big))
    src = torch.where(d_f <= d_r, fwd, rev)
    none = ~(had_fwd | had_rev)
    src = torch.where(none, idx, src)
    picked = torch.gather(R, 1, src[..., None, None].expand(b, n, 3, 3))
    eye = torch.eye(3, dtype=R.dtype, device=R.device).expand(b, n, 3, 3)
    picked = torch.where(none[..., None, None], eye, picked)
    return torch.where(good[..., None, None], R, picked)


def ca_frames(ca: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Frames from a Ca trace.

    Args:
        ca:   (b, n, 3) Ca coordinates (any units; the frame is scale-free)
        mask: (b, n) bool, which residues are real

    Returns:
        R:  (b, n, 3, 3) with ROWS = axes, so local = (x - ca_i) @ R_i^T
            and global = local @ R_i.
        ok: (b, n) bool, True where a two-sided frame was available and
            non-degenerate.
    """
    b, n, _ = ca.shape
    prev_ok = torch.zeros_like(mask)
    next_ok = torch.zeros_like(mask)
    prev_ok[:, 1:] = mask[:, :-1] & mask[:, 1:]
    next_ok[:, :-1] = mask[:, 1:] & mask[:, :-1]

    ca_prev = torch.roll(ca, 1, dims=1)
    ca_next = torch.roll(ca, -1, dims=1)
    # Where a neighbour is missing, substitute the residue itself: the
    # one-sided vectors below then reduce to the single available bond.
    ca_prev = torch.where(prev_ok[..., None], ca_prev, ca)
    ca_next = torch.where(next_ok[..., None], ca_next, ca)

    e1 = _norm(ca_next - ca_prev)
    curv = ca_next + ca_prev - 2.0 * ca
    # One-sided residues have curv == +-(bond), parallel to e1, so it rejects
    # to nothing. There is no equivariant way to choose a perpendicular to a
    # single vector, so instead of inventing one from world axes (which would
    # silently break equivariance at every chain end) we copy the nearest
    # valid frame along the chain -- a choice that rotates with the structure.
    v = curv - (curv * e1).sum(-1, keepdim=True) * e1
    good = (v.norm(dim=-1) >= 1e-4) & prev_ok & next_ok & mask
    e2 = _norm(torch.where(good[..., None], v, torch.zeros_like(v)) + ~good[..., None] * e1)
    e3 = torch.cross(e1, e2, dim=-1)
    R = torch.stack([e1, e2, e3], dim=-2)

    # Chain ends, done properly rather than by borrowing a neighbour.
    #
    # The comment above is right that no perpendicular to a SINGLE vector can
    # be chosen equivariantly -- but a terminal residue is not limited to one
    # vector. Residue 0 has Ca_0, Ca_1, Ca_2, and three points span a plane,
    # so a genuine frame exists; the same holds at the other end with the last
    # three. Falling back to `_fill_nearest` there discarded a correct
    # one-sided e1 along with everything else and substituted a frame built
    # around a DIFFERENT residue's geometry.
    #
    # Measured cost of the old behaviour on held-out proteins: the first and
    # last residue reconstructed at 0.4679 A against AE1's 0.1229 A, a 3.81x
    # ratio where the interior ratio is 2.06x. Residues within one of a
    # terminus are 2.6% of all residues but carried 12.8% of the squared
    # error.
    R = _three_point_ends(R, good, ca, mask)
    good_out = good | _end_ok(good, mask)
    R = _fill_nearest(R, good_out)
    return R, good


def _three_point_ends(R, good, ca, mask):
    """Build frames at chain ends from three consecutive Ca atoms.

    Forward form, used where the previous neighbour is missing:
        e1 = normalise(Ca_{i+1} - Ca_i)
        e2 = normalise(reject((Ca_{i+2} - Ca_{i+1}) - (Ca_{i+1} - Ca_i), e1))
    and the mirror image at the other end. Both are functions of the Ca trace
    alone, so a global rotation rotates them exactly, and neither needs a
    world axis.
    """
    fwd_ok, bwd_ok = _end_masks(good, mask)

    def frame(p0, p1, p2):
        a = _norm(p1 - p0)
        w = (p2 - p1) - (p1 - p0)
        v = w - (w * a).sum(-1, keepdim=True) * a
        b_ = _norm(v)
        return torch.stack([a, b_, torch.cross(a, b_, dim=-1)], dim=-2), \
            v.norm(dim=-1) >= 1e-4

    n = ca.shape[1]
    sh = lambda k: torch.roll(ca, -k, dims=1)      # noqa: E731
    Rf, okf = frame(ca, sh(1), sh(2))
    Rb, okb = frame(ca, torch.roll(ca, 1, dims=1), torch.roll(ca, 2, dims=1))
    use_f = fwd_ok & okf
    use_b = bwd_ok & okb & ~use_f
    R = torch.where(use_f[..., None, None], Rf, R)
    return torch.where(use_b[..., None, None], Rb, R)


def _end_masks(good, mask):
    """Where a three-point end frame is available, forward and backward."""
    n = mask.shape[1]
    m1f = torch.zeros_like(mask); m2f = torch.zeros_like(mask)
    m1f[:, :n - 1] = mask[:, 1:]
    m2f[:, :n - 2] = mask[:, 2:]
    m1b = torch.zeros_like(mask); m2b = torch.zeros_like(mask)
    m1b[:, 1:] = mask[:, :-1]
    m2b[:, 2:] = mask[:, :-2]
    need = (~good) & mask
    return need & m1f & m2f, need & m1b & m2b


def _end_ok(good, mask):
    f, b = _end_masks(good, mask)
    return f | b


def to_local(x: torch.Tensor, ca: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """(b, n, a, 3) global coords -> coords in each residue's own frame."""
    return torch.einsum("bnaj,bnij->bnai", x - ca[:, :, None, :], R)


def to_global(x_loc: torch.Tensor, ca: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """Inverse of `to_local`."""
    return torch.einsum("bnai,bnij->bnaj", x_loc, R) + ca[:, :, None, :]


def relative_frames(R: torch.Tensor) -> torch.Tensor:
    """(b, n, n, 9): R_i R_j^T, the rotation from j's frame to i's.

    Invariant: a global rotation Q sends R_i -> R_i Q^T, so R_i R_j^T is
    unchanged. This is the pair feature that lets the trunk reason about
    relative orientation without any absolute frame.
    """
    return torch.einsum("bnik,bmjk->bnmij", R, R).flatten(-2)


def relative_displacement(ca: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """(b, n, n, 3): (Ca_j - Ca_i) read in residue i's frame. Invariant."""
    d = ca[:, None, :, :] - ca[:, :, None, :]
    return torch.einsum("bnmj,bnij->bnmi", d, R)
