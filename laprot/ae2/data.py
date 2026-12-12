"""Batching for AE2 training, from the cache `scripts/ae2_cache.py` writes.

Coordinates reach the model exactly as `laprot.encoder.build_batch` feeds
the published autoencoder: nanometres, centred on the Ca centroid of the
crop. Backbone and chi angles are recomputed here in torch rather than read
from a table, so they can never fall out of alignment with the coordinates
the same batch carries -- and so a crop's angles are the crop's own.
"""
from __future__ import annotations

import numpy as np
import torch

from ..constants import AA3, AA_INDEX, ATOM37_INDEX, CHI_ATOMS, CHI_PI_PERIODIC
from .atoms import RESTYPE_ATOM37_MASK

I_N, I_CA, I_C = 0, 1, 2
UNKNOWN_AA = 20


def _chi_index() -> tuple[np.ndarray, np.ndarray]:
    """(20, 4, 4) atom37 indices for chi1..4 and (20, 4) which are defined."""
    idx = np.zeros((20, 4, 4), dtype=np.int64)
    ok = np.zeros((20, 4), dtype=bool)
    for aa3 in AA3:
        a = AA_INDEX[aa3]
        for k, names in enumerate(CHI_ATOMS.get(aa3, [])):
            idx[a, k] = [ATOM37_INDEX[n] for n in names]
            ok[a, k] = True
    return idx, ok


CHI_IDX, CHI_OK = _chi_index()
CHI_PERIOD = np.full((20, 4), 2 * np.pi)
for _aa3, _ks in CHI_PI_PERIODIC.items():
    for _k in _ks:
        CHI_PERIOD[AA_INDEX[_aa3], _k] = np.pi


def dihedral(p: torch.Tensor) -> torch.Tensor:
    """(..., 4, 3) -> (...) dihedral in radians, by the standard construction."""
    b0 = p[..., 0, :] - p[..., 1, :]
    b1 = p[..., 2, :] - p[..., 1, :]
    b2 = p[..., 3, :] - p[..., 2, :]
    b1 = b1 / b1.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    v = b0 - (b0 * b1).sum(-1, keepdim=True) * b1
    w = b2 - (b2 * b1).sum(-1, keepdim=True) * b1
    x = (v * w).sum(-1)
    y = (torch.cross(b1, v, dim=-1) * w).sum(-1)
    return torch.atan2(y, x)


def backbone_angles(coords, atom_mask, resseq, mask) -> torch.Tensor:
    """(b, n, 3) phi, psi, omega in radians; NaN where undefined.

    An angle is only defined when its four atoms exist AND the two residues
    it spans are sequence-adjacent: a numbering gap means the chain is broken
    there, and a dihedral across the break is a geometric fiction.
    """
    b, n = mask.shape
    out = torch.full((b, n, 3), float("nan"), device=coords.device, dtype=coords.dtype)
    nxt = torch.zeros_like(mask)
    nxt[:, :-1] = mask[:, 1:] & mask[:, :-1] & ((resseq[:, 1:] - resseq[:, :-1]) == 1)
    prv = torch.zeros_like(mask)
    prv[:, 1:] = nxt[:, :-1]

    def gather(i, shift):
        x = coords[:, :, i, :]
        m = atom_mask[:, :, i]
        if shift:
            x, m = torch.roll(x, -shift, 1), torch.roll(m, -shift, 1)
        return x, m

    # phi: C(i-1) N(i) CA(i) C(i)
    c_prev, m_cp = gather(I_C, -1)
    quad = torch.stack([c_prev, coords[:, :, I_N], coords[:, :, I_CA], coords[:, :, I_C]], -2)
    good = prv & m_cp & atom_mask[:, :, I_N] & atom_mask[:, :, I_CA] & atom_mask[:, :, I_C]
    out[..., 0] = torch.where(good, dihedral(quad), out[..., 0])
    # psi: N(i) CA(i) C(i) N(i+1)
    n_next, m_nn = gather(I_N, 1)
    quad = torch.stack([coords[:, :, I_N], coords[:, :, I_CA], coords[:, :, I_C], n_next], -2)
    good = nxt & m_nn & atom_mask[:, :, I_N] & atom_mask[:, :, I_CA] & atom_mask[:, :, I_C]
    out[..., 1] = torch.where(good, dihedral(quad), out[..., 1])
    # omega: CA(i-1) C(i-1) N(i) CA(i) -- indexed to the PRECEDING peptide
    # bond, which is the convention `laprot.features.backbone_torsions` uses.
    # Both conventions are defensible; disagreeing with the rest of the
    # project would make every omega number here quietly incomparable.
    ca_prev, m_cap = gather(I_CA, -1)
    quad = torch.stack([ca_prev, c_prev, coords[:, :, I_N], coords[:, :, I_CA]], -2)
    good = prv & m_cp & m_cap & atom_mask[:, :, I_N] & atom_mask[:, :, I_CA]
    out[..., 2] = torch.where(good, dihedral(quad), out[..., 2])
    return out


def chi_angles(coords, atom_mask, aatype, mask) -> torch.Tensor:
    """(b, n, 4) chi1..4 in radians, NaN where undefined.

    Pi-periodic angles are folded, for the same reason
    `laprot.features.chi_angles` folds them: the two branch atoms are
    chemically equivalent, so the unfolded value carries an arbitrary
    180-degree ambiguity that a network would have to waste capacity on.
    """
    dev = coords.device
    idx = torch.as_tensor(CHI_IDX, device=dev)[aatype.clamp(0, 19)]       # b n 4 4
    ok = torch.as_tensor(CHI_OK, device=dev)[aatype.clamp(0, 19)]         # b n 4
    period = torch.as_tensor(CHI_PERIOD, device=dev, dtype=coords.dtype)[aatype.clamp(0, 19)]
    g = idx[..., None].expand(*idx.shape, 3)
    pts = torch.gather(coords[:, :, None, :, :].expand(*idx.shape[:3], 37, 3), 3, g)
    present = torch.gather(atom_mask[:, :, None, :].expand(*idx.shape[:3], 37), 3, idx).all(-1)
    ang = dihedral(pts)
    ang = torch.remainder(ang + period / 2, period) - period / 2
    good = ok & present & mask[..., None] & (aatype >= 0)[..., None]
    return torch.where(good, ang, torch.full_like(ang, float("nan")))


class Cache:
    """The flat arrays `scripts/ae2_cache.py` wrote, with crop sampling."""

    # The big arrays are identical for every split -- only the per-protein
    # index arrays differ. Loading them once per Cache meant the train and val
    # instances each materialised a 2.05 GB `coords`, 2 GB of pure duplication
    # on a machine that was already swapping. Keyed by path, loaded once.
    _ARRAYS: dict = {}

    @classmethod
    def _load(cls, path):
        key = str(path)
        if key not in cls._ARRAYS:
            z = np.load(path, allow_pickle=False)
            cls._ARRAYS[key] = {k: z[k] for k in
                                ("coords", "mask", "aatype", "plddt", "resseq",
                                 "pids", "starts", "lengths", "is_val")}
        return cls._ARRAYS[key]

    def __init__(self, path, split: str = "train"):
        z = self._load(path)
        self.coords = z["coords"]
        self.mask = z["mask"]
        self.aatype = z["aatype"]
        self.plddt = z["plddt"]
        self.resseq = z["resseq"]
        pids, starts, lengths, is_val = (z["pids"], z["starts"], z["lengths"], z["is_val"])
        sel = is_val if split == "val" else ~is_val
        if split == "all":
            sel = np.ones_like(is_val)
        self.pids = pids[sel]
        self.starts = starts[sel]
        self.lengths = lengths[sel]
        self.split = split

    def __len__(self) -> int:
        return len(self.pids)

    def protein(self, i: int) -> dict:
        s, L = int(self.starts[i]), int(self.lengths[i])
        return dict(pid=str(self.pids[i]),
                    coords=self.coords[s:s + L].astype(np.float32),
                    mask=self.mask[s:s + L],
                    aatype=self.aatype[s:s + L],
                    plddt=self.plddt[s:s + L].astype(np.float32),
                    resseq=self.resseq[s:s + L])

    def crop(self, i: int, n: int, rng: np.random.Generator) -> dict:
        """A contiguous window of length <= n, uniformly placed."""
        p = self.protein(i)
        L = len(p["aatype"])
        if L > n:
            o = int(rng.integers(0, L - n + 1))
            for k in ("coords", "mask", "aatype", "plddt", "resseq"):
                p[k] = p[k][o:o + n]
        return p


def collate(items: list[dict], device="cpu", rotate: bool = False,
            rng: np.random.Generator | None = None,
            pad_to: int | None = None) -> dict:
    """Pad a list of crops into a batch, in nm, centred on the Ca centroid.

    `rotate` applies an independent uniform random rotation to each member --
    not a training trick but the audit knob: arm `local` must be numerically
    unaffected by it, and arm `global` must not be.
    """
    b = len(items)
    n = max(len(it["aatype"]) for it in items)
    # Pad to a FIXED length when asked. MPSGraph compiles and caches a separate
    # executable per tensor shape, so padding to each batch's own maximum makes
    # the sequence length vary continuously and the backend recompiles without
    # end -- a `sample` of a slow run was full of MPSGraphExecutable queues with
    # ids past 10,000. One shape means one compile. The padded positions are
    # masked everywhere, so this changes no number, only the shape.
    if pad_to is not None:
        if n > pad_to:
            raise ValueError(f"crop of {n} exceeds pad_to={pad_to}")
        n = pad_to
    coords = np.zeros((b, n, 37, 3), np.float32)
    atom_mask = np.zeros((b, n, 37), bool)
    mask = np.zeros((b, n), bool)
    aatype = np.full((b, n), UNKNOWN_AA, np.int64)
    resseq = np.zeros((b, n), np.int64)
    plddt = np.zeros((b, n), np.float32)
    for j, it in enumerate(items):
        L = len(it["aatype"])
        x = it["coords"] * 0.1                                   # Angstrom -> nm
        if rotate:
            assert rng is not None, "rotate=True needs an rng"
            q = rng.normal(size=(3, 3))
            Q, _ = np.linalg.qr(q)
            Q = Q * np.sign(np.linalg.det(Q))
            x = x @ Q.T
        ca = x[:, I_CA, :][it["mask"][:, I_CA]]
        x = (x - ca.mean(0)) * it["mask"][..., None]
        coords[j, :L] = x
        atom_mask[j, :L] = it["mask"]
        mask[j, :L] = True
        aatype[j, :L] = it["aatype"]
        resseq[j, :L] = it["resseq"]
        plddt[j, :L] = it["plddt"]

    t = lambda a, dt: torch.as_tensor(a, dtype=dt, device=device)
    batch = dict(
        coords_nm=t(coords, torch.float32), atom_mask=t(atom_mask, torch.bool),
        mask=t(mask, torch.bool), aatype=t(aatype, torch.long),
        resseq=t(resseq, torch.long), plddt=t(plddt, torch.float32),
        pids=[it["pid"] for it in items],
    )
    batch["bb_angles"] = backbone_angles(batch["coords_nm"], batch["atom_mask"],
                                          batch["resseq"], batch["mask"])
    batch["chi_angles"] = chi_angles(batch["coords_nm"], batch["atom_mask"],
                                      batch["aatype"], batch["mask"])
    # Ca is given to the decoder, so a residue with no Ca has nothing to hang
    # its prediction on; drop those rather than let them score as zeros.
    batch["mask"] = batch["mask"] & batch["atom_mask"][:, :, I_CA]
    batch["atom_mask"] = batch["atom_mask"] & batch["mask"][..., None]
    # Keep only atoms the residue TYPE has. Chiefly this drops OXT, which is
    # real in the structure but absent from every type, so the decoder has no
    # parameter for it; see `laprot.ae2.atoms`. The ENCODER still sees the
    # unrestricted mask through `atom_mask_in`, because dropping an atom the
    # structure really has would be throwing away input.
    batch["atom_mask_in"] = batch["atom_mask"]
    typed = torch.as_tensor(RESTYPE_ATOM37_MASK, device=batch["aatype"].device)
    batch["atom_mask"] = batch["atom_mask"] & typed[batch["aatype"].clamp(0, 20)]
    return batch


def batches(cache: Cache, batch_size: int, crop: int, seed: int = 0,
            device="cpu", rotate: bool = False, shuffle: bool = True,
            fixed_shape: bool = True):
    """Infinite stream of training batches (or one pass if shuffle=False)."""
    rng = np.random.default_rng(seed)
    order = np.arange(len(cache))
    while True:
        if shuffle:
            rng.shuffle(order)
        for k in range(0, len(order) - batch_size + 1, batch_size):
            items = [cache.crop(int(i), crop, rng) for i in order[k:k + batch_size]]
            yield collate(items, device=device, rotate=rotate, rng=rng,
                          pad_to=crop if fixed_shape else None)
        if not shuffle:
            return
