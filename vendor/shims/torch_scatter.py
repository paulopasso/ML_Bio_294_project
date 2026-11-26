"""Minimal pure-torch stand-in for the `torch_scatter` extension.

la-proteina imports `scatter_mean` at module scope in `nn/feature_factory.py`
but only uses it for the CATH fold-code feature, which the autoencoder does
not use. Installing the compiled extension would pin torch exactly; this is a
faithful reimplementation instead, so nothing is silently broken if it is hit.
"""
from __future__ import annotations

import torch


def scatter_mean(src: torch.Tensor, index: torch.Tensor, dim: int = 0,
                 dim_size: int | None = None) -> torch.Tensor:
    if dim < 0:
        dim += src.dim()
    if dim_size is None:
        dim_size = int(index.max()) + 1 if index.numel() else 0

    shape = list(src.shape)
    shape[dim] = dim_size
    out = src.new_zeros(shape)
    cnt = src.new_zeros(dim_size)

    view = [1] * src.dim()
    view[dim] = -1
    idx = index.view(view).expand_as(src)
    out.scatter_add_(dim, idx, src)
    cnt.index_add_(0, index, torch.ones_like(index, dtype=src.dtype))

    cshape = [1] * src.dim()
    cshape[dim] = dim_size
    return out / cnt.clamp(min=1).view(cshape)
