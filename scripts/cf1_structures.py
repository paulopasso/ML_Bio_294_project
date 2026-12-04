"""Phase A, step 1: regenerate and SAVE the structures the analysis needs.

hb11 recorded only summary metrics, so the structures behind the -31% H-bond
figure no longer exist on disk. This reruns the exact same descent -- same bank,
objective, step rule, alpha, decoder, seeds -- and saves coordinates so that
every Phase A measurement is re-analysis rather than a new experiment.

Arms saved:
  p0      unmodified La-Proteina decode (the 0-iteration control)
  jt<n>   the J^T intervention at n iterations (n = 5, 10, 20, 30, 40)
  rand30  matched random direction, 30 iterations
  hybrid  DIAGNOSTIC ONLY: jt30 side chains grafted onto p0's backbone

The hybrid is the A-E3 diagnostic. It is connectivity-checked and never scored
as a valid protein.

Units guard: the bank's `ca` is already in NANOMETRES (consecutive CA distance
~0.38). A previous round was invalidated by dividing it by 10 again. Asserted.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from a4_guide import PhysicalObjective, decode_grad          # noqa: E402
from hb11_place_dls import BANK, AE, ALPHA                    # noqa: E402
from laprot.constants import ATOM37_INDEX as A37              # noqa: E402
from laprot.encoder import Autoencoder, _add_paths            # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc               # noqa: E402

iN, iCA, iC, iO = (A37[a] for a in ("N", "CA", "C", "O"))
BB = [iN, iCA, iC, iO]
ITERS = [5, 10, 20, 30, 40]
OUT = Path("results/cf/cf1_structures.npz")


def descend(ae, z0, ca0, obj, iters, arm, rng):
    """Agent 4's descent. arm='JT' is the gradient; 'rand' is matched random."""
    z = z0.copy()
    ca_t = torch.tensor(ca0[None], dtype=torch.float32)
    for _ in range(iters):
        zt = torch.tensor(z[None], dtype=torch.float32).requires_grad_(True)
        with torch.enable_grad():
            coords, lg, am = decode_grad(ae, zt, ca_t)
            E, _ = obj(coords, lg, am)
            E.backward()
        g = zt.grad[0].numpy()
        if arm == "rand":
            v = rng.normal(size=g.shape)
            d = (v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
                 * np.linalg.norm(g, axis=-1, keepdims=True))
        else:
            d = g
        dr = np.linalg.norm(d) / np.sqrt(d.size)
        zr = np.linalg.norm(z) / np.sqrt(z.size)
        z = z - ALPHA * (zr / (dr + 1e-12)) * d
    return z


def main():
    bank = dict(np.load(BANK, allow_pickle=True))
    Z, CA, AAb = (bank["hinoise_s0_z"], bank["hinoise_s0_ca"],
                  bank["hinoise_s0_aa"])
    n = len(Z)

    # ---- coordinate-unit guard (the bug that invalidated a previous run) --
    step = np.linalg.norm(np.diff(CA[0], axis=0), axis=-1).mean()
    print(f"GUARD  mean consecutive CA distance in the bank = {step:.4f}")
    assert 0.30 < step < 0.45, (
        f"bank ca is not in nanometres (got {step:.3f}); do NOT divide by 10")
    print("       -> nanometres, as expected; passed to the decoder unscaled")

    ae = Autoencoder(AE)
    obj = PhysicalObjective(w_rep=1.0, w_place=1.0)
    store, t0 = {}, time.time()

    for b in range(n):
        z0, ca0 = Z[b].astype(float), CA[b].astype(float)
        aa = AAb[b]
        d0 = ae.decode(z0, ca0)
        store[f"p0_{b}_X"] = d0["coords_ang"]
        store[f"p0_{b}_aa"] = d0["aatype"]
        store[f"p0_{b}_z"] = z0
        store[f"ca_{b}"] = ca0
        store[f"aa_bank_{b}"] = aa

        for it in ITERS:
            rng = np.random.default_rng(1000)
            zn = descend(ae, z0, ca0, obj, it, "JT", rng)
            dn = ae.decode(zn, ca0)
            store[f"jt{it}_{b}_X"] = dn["coords_ang"]
            store[f"jt{it}_{b}_aa"] = dn["aatype"]
            store[f"jt{it}_{b}_z"] = zn

        rng = np.random.default_rng(1000)
        zr = descend(ae, z0, ca0, obj, 30, "rand", rng)
        dr = ae.decode(zr, ca0)
        store[f"rand30_{b}_X"] = dr["coords_ang"]
        store[f"rand30_{b}_aa"] = dr["aatype"]
        store[f"rand30_{b}_z"] = zr
        print(f"  protein {b}: {time.time() - t0:.0f}s", flush=True)

    # ---- the A-E3 hybrid: jt30 side chains on p0's backbone --------------
    nbad = 0
    for b in range(n):
        Xh = store[f"jt{30}_{b}_X"].copy()
        Xh[:, BB] = store[f"p0_{b}_X"][:, BB]          # original backbone
        store[f"hybrid_{b}_X"] = Xh
        store[f"hybrid_{b}_aa"] = store[f"jt30_{b}_aa"]
        # connectivity check: peptide C(i)-N(i+1) must stay near 1.329 A
        cn = np.linalg.norm(Xh[1:, iN] - Xh[:-1, iC], axis=-1)
        nbad += int((np.abs(cn - 1.329) > 0.1).sum())
    print(f"\nHYBRID connectivity: {nbad} peptide bonds off 1.329+-0.1 A "
          f"across {n} proteins (backbone is copied verbatim, so 0 expected "
          f"beyond what p0 already had)")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, n=n, iters=ITERS, hybrid_bad_bonds=nbad, **store)
    print(f"\n{n} proteins, {len(store)} arrays -> {OUT} "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
