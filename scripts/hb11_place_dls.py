"""Phase C: swap ONLY the latent operator in Agent 4's placement descent.

Agent 4's `scripts/a4_placement.py:descend()` runs

    z <- z - alpha * (rms(z)/rms(g)) * g ,     g = dE/dz = J^T dE/dcoords

which is the J^T (adjoint / plain-gradient) arm. This script keeps the
objective, bank, step rule, step size, decoder, iteration budget, seeds and
evaluation code identical and changes only the direction:

    A1  JT    d = g                                 (Agent 4's arm)
    A2  DLS   d = (J^T J + lam^2 I)^-1 g            per-residue block
    A3  Jp    d = (J^T J + eps I)^-1 g, eps -> 0    (Gauss-Newton / pinv)
    A4  rand  d = random, matched relative step
    A0  control, 0 iterations

Because every arm is renormalised by the same relative-step rule, all arms take
the SAME relative latent step at every iteration, so only the direction
differs. That is the matched-latent-magnitude comparison; the matched-ACHIEVED-
GAIN comparison is done in analysis by interpolating each arm's dose-response.

lam is the hyperparameter FROZEN in Phase A, transferred in its scale-free
form lam = 1.0 * median(sv(J)), evaluated per residue on that residue's own
decoder Jacobian. It is not re-tuned here.

J is the DECODER Jacobian d(coords_i)/d(z_i), taken block-diagonally per
residue by central differences: perturbing dimension k of EVERY residue at once
costs one decode and yields all diagonal blocks' k-th columns, provided
cross-residue coupling is negligible. That is an approximation; its error is
measured against laprot.jacobian.latent_jacobian in --check mode and reported.
"""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from a4_guide import PhysicalObjective, decode_grad  # noqa: E402
from a4_projection import contacts  # noqa: E402
from a4_projection import geom as covalent_geom  # noqa: E402
from a4_placement import hyd_rsa  # noqa: E402
from exp_correction_noise import measure  # noqa: E402
from laprot.constants import AA3  # noqa: E402
from laprot.encoder import Autoencoder, _add_paths  # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc  # noqa: E402

AE = "checkpoints/AE1_ucond_512.ckpt"
BANK = Path("results/a4_samples.npz")
ITERS = [0, 2, 5, 10, 20, 30, 40]      # 30 = Agent 4's setting
ALPHA = 3e-3                            # Agent 4's usable step size
LAM_MULT = 1.0                          # frozen in Phase A
EPS_FD = 1e-2


def block_jacobians(ae, z, ca, eps=EPS_FD):
    """Block-diagonal decoder Jacobians J[i] = d(coords_i)/d(z_i), (L,111,8).

    Central differences. Perturbing dimension k of every residue at once gives
    every block's k-th column in two decodes, assuming cross-residue coupling
    is negligible (measured: see --check).
    """
    L = z.shape[0]
    J = np.zeros((L, 111, 8))
    for k in range(8):
        zp, zm = z.copy(), z.copy()
        zp[:, k] += eps
        zm[:, k] -= eps
        cp = ae.decode(zp[None], ca)["coords_ang"][0].reshape(L, -1)
        cm = ae.decode(zm[None], ca)["coords_ang"][0].reshape(L, -1)
        J[:, :, k] = (cp - cm) / (2 * eps)
    return J


def direction(arm, g, J, rng):
    """Map the raw gradient g (L,8) to this arm's update direction."""
    if arm == "JT":
        return g.copy()
    if arm == "rand":
        v = rng.normal(size=g.shape)
        return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12) \
            * np.linalg.norm(g, axis=-1, keepdims=True)
    out = np.zeros_like(g)
    for i in range(len(g)):
        Gi = J[i].T @ J[i]
        sv = np.linalg.svd(J[i], compute_uv=False)
        if arm == "DLS":
            lam2 = (LAM_MULT * float(np.median(sv))) ** 2
        else:                                   # Jp: Gauss-Newton, eps -> 0
            lam2 = (1e-6 * float(sv[0])) ** 2
        out[i] = np.linalg.solve(Gi + lam2 * np.eye(8), g[i])
    return out


def descend(ae, z0, ca0, obj, arm, alpha, iters, rng):
    """Agent 4's update rule, with the direction replaced per arm."""
    z = z0.copy()
    ca_t = torch.tensor(ca0[None], dtype=torch.float32)
    first = None
    for _ in range(iters):
        zt = torch.tensor(z[None], dtype=torch.float32).requires_grad_(True)
        with torch.enable_grad():
            coords, lg, am = decode_grad(ae, zt, ca_t)
            E, _ = obj(coords, lg, am)
            E.backward()
        g = zt.grad[0].numpy()
        J = (block_jacobians(ae, z, ca0)
             if arm in ("DLS", "Jp") else None)
        d = direction(arm, g, J, rng)
        if first is None:
            first = d.copy()
        # IDENTICAL relative-step rule to Agent 4's, so every arm takes the
        # same relative latent step and only the direction differs.
        dr = np.linalg.norm(d) / np.sqrt(d.size)
        zr = np.linalg.norm(z) / np.sqrt(z.size)
        z = z - alpha * (zr / (dr + 1e-12)) * d
    disp = float(np.linalg.norm(z - z0, axis=-1).mean()
                 / np.linalg.norm(z0, axis=-1).mean())
    return z, disp, first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="hinoise")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--arms", nargs="+",
                    default=["JT", "DLS", "Jp", "rand"])
    ap.add_argument("--iters", nargs="+", type=int, default=ITERS)
    ap.add_argument("--check", action="store_true",
                    help="validate the block-diagonal Jacobian and exit")
    ap.add_argument("--out", default="results/hb/hb11_place.parquet")
    a = ap.parse_args()

    bank = dict(np.load(BANK, allow_pickle=True))
    key = f"{a.src}_s{a.seed}"
    Z, CA, AAb = bank[f"{key}_z"], bank[f"{key}_ca"], bank[f"{key}_aa"]
    ae = Autoencoder(AE)
    obj = PhysicalObjective(w_rep=1.0, w_place=1.0)

    # ---- block-diagonal Jacobian validation ---------------------------
    if a.check:
        from laprot.jacobian import latent_jacobian
        Jb = block_jacobians(ae, Z[0].astype(float), CA[0].astype(float))
        errs, offs = [], []
        for i in (3, 20, 64, 100):
            Jfull = latent_jacobian(ae, Z[0].astype(float),
                                    CA[0].astype(float), i)
            Jf = np.asarray(Jfull).reshape(-1, 8)
            self_blk = Jf[i * 111:(i + 1) * 111] if Jf.shape[0] > 111 else Jf
            num = np.linalg.norm(self_blk - Jb[i])
            errs.append(num / (np.linalg.norm(self_blk) + 1e-12))
            if Jf.shape[0] > 111:
                off = np.concatenate([Jf[:i * 111], Jf[(i + 1) * 111:]])
                offs.append(np.linalg.norm(off) / np.linalg.norm(Jf))
        print(f"block-diagonal self-block relative error: "
              f"{np.mean(errs):.4f} (max {np.max(errs):.4f})")
        if offs:
            print(f"off-diagonal energy fraction of the full Jacobian: "
                  f"{np.mean(offs):.4f} -- this is what the block-diagonal "
                  f"approximation discards")
        json.dump(dict(self_block_rel_err=round(float(np.mean(errs)), 5),
                       offdiag_energy_frac=(round(float(np.mean(offs)), 5)
                                            if offs else None)),
                  open("results/hb/hb11_jaccheck.json", "w"), indent=2)
        return

    rows, firsts = [], {}
    t0 = time.time()
    for arm in a.arms:
        for it in a.iters:
            rng = np.random.default_rng(1000 + a.seed)   # same per arm/iter
            for b in range(min(a.n, len(Z))):
                z0, ca0 = Z[b].astype(float), CA[b].astype(float)
                if it == 0:
                    znew, disp, first = z0, 0.0, None
                else:
                    znew, disp, first = descend(ae, z0, ca0, obj, arm,
                                                ALPHA, it, rng)
                if it == a.iters[-1] and b == 0 and first is not None:
                    firsts[arm] = first
                d = ae.decode(znew, ca0)
                X, aa = d["coords_ang"], d["aatype"]
                am = torch.tensor(rc.restype_atom37_mask[np.clip(aa, 0, 19)]
                                  .astype(bool))
                cg = covalent_geom(torch.tensor(X, dtype=torch.float32),
                                   am, len(aa))
                m = measure(X, aa) or {}
                ct = contacts(X, am.numpy(), aa, f"hb11_{arm}_{it}_{b}")
                rows.append(dict(
                    arm=arm, iters=it, sample=b, lat_disp=disp,
                    alpha=ALPHA, lam_mult=LAM_MULT,
                    ident_changed=int((aa != AAb[b]).sum()),
                    **{k: v for k, v in m.items() if np.isscalar(v)},
                    **hyd_rsa(X, aa),
                    **{f"cg_{k}": v for k, v in
                       (cg.items() if isinstance(cg, dict) else [])},
                    **{f"ct_{k}": v for k, v in
                       (ct.items() if isinstance(ct, dict) else [])}))
            print(f"  {arm} it={it}: {time.time() - t0:.0f}s", flush=True)

    # ---- arm-dispatch guard (pre-registered) --------------------------
    print("\nARM-DISPATCH GUARD")
    names = [k for k in firsts]
    ok = True
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            c = float(np.abs(np.corrcoef(firsts[names[x]].ravel(),
                                         firsts[names[y]].ravel())[0, 1]))
            same = np.allclose(firsts[names[x]], firsts[names[y]])
            print(f"  {names[x]} vs {names[y]}: |corr| of first update "
                  f"{c:.4f}, identical={same}")
            if same:
                ok = False
    assert ok, "two arms produced identical update vectors: dispatch is broken"
    print("  PASS: all arms produced distinct update directions")

    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out)
    print(f"\n{len(df)} rows -> {a.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
