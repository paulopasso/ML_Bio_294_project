#!/usr/bin/env python
"""Checks that have to hold for any AE2 number to mean anything.

    python scripts/ae2_selftest.py

Every one of these guards a mistake that would be silent and would look like
a result:

  1. the pinned restype atom mask still equals the vendored openfold table;
  2. the torch angle features equal `laprot.features`' numpy reference,
     including the omega convention and the NaN pattern across chain breaks;
  3. the Ca-trace frames are orthonormal, right-handed and exactly
     equivariant -- including at chain ends, where the first implementation
     fell back to world axes and quietly was not;
  4. arm `local` is invariant in z and equivariant in its output to float
     precision, at initialisation AND after training;
  5. arm `global` is NOT -- without which (4) could just mean the test is
     broken;
  6. the loss never scores an atom the residue type does not have.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from laprot import features as Fx
from laprot.ae2.atoms import RESTYPE_ATOM37_MASK
from laprot.ae2.data import Cache, collate
from laprot.ae2.frames import ca_frames, relative_frames, to_global, to_local
from laprot.ae2.model import build
from laprot.constants import AA3

OK, FAIL = "  ok  ", " FAIL "
status = {"n": 0, "bad": 0}


def check(name: str, cond: bool, detail: str = "") -> None:
    status["n"] += 1
    status["bad"] += not cond
    print(f"[{OK if cond else FAIL}] {name}" + (f" — {detail}" if detail else ""))


def rand_rot(rng) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return Q * np.sign(np.linalg.det(Q))


def main() -> None:
    cache = Path("data/ae2_cache.npz")
    if not cache.exists():
        print(f"no cache at {cache}; run scripts/ae2_cache.py first")
        sys.exit(2)
    val = Cache(cache, "val")
    rng = np.random.default_rng(0)

    # 1. the pinned atom table
    try:
        sys.path[:0] = ["vendor/shims", "vendor/la-proteina"]
        from openfold.np.residue_constants import RESTYPE_ATOM37_MASK as REF
        same = np.array_equal(RESTYPE_ATOM37_MASK, np.asarray(REF).astype(bool))
        check("pinned restype atom mask == vendored openfold", same)
    except Exception as e:
        check("pinned restype atom mask == vendored openfold", False, f"{type(e).__name__}: {e}")
    check("OXT (slot 36) belongs to no residue type",
          not RESTYPE_ATOM37_MASK[:, 36].any())

    # 2. angle features against the numpy reference
    worst, nan_mismatch = 0.0, 0
    for i in range(6):
        p = val.protein(i)
        b = collate([p])
        res3 = np.array([AA3[a] for a in p["aatype"]], dtype=object)
        bb = Fx.backbone_torsions(p["coords"], p["mask"], p["resseq"])
        chi = Fx.chi_angles(p["coords"], p["mask"], res3)
        mine_bb = np.degrees(b["bb_angles"][0].numpy())
        mine_chi = np.degrees(b["chi_angles"][0].numpy())
        for k, nm in enumerate(("phi", "psi", "omega")):
            ref = bb[nm]
            nan_mismatch += int(np.isfinite(ref).sum() != np.isfinite(mine_bb[:, k]).sum())
            m = np.isfinite(ref) & np.isfinite(mine_bb[:, k])
            if m.any():
                worst = max(worst, np.abs((mine_bb[m, k] - ref[m] + 180) % 360 - 180).max())
        for k in range(4):
            ref = chi[:, k]
            nan_mismatch += int(np.isfinite(ref).sum() != np.isfinite(mine_chi[:, k]).sum())
            m = np.isfinite(ref) & np.isfinite(mine_chi[:, k])
            if m.any():
                worst = max(worst, np.abs((mine_chi[m, k] - ref[m] + 180) % 360 - 180).max())
    check("torch angles == numpy reference", worst < 0.01, f"max {worst:.1e} deg")
    check("torch angles have the same NaN pattern", nan_mismatch == 0,
          f"{nan_mismatch} mismatches")

    # 3. frames
    ca = torch.as_tensor(rng.normal(size=(4, 40, 3)), dtype=torch.float32)
    mask = torch.ones(4, 40, dtype=torch.bool)
    mask[1, 25:] = False
    mask[2, 33:] = False
    R, ok = ca_frames(ca, mask)
    check("frames orthonormal",
          float((R @ R.transpose(-1, -2) - torch.eye(3)).abs().max()) < 1e-5)
    check("frames right-handed", float(R.det().min()) > 0.999)
    Q = torch.as_tensor(rand_rot(rng), dtype=torch.float32)
    R2, ok2 = ca_frames(ca @ Q.T, mask)
    err = float((R2 - R @ Q.T).abs().max())
    check("frames exactly equivariant EVERYWHERE (ends included)", err < 1e-4,
          f"max {err:.1e}")
    check("frame validity flag is rotation-independent", bool((ok == ok2).all()))
    x = torch.as_tensor(rng.normal(size=(4, 40, 37, 3)), dtype=torch.float32)
    check("to_local / to_global round trip",
          float((to_global(to_local(x, ca, R), ca, R) - x).abs().max()) < 1e-4)
    check("local coordinates are rotation-invariant",
          float((to_local(x @ Q.T, ca @ Q.T, R2) - to_local(x, ca, R)).abs().max()) < 1e-4)
    check("relative frames are rotation-invariant",
          float((relative_frames(R2) - relative_frames(R)).abs().max()) < 1e-4)

    # 4/5. end-to-end invariance, at init and from any trained checkpoints
    items = [val.protein(i) for i in range(3)]
    for it in items:
        for k in ("coords", "mask", "aatype", "plddt", "resseq"):
            it[k] = it[k][:72]
    Q = rand_rot(rng)
    rot = [{**it, "coords": it["coords"] @ Q.T} for it in items]

    def invariance(model, device="cpu"):
        b0, b1 = collate(items, device=device), collate(rot, device=device)
        with torch.no_grad():
            e0, d0 = model(b0, sample=False)
            e1, d1 = model(b1, sample=False)
        m, am = b0["mask"], b0["atom_mask"]
        Qt = torch.as_tensor(Q, dtype=torch.float32, device=device)
        dz = float((e0["z"] - e1["z"])[m].abs().max())
        dx = float(((d0["coords_nm"] @ Qt.T) - d1["coords_nm"])[am].abs().max())
        dl = float((d0["seq_logits"] - d1["seq_logits"])[m].abs().max())
        return dz, dx, dl

    for arm, want_invariant in (("local", True), ("global", False)):
        torch.manual_seed(0)
        m = build(arm=arm, token_dim=128, pair_dim=48, enc_layers=3,
                  dec_layers=3, nheads=4).eval()
        torch.nn.init.normal_(m.to_coords.weight, std=0.1)  # zero init is vacuous
        dz, dx, dl = invariance(m)
        good = (max(dz, dx, dl) < 1e-3) if want_invariant else (max(dz, dx) > 0.1)
        check(f"arm {arm}: {'invariant' if want_invariant else 'frame-DEPENDENT'} at init",
              good, f"|dz| {dz:.1e} |dx| {dx:.1e} nm |dlogit| {dl:.1e}")

    for ck in sorted(Path("checkpoints/ae2").glob("*.pt")) if Path("checkpoints/ae2").exists() else []:
        from scripts.ae2_eval import load  # noqa: E402
        try:
            model, _ = load(ck, "cpu")
        except Exception as e:
            check(f"trained {ck.stem}: loads", False, f"{type(e).__name__}: {e}")
            continue
        dz, dx, dl = invariance(model)
        want = model.cfg.arm == "local"
        good = (max(dz, dx, dl) < 1e-3) if want else (max(dz, dx) > 0.1)
        check(f"trained {ck.stem} ({model.cfg.arm}): "
              f"{'invariant' if want else 'frame-DEPENDENT'}",
              good, f"|dz| {dz:.1e} |dx| {dx:.1e} nm")

    # 6. the loss never scores an impossible atom
    b = collate([val.protein(7)])
    typed = torch.as_tensor(RESTYPE_ATOM37_MASK)[b["aatype"].clamp(0, 20)]
    check("loss mask subset of representable atoms",
          bool((b["atom_mask"] & ~typed).sum() == 0))
    check("encoder still sees the unrestricted mask",
          int(b["atom_mask_in"].sum()) >= int(b["atom_mask"].sum()))

    print(f"\n{status['n'] - status['bad']}/{status['n']} checks passed")
    sys.exit(1 if status["bad"] else 0)


if __name__ == "__main__":
    main()
