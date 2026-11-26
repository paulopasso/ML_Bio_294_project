#!/usr/bin/env python
"""Validate the pieces that are easy to get silently wrong.

    python scripts/selftest.py           # fast checks only
    python scripts/selftest.py --model   # also load the checkpoint and round-trip
"""
from __future__ import annotations

import argparse
import importlib.util as iu
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from laprot.circular import angle_error, from_sincos, to_sincos
from laprot.constants import (AA3, ATOM37, CHI_ATOMS, CHI_PI_PERIODIC,
                              AA_INDEX, THREE_TO_ONE)
from laprot.features import backbone_torsions, chi_angles, load_atom37

REPO = Path(__file__).resolve().parent.parent
FAILED = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAILED.append(name)


def test_constants() -> None:
    """Our residue constants must equal the ones the encoder was trained with."""
    print("\nconstants vs vendored openfold")
    rc_path = REPO / "vendor/la-proteina/openfold/np/residue_constants.py"
    if not rc_path.exists():
        print("  [SKIP] vendor/la-proteina not cloned")
        return
    spec = iu.spec_from_file_location("rc", rc_path)
    rc = iu.module_from_spec(spec)
    spec.loader.exec_module(rc)

    check("atom37 ordering", rc.atom_types == ATOM37)
    check("chi atom definitions",
          all(rc.chi_angles_atoms[k] == CHI_ATOMS[k] for k in CHI_ATOMS))
    theirs = {rc.restype_1to3[o]: {i for i, b in enumerate(rc.chi_pi_periodic[j]) if b}
              for j, o in enumerate(rc.restypes)}
    check("pi-periodic chi set",
          all(set(CHI_PI_PERIODIC.get(k, [])) == theirs[k] for k in AA3))
    check("residue_type index order",
          [rc.restype_1to3[o] for o in rc.restypes] == AA3)


def test_circular() -> None:
    print("\ncircular statistics")
    a = np.array([179.0, -179.0, 90.0, -90.0, 0.0])
    check("sin/cos round trip", np.allclose(from_sincos(to_sincos(a)), a, atol=1e-9))
    check("wrapped error across +/-180",
          abs(angle_error(179.0, -179.0) - (-2.0)) < 1e-9,
          f"179 vs -179 -> {angle_error(179.0, -179.0):+.1f} deg")
    check("180-periodic error",
          abs(angle_error(10.0, 170.0, 180.0) - 20.0) < 1e-9)


def test_torsions(pdb: Path) -> None:
    """Our dihedrals must agree with an independent implementation."""
    print(f"\ntorsions vs mdtraj  ({pdb.name})")
    import mdtraj as md

    st = load_atom37(pdb)
    mine = chi_angles(st["coords"], st["mask"], st["resname"])
    bb = backbone_torsions(st["coords"], st["mask"], st["resseq"])
    t = md.load(str(pdb))

    worst = 0.0
    for k, fn in enumerate([md.compute_chi1, md.compute_chi2,
                            md.compute_chi3, md.compute_chi4]):
        idx, ang = fn(t)
        if not len(idx):
            continue
        ref = np.degrees(ang[0])
        res = np.array([t.topology.atom(i[1]).residue.index for i in idx])
        per = np.array([180.0 if k in CHI_PI_PERIODIC.get(r, []) else 360.0
                        for r in st["resname"][res]])
        ok = ~np.isnan(mine[res, k])
        worst = max(worst, float(np.abs(angle_error(mine[res, k][ok], ref[ok], per[ok])).max()))
    check("chi1-chi4", worst < 1e-3, f"max |diff| {worst:.2e} deg")

    for name, fn in (("phi", md.compute_phi), ("psi", md.compute_psi)):
        ref = np.degrees(fn(t)[1][0])
        got = bb[name][~np.isnan(bb[name])]
        d = float(np.abs(angle_error(got, ref)).max())
        check(name, d < 1e-3, f"max |diff| {d:.2e} deg")


def test_model(pdb: Path, ckpt: Path) -> None:
    """Reproduce the paper's autoencoder fidelity; this validates the batch dict."""
    print(f"\nautoencoder round trip  ({pdb.name})")
    if not ckpt.exists():
        print(f"  [SKIP] {ckpt} not present")
        return
    from laprot.encoder import Autoencoder
    from laprot.recon import roundtrip

    ae = Autoencoder(str(ckpt))
    r = roundtrip(ae, pdb, pdb.stem)
    check("sequence recovery == 1", r.seq_ok.all(),
          f"{r.seq_ok.mean():.4f} (paper: 1.0)")
    check("all-atom RMSD < 0.2 A", r.res_rmsd.mean() < 0.2,
          f"{r.res_rmsd.mean():.3f} A (paper: ~0.12)")
    check("chi1 MAE < 5 deg", r.chi1_err.mean() < 5.0, f"{r.chi1_err.mean():.2f} deg")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="store_true", help="also test the checkpoint")
    ap.add_argument("--pdb", type=Path, default=None)
    ap.add_argument("--ckpt", type=Path, default=REPO / "checkpoints/AE1_ucond_512.ckpt")
    args = ap.parse_args()

    pdb = args.pdb or next(iter(sorted((REPO / "data/structures").glob("*.pdb"))), None)
    test_constants()
    test_circular()
    if pdb is None:
        print("\n[SKIP] no structures in data/structures; run build_dataset.py first")
    else:
        test_torsions(pdb)
        if args.model:
            test_model(pdb, args.ckpt)

    print(f"\n{'FAILED: ' + ', '.join(FAILED) if FAILED else 'all checks passed'}")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
