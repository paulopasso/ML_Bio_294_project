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
from laprot.constants import (AA3, ATOM37, ATOM37_INDEX, CHI_ATOMS,
                              CHI_PI_PERIODIC)
from laprot.features import (SIDECHAIN_SLOTS, backbone_torsions, chi_angles,
                             load_atom37)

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


def test_labels() -> None:
    """Undefined labels must be dropped whatever dtype pandas uses this year.

    This is a regression test for a bug that silently changed a headline table.
    ALA and GLY have no chi1, so `rotamer_state` gives them "", and the guard
    that dropped those rows tested `dtype == object` -- true in pandas 2, FALSE
    in pandas 3, where string columns have their own `str` dtype. The rotamer
    probes quietly became a 4-class problem with a class residue identity
    predicts perfectly.
    """
    import pandas as pd
    from laprot.labels import defined, is_categorical
    print(f"\nlabel handling (pandas {pd.__version__})")

    lab = ["m", "t", "", "p", None]
    for name, s in (("object", pd.Series(lab, dtype=object)),
                    ("str", pd.Series(lab, dtype="str"))):
        check(f"{name} column recognised as categorical", is_categorical(s))
        check(f'{name} column drops "" and None',
              defined(s).tolist() == [True, True, False, True, False],
              f"kept {defined(s).sum()} of 5")
    check("numeric column keeps every non-NaN row",
          defined(pd.Series([1.0, 0.0, np.nan])).tolist() == [True, True, False])

    # and the probe helper has to agree, since that is where it mattered
    from laprot.probes import _common_rows
    df = pd.DataFrame(dict(rotamer=pd.Series(["m", "", "t"], dtype="str"),
                           **{f"z{k}": [0.0, 1.0, 2.0] for k in range(8)}))
    check("probe row selection drops the undefined class",
          _common_rows(df, ["z"], "rotamer").tolist() == [True, False, True])


def test_sidechain_slots() -> None:
    """The side-chain atom set must be the complement of the main chain."""
    print("\natom37 side-chain slots")
    names = [ATOM37[i] for i in SIDECHAIN_SLOTS]
    check("CB counts as side chain", "CB" in names)
    check("no main-chain atom counted",
          not ({"N", "CA", "C", "O", "OXT"} & set(names)),
          f"{len(names)} slots")
    check("CB sits before the backbone O, so a column slice cannot work",
          ATOM37_INDEX["CB"] < ATOM37_INDEX["O"])


def test_circular() -> None:
    print("\ncircular statistics")
    a = np.array([179.0, -179.0, 90.0, -90.0, 0.0])
    check("sin/cos round trip", np.allclose(from_sincos(to_sincos(a)), a, atol=1e-9))
    check("wrapped error across +/-180",
          abs(angle_error(179.0, -179.0) - (-2.0)) < 1e-9,
          f"179 vs -179 -> {angle_error(179.0, -179.0):+.1f} deg")
    check("180-periodic error",
          abs(angle_error(10.0, 170.0, 180.0) - 20.0) < 1e-9)

    # best_constant_mae underwrites every "the probe beats the trivial
    # baseline" claim in sections 3, 3b and 3c, so it gets a regression test.
    # Two properties: it is never worse than the circular mean under MAE (the
    # circular mean minimises squared chordal error instead), and on a
    # symmetric unimodal sample the two agree.
    from laprot.circular import best_constant_mae, circ_mean
    rng = np.random.default_rng(0)
    sym = circ_mean(rng.normal(40.0, 20.0, 20000))
    bc_sym, mae_sym = best_constant_mae(rng.normal(40.0, 20.0, 20000))
    check("best constant == circular mean when symmetric and unimodal",
          abs(angle_error(bc_sym, sym)) < 2.0,
          f"best {bc_sym:+.1f} vs circular mean {sym:+.1f} deg")
    # a skewed trimodal mixture, the shape chi1 actually has
    skew = np.concatenate([rng.normal(-65, 12, 12000), rng.normal(180, 15, 6000),
                           rng.normal(60, 12, 2000)])
    cm = circ_mean(skew)
    bc, bc_mae = best_constant_mae(skew)
    cm_mae = float(np.abs(angle_error(cm, skew)).mean())
    check("best constant beats the circular mean under MAE when skewed",
          bc_mae <= cm_mae + 1e-9,
          f"best {bc_mae:.2f} deg at {bc:+.1f} vs circular mean {cm_mae:.2f} "
          f"deg at {cm:+.1f}")
    # and it really is the grid minimum: no nearby constant does better
    probe = min(float(np.abs(angle_error(bc + d, skew)).mean())
                for d in (-4.0, -2.0, 2.0, 4.0))
    check("best constant is a true minimum", bc_mae <= probe + 1e-9)


def test_rotations() -> None:
    """Random orientations must actually be uniform.

    Regression test for a sampler that looked right and was not: QR of a
    Gaussian with a global determinant flip gives proper rotations biased
    toward large angles, which quietly biases every average over orientations
    (sections 1, 1b, 1c). Checked against the Haar angle density rather than
    argued, with a tolerance loose enough not to flake on 20,000 samples.
    """
    print("\nrandom rotations are Haar on SO(3)")
    from laprot.rotations import random_rotation, rodrigues
    rng = np.random.default_rng(0)
    Rs = [random_rotation(rng) for _ in range(20000)]

    worst_orth = max(float(np.abs(R.T @ R - np.eye(3)).max()) for R in Rs[:200])
    check("orthonormal", worst_orth < 1e-12, f"max |R^T R - I| {worst_orth:.1e}")
    check("proper (det = +1)",
          all(abs(np.linalg.det(R) - 1) < 1e-12 for R in Rs[:200]))

    ang = np.arccos(np.clip([(np.trace(R) - 1) / 2 for R in Rs], -1, 1))
    # Kolmogorov-Smirnov statistic against the Haar CDF (t - sin t)/pi
    x = np.sort(ang)
    emp = np.arange(1, len(x) + 1) / len(x)
    D = float(np.abs(emp - (x - np.sin(x)) / np.pi).max())
    check("angle distribution matches (1-cos t)/pi", D < 0.02,
          f"KS D={D:.4f} (the buggy sampler gave 0.22)")
    check("mean angle = pi/2 + 2/pi",
          abs(ang.mean() - (np.pi / 2 + 2 / np.pi)) < 0.02,
          f"{ang.mean():.4f} vs {np.pi / 2 + 2 / np.pi:.4f}")

    # the property irreps.py's Schur argument actually needs
    M = np.diag([3.0, 1.0, 0.5])
    avg = np.mean([R @ M @ R.T for R in Rs[:5000]], axis=0)
    off = float(np.abs(avg - np.eye(3) * np.trace(M) / 3).max())
    check("E[R M R^T] is isotropic", off < 0.05, f"max deviation {off:.4f}")

    r = rodrigues(np.array([0.0, 0.0, 1.0]), np.pi / 2)
    check("rodrigues: 90 deg about z maps x -> y",
          np.allclose(r @ np.array([1.0, 0, 0]), [0, 1, 0], atol=1e-12))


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


def test_knob() -> None:
    """Guards on the steering machinery, each for a bug that actually happened."""
    import numpy as np
    import pandas as pd
    from laprot import knob
    from laprot.constants import AA3
    from laprot.features import chi_angles

    print("\nknob (latent steering)")

    # chi_angles silently returned ALL-NaN when `resname` was a Python list,
    # because the comparison inside is vectorised and `list == str` is the
    # scalar False. That is a wrong answer dressed as a side-chain-free
    # protein, so both the list case and the length check are pinned here.
    X = np.zeros((3, 37, 3))
    X[:, 0] = [0, 0, 0]; X[:, 1] = [1.5, 0, 0]
    X[:, 3] = [2.0, 1.4, 0]; X[:, 5] = [3.4, 1.4, 0.5]
    M = np.zeros((3, 37), bool); M[:, [0, 1, 3, 5]] = True
    as_list = chi_angles(X, M, ["LEU", "LEU", "LEU"])
    as_arr = chi_angles(X, M, np.array(["LEU", "LEU", "LEU"], dtype=object))
    check("chi_angles accepts a list (no silent all-NaN)",
          np.allclose(as_list, as_arr, equal_nan=True)
          and not np.isnan(as_list[:, 0]).all(),
          f"chi1 = {as_list[0, 0]:.1f} deg")
    try:
        chi_angles(X, M, ["LEU", "LEU"])
        ok = False
    except AssertionError:
        ok = True
    check("chi_angles rejects a length mismatch", ok)

    # A direction must be unit length and its dose unit positive, else "dose"
    # is not a number of source-cloud standard deviations and the curves of
    # different residue types are not comparable.
    rng = np.random.default_rng(0)
    Z = np.vstack([rng.normal(size=(200, 8)), rng.normal(size=(200, 8)) + 2.0])
    st = np.array(["m"] * 200 + ["t"] * 200)
    d, sd = knob.state_direction(Z, st, "m", "t")
    check("state_direction is unit length", abs(np.linalg.norm(d) - 1) < 1e-9)
    check("dose unit > 0", sd > 0, f"{sd:.3f}")
    check("direction points from source to target",
          float((Z[st == "t"].mean(0) - Z[st == "m"].mean(0)) @ d) > 0)

    # The transport plan must only ever move surplus into deficit, and must
    # not move a residue twice -- a double-booked residue would be counted as
    # two successful edits while only one could land.
    nat = np.full(20, 0.05)
    aa = np.array([0] * 60 + [1] * 40)
    mu = {a: rng.normal(size=8) for a in AA3}
    el = np.ones(100, bool)
    plan = knob.transport_plan(aa, nat, mu, el, np.random.default_rng(1))
    idx = [i for i, _, _ in plan]
    check("transport plan edits each residue at most once",
          len(idx) == len(set(idx)), f"{len(plan)} edits")
    check("transport plan never targets the source type",
          all(a != b for _, a, b in plan))
    check("transport plan only drains surplus types",
          all(aa[i] == a for i, a, _ in plan))
    floor = knob.plan_floor(aa, nat, mu, el)
    check("plan floor is below the starting TVD",
          floor < knob.tvd(aa, nat), f"floor {floor:.4f} vs {knob.tvd(aa, nat):.4f}")

    # `pick` exists to remove a positional confound; if both strategies gave
    # the same residues the option would be a lie.
    p_first = knob.transport_plan(aa, nat, mu, el, np.random.default_rng(1), "first")
    check("pick=random differs from pick=first",
          [i for i, _, _ in p_first] != idx)

    # The transport map must land a transported residue INSIDE the target
    # island, which a plain translation does not when the islands differ in
    # shape -- and that is the common case, not the exception.
    rng2 = np.random.default_rng(7)
    A = rng2.normal(size=(600, 8)) * np.array([3, 3, 3, .2, .2, .2, .2, .2])
    B = rng2.normal(size=(600, 8)) * np.array([.2, .2, .2, 3, 3, 3, .2, .2]) + 5
    tr = pd.DataFrame(np.vstack([A, B]), columns=knob.Z)
    tr["aa3"] = ["ALA"] * 600 + ["TRP"] * 600
    isl = knob.fit_islands(tr, knob.Z)
    zs = A[:200]
    d_tr = np.median([knob.mahalanobis_off(isl, "TRP", z + (isl["TRP"]["mu"] - isl["ALA"]["mu"])) for z in zs])
    d_ot = np.median([knob.mahalanobis_off(isl, "TRP", z + knob.ot_edit(isl, "ALA", "TRP", z)) for z in zs])
    d_re = np.median([knob.mahalanobis_off(isl, "TRP", z) for z in B[:200]])
    check("transport map lands inside the target island",
          d_ot < 0.5 * d_tr and d_ot < 2.5 * d_re,
          f"translate {d_tr:.1f} sd, transport {d_ot:.2f}, real {d_re:.2f}")
    check("shrink keeps the fraction of offset it says",
          np.allclose(knob.shrink_edit(isl, "ALA", "TRP", zs[0], 1.0),
                      isl["TRP"]["mu"] - isl["ALA"]["mu"]),
          "lam=1 is exactly a translation")

    # The analytic Jacobian must equal finite differences, or the whole
    # frame-conditioned pullback is built on a wrong derivative.
    rngF = np.random.default_rng(11)
    nF = 500
    zrF = rngF.normal(size=(nF, 8))
    rmF = np.array([np.linalg.qr(rngF.normal(size=(3, 3)))[0].reshape(-1)
                    for _ in range(nF)])
    zcF = np.einsum("ni,nij->nj", zrF, rmF[:, :8][:, :, None] * np.ones(8)) \
        + 0.3 * zrF + rngF.normal(scale=0.01, size=(nF, 8))
    fm = knob.FrameMap(zrF, rmF, zcF)
    J = fm.jac(rmF[0])
    Jfd = np.empty((8, 8))
    base = fm(np.zeros((1, 8)), rmF[0][None])[0]
    for j in range(8):
        e = np.zeros((1, 8)); e[0, j] = 1.0
        Jfd[:, j] = fm(e, rmF[0][None])[0] - base
    check("analytic frame Jacobian equals finite differences",
          np.allclose(J, Jfd, atol=1e-8),
          f"max abs difference {np.abs(J - Jfd).max():.2e}")
    check("Jacobian depends on the frame, not on z",
          not np.allclose(fm.jac(rmF[0]), fm.jac(rmF[1]), atol=1e-6),
          "a frame-independent Jacobian would mean the outer-product "
          "features carry nothing")
    check("pulled-back direction is unit length",
          abs(np.linalg.norm(fm.pull_back(np.eye(8)[0], rmF[0])) - 1) < 1e-9,
          "dose units are only comparable if the direction is normalised")

    # The strict-hit machinery. A rotamer well centre must read as zero
    # distance and a bin boundary as far from any centre, or "in the well"
    # means nothing.
    check("rotamer well distance is zero at the well centres",
          all(knob.rotamer_well_distance(c) < 1e-9 for c in (60, 180, -60)),
          "the Dunbrack centres are +60 / 180 / -60")
    check("rotamer well distance is large at the bin boundaries",
          all(knob.rotamer_well_distance(b) > 55 for b in (0, 120, -120)),
          f"at chi1=120 the nearest centre is "
          f"{knob.rotamer_well_distance(120.0):.0f} deg away")

    # The conditional rate must count only residues that actually moved, and
    # must not credit a move to the wrong bin.
    k, m = knob.conditional_hit(["t", "p", "m", ""], ["t", "t", "t", "t"],
                                ["m", "m", "m", "m"])
    check("conditional hit counts moves, not non-moves",
          (k, m) == (1, 2),
          "t counts as a hit, p as a move that missed, m as no move, "
          "'' as undefined")

    # A geometry reference built from clean synthetic residues must call them
    # clean, and must flag a stretched bond.
    cg = np.zeros((40, 37, 3))
    mg = np.zeros((40, 37), dtype=bool)
    iCA, iCB, iCG = (ATOM37_INDEX[a] for a in ("CA", "CB", "CG"))
    for n in range(40):
        cg[n, iCA] = [0, 0, 0]
        cg[n, iCB] = [1.53, 0, 0]
        cg[n, iCG] = [1.53 + 0.75, 1.3, 0]
        mg[n, [iCA, iCB, iCG]] = True
    rn = np.array(["LEU"] * 40, dtype=object)
    gref = knob.sidechain_geometry_reference(cg, mg, rn)
    wb0, _ = knob.geometry_violation(gref, cg, mg, "LEU", 0)
    bad = cg.copy()
    bad[0, iCG] = [1.53 + 1.5, 1.3, 0]      # stretch CB-CG by ~0.7 A
    wb1, _ = knob.geometry_violation(gref, bad, mg, "LEU", 0)
    check("geometry reference calls its own residues clean",
          wb0 < 1e-6, f"worst bond deviation {wb0:.2e} A")
    check("geometry reference flags a stretched bond",
          wb1 > 0.3, f"worst bond deviation {wb1:.3f} A after stretching "
                     f"CB-CG")
    check("geometry violation is NaN for an unknown residue type",
          not np.isfinite(knob.geometry_violation(gref, cg, mg, "TRP", 0)[0]),
          "a missing reference must read as unknown, never as clean")

    # Statistics helpers: a z of zero for identical rates, and a CI that
    # brackets the mean.
    check("two_prop_z is 0 for equal rates",
          abs(knob.two_prop_z(50, 100, 50, 100)) < 1e-12)
    lo, hi = knob.boot_ci(np.r_[np.ones(80), np.zeros(20)])
    check("boot_ci brackets the mean", lo < 0.8 < hi, f"[{lo:.3f}, {hi:.3f}]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="store_true", help="also test the checkpoint")
    ap.add_argument("--pdb", type=Path, default=None)
    ap.add_argument("--ckpt", type=Path, default=REPO / "checkpoints/AE1_ucond_512.ckpt")
    args = ap.parse_args()

    pdb = args.pdb or next(iter(sorted((REPO / "data/structures").glob("*.pdb"))), None)
    test_constants()
    test_labels()
    test_sidechain_slots()
    test_circular()
    test_rotations()
    test_knob()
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
