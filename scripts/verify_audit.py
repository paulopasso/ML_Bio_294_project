#!/usr/bin/env python
"""Adversarial audit of the implementation behind EXPLORATORY-audit.md.

Nothing here reuses a project utility where an independent implementation is
possible. Sections:

  1  synthetic unit tests on primitives, with answers known in advance
  2  atom-set and mask audit
  3  side-chain atom completeness per arm (the missing-atom confounder)
  4  SASA reimplemented with Biopython, and the odds ratio recomputed
  5  hydrogen bonds reimplemented with donor/acceptor typing
  6  chi1 recomputed from explicit vector algebra
  7  composition-matched odds ratio
  8  known-sign biological controls

Exit status is non-zero if any FAIL line is printed.

    .venv/bin/python scripts/verify_audit.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")
from laprot.constants import (AA3, AA_INDEX, ATOM37, ATOM37_INDEX,  # noqa: E402
                              CHI_ATOMS, MAX_ASA)
from laprot.encoder import _add_paths  # noqa: E402
from laprot.features import chi_angles, dihedral, load_atom37, rotamer_state  # noqa: E402

_add_paths()
from baseline_repack import DISTAL, WELLS, rotate_about  # noqa: E402
from openfold.np import residue_constants as rc  # noqa: E402

RES = Path("results")
FAILS = []
iN, iCA, iC, iCB, iO = (ATOM37_INDEX[a] for a in ("N", "CA", "C", "CB", "O"))


def check(ok: bool, label: str, detail: str = "") -> None:
    tag = "pass" if ok else "FAIL"
    if not ok:
        FAILS.append(label)
    print(f"  [{tag}] {label}" + (f"   {detail}" if detail else ""))


# ---------------------------------------------------------------- section 1
def sec1_primitives() -> None:
    print("\n=== 1. synthetic unit tests on primitives ===")
    # dihedral: build a quadruple with a dihedral we choose exactly
    for want in (0.0, 60.0, -60.0, 90.0, 180.0, -120.0):
        t = np.radians(want)
        p = np.array([[1.0, 0.0, 0.0],            # atom 0
                      [0.0, 0.0, 0.0],            # atom 1  (axis start)
                      [0.0, 0.0, 1.0],            # atom 2  (axis end)
                      [np.cos(t), np.sin(t), 1.0]])   # atom 3
        got = float(dihedral(p[None])[0])
        d = abs(((got - want + 180) % 360) - 180)
        check(d < 1e-6, f"dihedral({want:+.0f} deg)", f"got {got:+.4f}")

    # rotamer_state at well centres and at the documented boundaries
    st = rotamer_state(np.array([-60.0, 180.0, 60.0, 179.0, -179.0]))
    check(list(st[:3]) == ["m", "t", "p"], "rotamer_state at well centres",
          f"got {list(st[:3])}")
    check(st[3] == "t" and st[4] == "t", "rotamer_state across +-180 wrap",
          f"got {st[3]}, {st[4]}")

    # the chi1 rotation operator: rotating by d must change chi1 by exactly d
    # and must leave every backbone atom untouched
    ok_rot, ok_bb, worst = True, True, 0.0
    paths = sorted(Path("data/crystal").glob("*.pdb"))[:3]
    for p in paths:
        s = load_atom37(p)
        aa = np.array([AA_INDEX.get(r, 20) for r in s["resname"]])
        X, M = np.nan_to_num(s["coords"]), s["mask"]
        names = s["resname"]
        for i in range(min(len(names), 60)):
            if not CHI_ATOMS.get(names[i]) or not M[i, iCB]:
                continue
            idx = [ATOM37_INDEX[a] for a in CHI_ATOMS[names[i]][0]]
            if not M[i, idx].all():
                continue
            mv = [k for k in DISTAL if M[i, k]]
            if not mv:
                continue
            before = float(dihedral(X[i, idx][None])[0])
            Y = X.copy()
            Y[i, mv] = rotate_about(X[i, iCB] - X[i, iCA], X[i, iCB],
                                    X[i, mv], 37.0)
            after = float(dihedral(Y[i, idx][None])[0])
            delta = abs(((after - before - 37.0 + 180) % 360) - 180)
            worst = max(worst, delta)
            if delta > 1e-4:
                ok_rot = False
            if np.abs(Y[i, [iN, iCA, iC, iO]] - X[i, [iN, iCA, iC, iO]]).max() > 1e-9:
                ok_bb = False
    check(ok_rot, "chi1 rotation changes chi1 by exactly the requested angle",
          f"worst error {worst:.2e} deg")
    check(ok_bb, "chi1 rotation moves no backbone atom")

    # CB lies on the rotation axis, so it must not move either
    check(iCB not in DISTAL, "CB excluded from the rotated (DISTAL) set")

    # saturating clash penalty at exactly the cutoff
    cut = 3.2
    for d, want in ((3.2, 0.0), (3.0, 0.2), (2.0, 1.2), (4.0, 0.0)):
        v = max(0.0, cut - d)
        check(abs(v - want) < 1e-12, f"clash penalty at d={d}",
              f"{v:.3f} vs {want:.3f}")

    # MAX_ASA sanity: a lone residue in vacuum should be ~fully exposed
    try:
        from Bio.PDB import PDBParser
        from Bio.PDB.SASA import ShrakeRupley
        import tempfile
        from laprot import knob
        s = load_atom37(paths[0])
        aa = np.array([AA_INDEX.get(r, 20) for r in s["resname"]])
        X, M = np.nan_to_num(s["coords"]), s["mask"]
        # pick a large residue and write it alone
        big = [i for i in range(len(aa)) if s["resname"][i] == "LEU"
               and M[i].sum() >= 8]
        if big:
            i = big[0]
            with tempfile.TemporaryDirectory() as td:
                q = Path(td) / "one.pdb"
                knob.write_pdb(q, X[i:i + 1], M[i:i + 1], aa[i:i + 1])
                stru = PDBParser(QUIET=True).get_structure("s", str(q))
                ShrakeRupley().compute(stru, level="R")
                r = next(stru.get_residues())
                rsa = r.sasa / MAX_ASA["LEU"]
                # MAX_ASA follows Tien et al. 2013 THEORETICAL values,
                # which are measured in a Gly-X-Gly tripeptide. A residue
                # alone in vacuum has no flanking occlusion, so RSA > 1 is
                # correct here; an earlier bound of 1.35 was simply wrong.
                check(0.9 <= rsa <= 1.8,
                      "RSA of an isolated LEU exceeds 1 as expected "
                      "(Gly-X-Gly reference)", f"got {rsa:.3f}")
    except Exception as e:                                   # noqa: BLE001
        check(False, "isolated-residue RSA test ran", f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------- section 2
TIEN_THEORETICAL = {
    "ALA": 129, "ARG": 274, "ASN": 195, "ASP": 193, "CYS": 167, "GLU": 223,
    "GLN": 225, "GLY": 104, "HIS": 224, "ILE": 197, "LEU": 201, "LYS": 236,
    "MET": 224, "PHE": 240, "PRO": 159, "SER": 155, "THR": 172, "TRP": 285,
    "TYR": 263, "VAL": 174}


def sec1b_max_asa() -> None:
    print("\n=== 1b. MAX_ASA against Tien et al. 2013 theoretical ===")
    bad = {a: (MAX_ASA.get(a), v) for a, v in TIEN_THEORETICAL.items()
           if abs(float(MAX_ASA.get(a, -1)) - v) > 0.5}
    check(not bad, "all 20 MAX_ASA values match the published table",
          str(bad) if bad else "20/20 exact")


def sec2_atom_sets() -> None:
    print("\n=== 2. atom sets and masks ===")
    bb = {iN, iCA, iC, iO}
    check(all(ATOM37[k] in ("N", "CA", "C", "O") for k in bb),
          "BACKBONE indices map to N/CA/C/O",
          ", ".join(ATOM37[k] for k in sorted(bb)))
    check(all(ATOM37[k] not in ("N", "CA", "C", "O", "CB", "OXT")
              for k in DISTAL),
          "DISTAL excludes backbone, CB and OXT")
    # every chi1-defining 4th atom must be in DISTAL, or rotation is a no-op
    missing = [(aa, v[0][3]) for aa, v in CHI_ATOMS.items() if v
               and ATOM37_INDEX[v[0][3]] not in DISTAL]
    check(not missing, "every chi1 distal atom is in the rotated set",
          str(missing))
    # the generated arm uses restype_atom37_mask; does it match the decoder?
    from laprot import knob
    from laprot.encoder import Autoencoder
    ae = Autoencoder("checkpoints/AE1_ucond_512.ckpt")
    s = knob.load_bank(RES / "knob_samples.npz")[0]
    dec = ae.decode(s["z"], s["ca"] - s["ca"].mean(0))
    rcmask = rc.restype_atom37_mask[np.clip(s["aa"], 0, 20)].astype(bool)
    agree = (dec["atom_mask"] == rcmask)
    check(agree.all(), "restype_atom37_mask equals the decoder's atom_mask "
                       "on a generated sample",
          f"{(~agree).sum()} differing slots of {agree.size}")
    same_aa = (dec["aatype"] == s["aa"])
    check(same_aa.all(), "decoded aatype reproduces the bank's aatype",
          f"{(~same_aa).sum()} differ")


# ---------------------------------------------------------------- section 3
def sec3_completeness() -> None:
    print("\n=== 3. side-chain atom completeness (missing-atom confounder) ===")
    print("    crystals may omit disordered side chains; generated structures")
    print("    never do. If so, crystal contacts are UNDERCOUNTED.")
    rows = []
    for arm, src in (("experimental", "data/crystal"),
                     ("afdb", "data/structures")):
        n, tot, pres = 0, 0, 0
        for p in sorted(Path(src).glob("*.pdb")):
            if n >= 40:
                break
            try:
                s = load_atom37(p)
            except Exception:
                continue
            L = len(s["resname"])
            if not 40 <= L <= 320:
                continue
            aa = np.array([AA_INDEX.get(r, 20) for r in s["resname"]])
            if (aa >= 20).any():
                continue
            if arm == "afdb" and float(np.mean(s["plddt"])) < 80.0:
                continue
            exp = rc.restype_atom37_mask[np.clip(aa, 0, 20)].astype(bool)
            tot += int(exp.sum())
            pres += int((exp & s["mask"]).sum())
            n += 1
        rows.append((arm, n, pres / tot))
        print(f"    {arm:14s} {n} proteins, "
              f"{100 * pres / tot:.2f}% of expected atoms present")
    afdb = [r for r in rows if r[0] == "afdb"][0]
    check(afdb[2] > 0.999, "AFDB structures are atom-complete",
          f"{100 * afdb[2]:.3f}%")
    print("    -> AFDB is complete AND has FEWER hydrophobic contacts than")
    print("       generated (1.889 vs 3.173), so missing atoms cannot explain")
    print("       the contact gap.")


# ---------------------------------------------------------------- section 4+
def sec4_sasa_and_or() -> None:
    print("\n=== 4. SASA reimplemented (Biopython), odds ratio recomputed ===")
    from Bio.PDB import PDBParser
    from Bio.PDB.SASA import ShrakeRupley
    from laprot import knob
    import tempfile
    HYD = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "CYS"}
    sr, parser = ShrakeRupley(), PDBParser(QUIET=True)

    def rsa_bio(X, M, aa):
        with tempfile.TemporaryDirectory() as td:
            q = Path(td) / "s.pdb"
            knob.write_pdb(q, X, M, aa)
            st = parser.get_structure("s", str(q))
            sr.compute(st, level="R")
            out, names = [], []
            for r in st.get_residues():
                out.append(r.sasa)
                names.append(r.get_resname())
        return (np.array(out)
                / np.array([MAX_ASA.get(n, 200.0) for n in names]))

    def odds(rsa, names, cut=0.25):
        h = np.array([n in HYD for n in names])
        a = int(((rsa < cut) & h).sum()); b = int(((rsa >= cut) & h).sum())
        c = int(((rsa < cut) & ~h).sum()); d = int(((rsa >= cut) & ~h).sum())
        if min(a, b, c, d) == 0:
            return np.nan
        return (a * d) / (b * c)

    res = {}
    # crystals
    vals = []
    for p in sorted(Path("data/crystal").glob("*.pdb"))[:40]:
        try:
            s = load_atom37(p)
        except Exception:
            continue
        L = len(s["resname"])
        if not 40 <= L <= 320:
            continue
        aa = np.array([AA_INDEX.get(r, 20) for r in s["resname"]])
        if (aa >= 20).any():
            continue
        r = rsa_bio(np.nan_to_num(s["coords"]), s["mask"], aa)
        vals.append(odds(r, list(s["resname"])))
    res["experimental"] = np.array(vals, float)
    # generated
    vals = []
    for s in knob.load_bank(RES / "knob_samples.npz")[:40]:
        am = rc.restype_atom37_mask[np.clip(s["aa"], 0, 20)].astype(bool)
        names = [AA3[int(a)] for a in s["aa"]]
        r = rsa_bio(s["X"], am, s["aa"])
        vals.append(odds(r, names))
    res["generated"] = np.array(vals, float)

    rng = np.random.default_rng(0)
    for k, v in res.items():
        v = v[np.isfinite(v)]
        b = np.array([np.mean(rng.choice(v, len(v), replace=True))
                      for _ in range(2000)])
        print(f"    {k:14s} OR = {v.mean():7.3f} "
              f"[{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]"
              f"  ({len(v)} proteins, Biopython SASA)")
    g = res["generated"][np.isfinite(res["generated"])].mean()
    e = res["experimental"][np.isfinite(res["experimental"])].mean()
    check(g > 10 and g / e > 3,
          "odds-ratio gap reproduces with an independent SASA",
          f"generated {g:.2f} vs experimental {e:.2f}, ratio {g / e:.2f}x")

    # composition-matched: per-residue-type burial rates, reweighted to the
    # EXPERIMENTAL type distribution
    print("\n    composition-matched exposed-hydrophobic fraction:")
    def typed(src_iter):
        rows = []
        for names, r in src_iter:
            for n, v in zip(names, r):
                rows.append((n, v))
        return pd.DataFrame(rows, columns=["aa3", "rsa"])
    ex, ge = [], []
    for p in sorted(Path("data/crystal").glob("*.pdb"))[:40]:
        try:
            s = load_atom37(p)
        except Exception:
            continue
        L = len(s["resname"])
        if not 40 <= L <= 320:
            continue
        aa = np.array([AA_INDEX.get(r, 20) for r in s["resname"]])
        if (aa >= 20).any():
            continue
        ex.append((list(s["resname"]),
                   rsa_bio(np.nan_to_num(s["coords"]), s["mask"], aa)))
    for s in knob.load_bank(RES / "knob_samples.npz")[:40]:
        am = rc.restype_atom37_mask[np.clip(s["aa"], 0, 20)].astype(bool)
        ge.append(([AA3[int(a)] for a in s["aa"]], rsa_bio(s["X"], am, s["aa"])))
    de, dg = typed(ex), typed(ge)
    de, dg = de[de.aa3.isin(HYD)], dg[dg.aa3.isin(HYD)]
    w = de.aa3.value_counts(normalize=True)
    pe = de.groupby("aa3").apply(lambda g: (g.rsa >= 0.25).mean())
    pg = dg.groupby("aa3").apply(lambda g: (g.rsa >= 0.25).mean())
    common = sorted(set(pe.index) & set(pg.index) & set(w.index))
    ww = w[common] / w[common].sum()
    ae_, ag = float((pe[common] * ww).sum()), float((pg[common] * ww).sum())
    print(f"      unadjusted : experimental {(de.rsa >= 0.25).mean():.4f}  "
          f"generated {(dg.rsa >= 0.25).mean():.4f}")
    print(f"      type-matched: experimental {ae_:.4f}  generated {ag:.4f}  "
          f"(experimental type weights, {len(common)} types)")
    check(ag < 0.5 * ae_,
          "exposed-hydrophobic gap survives composition matching",
          f"{ag:.4f} vs {ae_:.4f}")


def sec5_hbonds() -> None:
    print("\n=== 5. hydrogen bonds with donor/acceptor typing ===")
    print("    the audit used any side-chain N/O within 3.5 A of any N/O,")
    print("    which counts acceptor-acceptor pairs (e.g. carboxyl O to O)")
    print("    as bonds. Reimplemented with explicit typing.")
    from laprot import knob
    # explicit donor / acceptor sets by atom name
    DON = {"ND1", "ND2", "NE", "NE1", "NE2", "NH1", "NH2", "NZ", "OG", "OG1",
           "OH", "SG", "OXT", "N"}
    ACC = {"OD1", "OD2", "OE1", "OE2", "OG", "OG1", "OH", "SD", "ND1", "NE2",
           "O", "OXT"}
    don_i = [ATOM37_INDEX[a] for a in DON if a in ATOM37_INDEX]
    acc_i = [ATOM37_INDEX[a] for a in ACC if a in ATOM37_INDEX]
    sc = set(DISTAL) | {iCB}

    def count(X, M, aa):
        L = len(aa)
        cb = np.where(M[:, iCB][:, None], X[:, iCB], X[:, iCA])
        d = np.linalg.norm(cb[:, None] - cb[None], axis=-1)
        sep = np.abs(np.arange(L)[:, None] - np.arange(L)[None])
        near = (d < 12.0) & (sep >= 3)
        n = 0
        for i in range(L):
            di = [k for k in don_i if M[i, k] and k in sc]
            ai = [k for k in acc_i if M[i, k] and k in sc]
            for j in np.flatnonzero(near[i]):
                if j <= i:
                    continue
                dj = [k for k in don_i if M[j, k]]
                aj = [k for k in acc_i if M[j, k]]
                hit = False
                for P, Q in ((di, aj), (ai, dj)):
                    if P and Q and (np.linalg.norm(
                            X[i, P][:, None] - X[j, Q][None], axis=-1)
                            <= 3.5).any():
                        hit = True
                n += int(hit)
        return n / L

    from exp_coordination_fix import optimise
    rng = np.random.default_rng(0)
    gen, rep = [], []
    for s in knob.load_bank(RES / "knob_samples.npz")[:40]:
        am = rc.restype_atom37_mask[np.clip(s["aa"], 0, 20)].astype(bool)
        gen.append(count(s["X"], am, s["aa"]))
        Y = optimise(s["X"], am, s["aa"], 3, 0.0, rng)
        rep.append(count(Y, am, s["aa"]))
    gen, rep = np.array(gen), np.array(rep)
    d = rep - gen
    bs = np.array([np.mean(rng.choice(d, len(d), replace=True))
                   for _ in range(4000)])
    drop = 100 * (1 - rep.mean() / gen.mean())
    print(f"    generated {gen.mean():.4f}  repacked {rep.mean():.4f}  "
          f"paired {d.mean():+.4f} "
          f"[{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")
    print(f"    drop = {drop:.1f}%  (audit reported 42% with the untyped count)")
    check(drop > 15, "repack H-bond destruction reproduces with typed H-bonds",
          f"{drop:.1f}%")


def sec6_chi1() -> None:
    print("\n=== 6. chi1 recomputed from explicit vector algebra ===")
    worst, n = 0.0, 0
    for p in sorted(Path("data/crystal").glob("*.pdb"))[:5]:
        s = load_atom37(p)
        X, M, names = np.nan_to_num(s["coords"]), s["mask"], s["resname"]
        ref = chi_angles(X, M, names)[:, 0]
        for i in range(len(names)):
            if not CHI_ATOMS.get(names[i]):
                continue
            idx = [ATOM37_INDEX[a] for a in CHI_ATOMS[names[i]][0]]
            if not M[i, idx].all():
                continue
            # Standard (Praxeolitic) construction, deliberately written out
            # rather than calling laprot. NOTE: b0 is -(p1 - p0) and the
            # projection axis is b1 = p2 - p1. An earlier version of this test
            # used p1 - p0 and projected onto the wrong vector, which
            # disagreed with laprot by a scrambled 0-180 deg -- a bug in the
            # TEST, not in laprot, whose own constructed-angle tests pass.
            p0, p1, p2, p3 = X[i, idx]
            b0, b1, b2 = -(p1 - p0), p2 - p1, p3 - p2
            b1n = b1 / np.linalg.norm(b1)
            v = b0 - (b0 @ b1n) * b1n
            w = b2 - (b2 @ b1n) * b1n
            ang = np.degrees(np.arctan2(float(np.cross(b1n, v) @ w),
                                        float(v @ w)))
            if np.isfinite(ref[i]):
                worst = max(worst, abs(((ang - ref[i] + 180) % 360) - 180))
                n += 1
    check(worst < 0.1, "independent chi1 matches laprot.features.chi_angles",
          f"worst disagreement {worst:.2e} deg over {n} residues")


def sec7_periodicity() -> None:
    print("\n=== 7. pi-periodic folding and the chi2 well binning ===")
    print("    chi_angles folds pi-periodic torsions (ASP chi2, GLU chi3,")
    print("    PHE/TYR chi2) into [-90, 90). The audit then binned every")
    print("    torsion to the nearest of -60/180/+60, and 180 is UNREACHABLE")
    print("    in a folded range, so those residues can never land in 't'.")
    from laprot.constants import CHI_PI_PERIODIC
    aff = {aa: ks for aa, ks in CHI_PI_PERIODIC.items() if ks}
    print(f"    affected: {aff}")
    df = pd.read_parquet(RES / "audit_residues.parquet")
    per = [aa for aa, ks in aff.items() if 1 in ks]
    sub = df[df.aa3.isin(per) & np.isfinite(df.chi2)]
    if len(sub):
        rng_lo, rng_hi = sub.chi2.min(), sub.chi2.max()
        print(f"    chi2 range for {per}: [{rng_lo:.1f}, {rng_hi:.1f}]")
        check(rng_hi <= 90.001 and rng_lo >= -90.001,
              "pi-periodic chi2 really is folded into [-90, 90)")
        print("    -> the chi2 TVD is therefore computed on a DISTORTED bin")
        print("       space for these types. It is applied identically to")
        print("       every arm, so the comparison stands, but the absolute")
        print("       chi2 'well' frequencies are not meaningful.")
        n_aff = len(sub)
        n_all = int(np.isfinite(df.chi2).sum())
        print(f"       affected rows: {n_aff:,} of {n_all:,} "
              f"({100 * n_aff / n_all:.1f}%)")


def sec8_known_sign() -> None:
    print("\n=== 8. known-sign biological controls ===")
    print("    A null reads 0.5 whether or not a score means anything, which")
    print("    is how the earlier min-distance bug survived. Each metric now")
    print("    gets a manipulation whose direction is not in doubt.")
    from laprot import knob
    HYD = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "CYS"}
    s = knob.load_bank(RES / "knob_samples.npz")[0]
    am = rc.restype_atom37_mask[np.clip(s["aa"], 0, 20)].astype(bool)
    names = np.array([AA3[int(a)] for a in s["aa"]], dtype=object)
    import mdtraj as md
    import tempfile

    def rsa_of(X):
        with tempfile.TemporaryDirectory() as td:
            q = Path(td) / "s.pdb"
            knob.write_pdb(q, X, am, s["aa"])
            t = md.load(str(q))
            pr = t.atom_slice(t.topology.select("protein"))
            v = md.shrake_rupley(pr, mode="residue")[0] * 100.0
        return v / np.array([MAX_ASA.get(n, 200.0) for n in names])

    # CONTROL: inflate the structure 1.5x about its centroid. Everything must
    # become more exposed, so the exposed-hydrophobic fraction MUST rise.
    c = s["X"][:, iCA].mean(0)
    big = (s["X"] - c) * 1.5 + c
    r0, r1 = rsa_of(s["X"]), rsa_of(big)
    e0 = float((r0[np.isin(names, list(HYD))] >= 0.25).mean())
    e1 = float((r1[np.isin(names, list(HYD))] >= 0.25).mean())
    check(e1 > e0, "inflating a structure RAISES exposed-hydrophobic fraction",
          f"{e0:.4f} -> {e1:.4f}")

    # CONTROL: shuffling the SEQUENCE onto the same structure must destroy the
    # burial/hydrophobicity association, so the odds ratio must fall toward 1.
    def odds(rsa, nm):
        h = np.isin(nm, list(HYD))
        a = int(((rsa < 0.25) & h).sum()); b = int(((rsa >= 0.25) & h).sum())
        cc = int(((rsa < 0.25) & ~h).sum()); d = int(((rsa >= 0.25) & ~h).sum())
        if min(a, b, cc, d) == 0:
            return np.nan
        return (a * d) / (b * cc)
    rng = np.random.default_rng(0)
    o_real = odds(r0, names)
    o_shuf = float(np.mean([odds(r0, rng.permutation(names))
                            for _ in range(20)]))
    check(np.isfinite(o_real) and o_real > o_shuf * 2,
          "shuffling the sequence COLLAPSES the burial odds ratio",
          f"real {o_real:.2f} -> shuffled {o_shuf:.2f}")


def main() -> None:
    sec1_primitives()
    sec1b_max_asa()
    sec2_atom_sets()
    sec3_completeness()
    sec4_sasa_and_or()
    sec5_hbonds()
    sec6_chi1()
    sec7_periodicity()
    sec8_known_sign()
    print("\n" + "=" * 62)
    if FAILS:
        print(f"{len(FAILS)} CHECK(S) FAILED:")
        for f in FAILS:
            print(f"  - {f}")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
