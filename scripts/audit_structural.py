#!/usr/bin/env python
"""Comprehensive structural audit of four populations.

Thresholds and gates are fixed in EXPLORATORY-audit-preregistration.md and are
NOT to be adjusted here. Arms:

  experimental  cached RCSB crystals
  ae_recon      the SAME structures encoded then decoded   (paired)
  generated     the existing LD1 bank
  repacked      the SAME samples, 3 passes, 3.2 A cutoff   (paired)

Per-residue rows go to results/audit_residues.parquet; per-protein rows to
results/audit_proteins.parquet. Analysis lives in audit_report.py so that
re-reading the numbers never re-runs the encoder.

    .venv/bin/python scripts/audit_structural.py --proteins 105
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")
from laprot import knob  # noqa: E402
from laprot.constants import (AA3, AA_INDEX, ATOM37, ATOM37_INDEX,  # noqa: E402
                              MAX_ASA)
from laprot.encoder import Autoencoder, _add_paths  # noqa: E402
from laprot.features import (backbone_torsions, chi_angles,  # noqa: E402
                             load_atom37, rotamer_state)

_add_paths()
from exp_coordination_fix import optimise  # noqa: E402
from openfold.np import residue_constants as rc  # noqa: E402

RES = Path("results")
SCRATCH = Path("/private/tmp/claude-501/-Users-paulruiz-Documents-ML-Bio-294-"
               "project/09167c41-c4bd-452e-b62b-c40a175bbad5/scratchpad/pdb")
iN, iCA, iC, iCB, iO = (ATOM37_INDEX[a] for a in ("N", "CA", "C", "CB", "O"))
BACKBONE = {iN, iCA, iC, iO}

# --- fixed thresholds, from the pre-registration -------------------------
HB_CUT, SB_CUT, HPHOB_CUT, BURIED_RSA, SEQ_SEP = 3.5, 4.0, 5.0, 0.25, 3

HYDROPHOBIC = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "CYS"}
ACIDIC = {"ASP": ["OD1", "OD2"], "GLU": ["OE1", "OE2"]}
BASIC = {"ARG": ["NE", "NH1", "NH2"], "LYS": ["NZ"], "HIS": ["ND1", "NE2"]}
# side-chain polar atoms: atom37 slots whose name starts with N or O and which
# are not backbone
POLAR_SC = [k for k, a in enumerate(ATOM37)
            if k not in BACKBONE and a != "OXT" and a[0] in ("N", "O")]
CARBON_SC = [k for k, a in enumerate(ATOM37)
             if k not in BACKBONE and a != "OXT" and a[0] == "C" and k != iCB]


def sasa_rsa(X, am, aa, tag) -> np.ndarray:
    """Relative solvent accessibility via mdtraj, through a written PDB."""
    import mdtraj as md
    SCRATCH.mkdir(parents=True, exist_ok=True)
    p = SCRATCH / f"{tag}.pdb"
    knob.write_pdb(p, X, am, aa)
    t = md.load(str(p))
    prot = t.atom_slice(t.topology.select("protein"))
    s = md.shrake_rupley(prot, mode="residue")[0] * 100.0
    names = [AA3[int(a)] if int(a) < len(AA3) else "GLY" for a in aa]
    if len(s) != len(aa):
        return np.full(len(aa), np.nan)
    return s / np.array([MAX_ASA.get(n, 200.0) for n in names])


def analyse(X, am, aa, tag, geom) -> tuple[pd.DataFrame, dict]:
    names = np.array([AA3[int(a)] if int(a) < len(AA3) else "GLY" for a in aa],
                     dtype=object)
    L = len(aa)
    chi = chi_angles(X, am, names)
    bt = backbone_torsions(X, am)
    rsa = sasa_rsa(X, am, aa, tag)
    buried = rsa < BURIED_RSA

    # all side-chain heavy atoms of every residue, for neighbour queries
    cb = np.where(am[:, iCB][:, None], X[:, iCB], X[:, iCA])
    d_cb = np.linalg.norm(cb[:, None] - cb[None], axis=-1)
    sep = np.abs(np.arange(L)[:, None] - np.arange(L)[None])
    near = (d_cb < 12.0) & (sep >= SEQ_SEP)

    rows = []
    for i in range(L):
        # --- hydrogen bonding: buried unsatisfied side-chain polar atoms ---
        pol = [k for k in POLAR_SC if am[i, k]]
        n_hb, n_unsat = 0, 0
        for k in pol:
            part = 0
            for j in np.flatnonzero(near[i]):
                q = [m for m in range(37) if am[j, m] and ATOM37[m][0] in ("N", "O")
                     and ATOM37[m] != "OXT"]
                if q and (np.linalg.norm(X[j, q] - X[i, k], axis=-1)
                          <= HB_CUT).any():
                    part += 1
            n_hb += part
            if buried[i] and part == 0:
                n_unsat += 1
        # --- salt bridges ---
        sb, charged = 0, names[i] in ACIDIC or names[i] in BASIC
        if charged:
            mine = ACIDIC.get(names[i]) or BASIC[names[i]]
            mk = [ATOM37_INDEX[a] for a in mine if am[i, ATOM37_INDEX[a]]]
            opp = BASIC if names[i] in ACIDIC else ACIDIC
            for j in np.flatnonzero(near[i]):
                if names[j] in opp:
                    ok = [ATOM37_INDEX[a] for a in opp[names[j]]
                          if am[j, ATOM37_INDEX[a]]]
                    if mk and ok and (np.linalg.norm(
                            X[i, mk][:, None] - X[j, ok][None], axis=-1)
                            <= SB_CUT).any():
                        sb += 1
        # --- hydrophobic packing ---
        hp = 0
        if names[i] in HYDROPHOBIC:
            mc = [k for k in CARBON_SC if am[i, k]]
            for j in np.flatnonzero(near[i]):
                if names[j] in HYDROPHOBIC:
                    oc = [k for k in CARBON_SC if am[j, k]]
                    if mc and oc and (np.linalg.norm(
                            X[i, mc][:, None] - X[j, oc][None], axis=-1)
                            <= HPHOB_CUT).any():
                        hp += 1
        wb, wa = knob.geometry_violation(geom, X, am, names[i], i)
        rows.append(dict(
            tag=tag, resi=i, aa3=names[i], rsa=float(rsa[i]),
            buried=bool(buried[i]), hydrophobic=names[i] in HYDROPHOBIC,
            charged=bool(charged),
            chi1=chi[i, 0], chi2=chi[i, 1], chi3=chi[i, 2], chi4=chi[i, 3],
            phi=bt["phi"][i], psi=bt["psi"][i], omega=bt["omega"][i],
            n_hbond=n_hb, n_unsat_buried=n_unsat, n_saltbridge=sb,
            n_hphob_contact=hp, worst_bond=wb, worst_angle=wa))
    df = pd.DataFrame(rows)
    df["rot1"] = rotamer_state(df.chi1.to_numpy(float))
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proteins", type=int, default=105)
    ap.add_argument("--crystal", type=Path, default=Path("data/crystal"))
    args = ap.parse_args()

    geom = np.load(RES / "sidechain_geometry.npy", allow_pickle=True).item()
    ae = Autoencoder("checkpoints/AE1_ucond_512.ckpt")
    rng = np.random.default_rng(0)       # fixed seed, per pre-registration
    arms: dict[str, list] = {k: [] for k in
                             ("experimental", "ae_recon", "generated",
                              "repacked")}

    for n, p in enumerate(sorted(args.crystal.glob("*.pdb"))[:args.proteins], 1):
        try:
            st = load_atom37(p)
        except Exception:
            continue
        L = len(st["resname"])
        if not 40 <= L <= 320:
            continue
        aa = np.array([AA_INDEX.get(r, 20) for r in st["resname"]])
        if (aa >= 20).any():
            continue
        X, M = np.nan_to_num(st["coords"]), st["mask"]
        arms["experimental"].append((f"x_{p.stem}", X, M, aa))
        z = ae.encode(X, M, aa, st["resseq"])["mean"]
        d = ae.decode(z, (X[:, iCA] - X[:, iCA].mean(0)) / 10.0)
        arms["ae_recon"].append((f"r_{p.stem}", d["coords_ang"],
                                 d["atom_mask"], d["aatype"]))
        if n % 20 == 0:
            print(f"  crystals {n}", flush=True)

    for s in knob.load_bank(RES / "knob_samples.npz"):
        am = rc.restype_atom37_mask[np.clip(s["aa"], 0, 20)].astype(bool)
        arms["generated"].append((f"g_{s['tag']}", s["X"], am, s["aa"]))
        arms["repacked"].append(
            (f"p_{s['tag']}", optimise(s["X"], am, s["aa"], 3, 0.0, rng),
             am, s["aa"]))
    print(f"arms: " + ", ".join(f"{k}={len(v)}" for k, v in arms.items()))

    out = []
    for arm, items in arms.items():
        for k, (tag, X, M, aa) in enumerate(items, 1):
            d = analyse(X, M, aa, tag, geom)
            d["arm"] = arm
            out.append(d)
            if k % 25 == 0:
                print(f"  {arm} {k}/{len(items)}", flush=True)
    df = pd.concat(out, ignore_index=True)
    df.to_parquet(RES / "audit_residues.parquet", index=False)
    print(f"\nwrote results/audit_residues.parquet: {len(df):,} residues")
    print(df.groupby("arm").size().to_string())


if __name__ == "__main__":
    main()
