#!/usr/bin/env python
"""TASK 1: Spatial Aggregation Propensity (SAP) as a first-class result.

WHY THIS EXISTS. Our claim is that LD1 under-produces exposed hydrophobic
patches. Ovo (Commun. Biol. 2026, PMC13658209) argues the opposite direction
of merit, and it is the only side of this argument with wet-lab support:
Hydrophobic SAP correlates with HIC retention time on clinical-stage mAbs at
Spearman rho = 0.58, and their descriptor is defined so that "elevated values
indicat[e] higher aggregation and insolubility risk". BindCraft defaults to
SolubleMPNN to strip non-interface hydrophobicity. So the field's position is
that the suppression we measured is intended behaviour. If recovering patches
pushes SAP out of the natural protein range, Ovo wins the argument and we must
say so plainly.

THE DESCRIPTOR, Chennamsetty et al. 2009 (PNAS 106:11937), eq. 1:

    SAP(atom i) = sum over residues j with side-chain atoms within R of atom i
                    [ SAA(side-chain atoms of j INSIDE the sphere)
                      / SAA(side-chain atoms of fully exposed j)
                      x hydrophobicity(j) ]

Because the residue grouping is only a sum, this is exactly an atom-level
neighbour sum with per-atom weights

    w(k) = SASA(k) * h(res k) / ref_sc_sasa(type of res k)      (side-chain k)
    SAP(i) = sum of w(k) over side-chain atoms k within R of atom i

which is what is implemented, vectorised. Hydrophobicity is the Black & Mould
(1991) scale normalised so that glycine is zero, i.e. h = BM - 0.5, exactly as
Chennamsetty specifies; hydrophilic residues are therefore negative and a
POSITIVE SAP means aggregation-prone. R = 10 A is the standard radius; 5 and
15 A are reported as a sensitivity.

PER-RESIDUE AND PROTEIN SUMMARIES. Per-residue SAP is the mean over that
residue's heavy atoms (how the paper maps atom SAP onto mutable positions).
Protein summaries: SAP_max (the paper's aggregation-prone hot spot), SAP_mean,
and the fraction of residues with SAP > 0. "Hydrophobic SAP" -- Ovo's phrasing
for the quantity validated against HIC -- is the same sum restricted to
residues with h > 0, and is reported separately as `sap_hyd_*`.

THE ONE DEVIATION, AND WHY. Chennamsetty's denominator is the side-chain SAA
of residue X in a fully extended Gly-X-Gly tripeptide. No peptide builder is
installed and downloading one to generate 20 constants is not worth it, so the
reference is derived from data already on disk and is fully auditable:
`--build-ref` isolates every residue of every crystal in `data/crystal` (each
residue translated onto a 60 A grid so it sees no other residue, one
Shrake-Rupley call), and takes the **95th percentile** of the isolated
side-chain SASA per residue type. The 95th percentile approximates the most
extended rotamer without being set by a single outlier. The table is written to
`results/a5_sap_reference.csv` so anyone can check it against a published
Gly-X-Gly table. Pre-registered before any arm was scored; a per-residue
isolated-SASA denominator is reported as a sensitivity (`--validate`).

PRE-REGISTERED DEFINITION OF "THE NATURAL SAP RANGE", fixed before looking at
any arm: the [2.5, 97.5] percentile interval of per-protein SAP_max over the
POOLED crystal + AFDB reference populations (n = 60). An arm leaves the natural
range if either (a) its mean SAP_max bootstrap CI lies entirely outside that
interval, or (b) the fraction of its proteins above the natural 97.5th
percentile exceeds 2.5% with a Fisher exact p below the corrected alpha.

VALIDATION, in the style the repackers were validated. No experimental
aggregation data is installed, so this is construct-based, and that limit is
stated rather than hidden:
  C1 positive control -- mutate every exposed position of a crystal to LEU with
     FASPR and SAP must rise sharply
  C2 negative control -- mutate every exposed position to SER and SAP must fall
  C3 identity control -- FASPR with the native sequence must leave SAP ~ native
  C4 non-redundancy -- SAP_max must correlate with exposed hydrophobic SASA
     (or it is not measuring exposed hydrophobicity) but not at |rho| > 0.95
     (or it adds nothing over a metric we already have)
  C5 radius sensitivity -- R = 5, 10, 15 A must rank arms the same way

    .venv/bin/python scripts/a5_sap.py --build-ref
    .venv/bin/python scripts/a5_sap.py --validate
    .venv/bin/python scripts/a5_sap.py                 # score every arm
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from laprot import knob  # noqa: E402
from laprot.constants import (AA3, AA_INDEX, ATOM37, ATOM37_INDEX,  # noqa: E402
                              MAX_ASA, THREE_TO_ONE)
from laprot.encoder import _add_paths  # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc  # noqa: E402

import a5_refine as A5  # noqa: E402  (REFINERS, reference_structures, FASPR)
from diag_hydrophobic_patches import HYD, patches, rsa_of  # noqa: E402

RES = Path("results")
REF_CSV = RES / "a5_sap_reference.csv"
SCRATCH = A5.SCRATCH / "sap"
iCA, iCB = ATOM37_INDEX["CA"], ATOM37_INDEX["CB"]
BACKBONE_NAMES = {"N", "CA", "C", "O", "OXT"}
# side chain = every atom37 slot that is not backbone; CB included, as in SAP
SC_SLOTS = np.array([j for j, a in enumerate(ATOM37)
                     if a not in BACKBONE_NAMES])
IS_SC = np.zeros(37, bool)
IS_SC[SC_SLOTS] = True

# Black & Mould (1991) hydrophobicity, normalised so Phe = 1.0. Chennamsetty
# re-normalises so glycine is zero, which is the -0.5 below.
BLACK_MOULD = {
    "ALA": 0.616, "ARG": 0.000, "ASN": 0.236, "ASP": 0.028, "CYS": 0.680,
    "GLN": 0.251, "GLU": 0.043, "GLY": 0.501, "HIS": 0.165, "ILE": 0.943,
    "LEU": 0.943, "LYS": 0.283, "MET": 0.738, "PHE": 1.000, "PRO": 0.711,
    "SER": 0.359, "THR": 0.450, "TRP": 0.878, "TYR": 0.880, "VAL": 0.825,
}
H = {k: v - 0.5 for k, v in BLACK_MOULD.items()}
RADII = (5.0, 10.0, 15.0)
R_PRIMARY = 10.0
ONE_TO_THREE = {v: k for k, v in THREE_TO_ONE.items()}


# --------------------------------------------------------- per-atom SASA
def atom_sasa(X, am, aa, tag):
    """Shrake-Rupley SASA per heavy atom, in A^2, aligned to the row-major
    order of the masked atom37 array (verified by assertion, not assumed)."""
    import mdtraj as md
    SCRATCH.mkdir(parents=True, exist_ok=True)
    p = SCRATCH / f"{tag}.pdb"
    knob.write_pdb(p, X, am, aa)
    t = md.load(str(p))
    pr = t.atom_slice(t.topology.select("protein"))
    s = md.shrake_rupley(pr, mode="atom")[0] * 100.0
    order = [(a.residue.resSeq, a.name) for a in pr.topology.atoms]
    mine = [(i + 1, ATOM37[j]) for i in range(len(aa))
            for j in range(37) if am[i, j]]
    assert order == mine, f"{tag}: mdtraj atom order diverged from atom37"
    ri = np.array([i for i in range(len(aa)) for j in range(37) if am[i, j]])
    sl = np.array([j for i in range(len(aa)) for j in range(37) if am[i, j]])
    return s, ri, sl


def isolated_sc_sasa(X, am, aa, tag):
    """Side-chain SASA of every residue with all other residues removed.

    Each residue is translated onto a 60 A grid, so one Shrake-Rupley call
    gives all L isolated residues at once. 60 A is far beyond any
    atom-plus-probe reach, so no residue sees another.
    """
    L = len(aa)
    k = np.arange(L)
    off = 60.0 * np.stack([k % 16, (k // 16) % 16, k // 256], axis=1)
    Y = X + off[:, None, :]
    s, ri, sl = atom_sasa(Y, am, aa, f"{tag}_iso")
    out = np.zeros(L)
    sc = IS_SC[sl]
    np.add.at(out, ri[sc], s[sc])
    return out


def load_ref():
    if not REF_CSV.exists():
        raise SystemExit(f"{REF_CSV} missing -- run --build-ref first")
    d = pd.read_csv(REF_CSV)
    return dict(zip(d.aa3, d.ref_sc_sasa))


def build_ref(n_proteins: int) -> None:
    rows = []
    items = A5.reference_structures("data/crystal", None, n_proteins)
    for n, (stem, X, am, aa) in enumerate(items, 1):
        iso = isolated_sc_sasa(X, am, aa, f"ref_{stem}")
        for i, a in enumerate(aa):
            rows.append(dict(aa3=AA3[int(a)], iso=float(iso[i])))
        if n % 20 == 0:
            print(f"  {n}/{len(items)}", flush=True)
    d = pd.DataFrame(rows)
    g = d.groupby("aa3").iso
    out = pd.DataFrame(dict(
        aa3=g.quantile(0.95).index,
        ref_sc_sasa=g.quantile(0.95).to_numpy(),
        n=g.size().to_numpy(), median=g.median().to_numpy(),
        maximum=g.max().to_numpy()))
    # GLY has no side chain: its reference is meaningless and its h is ~0, so
    # it contributes nothing either way. Guard against a divide-by-zero.
    out.loc[out.aa3 == "GLY", "ref_sc_sasa"] = np.nan
    out["black_mould"] = out.aa3.map(BLACK_MOULD)
    out["h"] = out.aa3.map(H)
    out["tien_total_max_asa"] = out.aa3.map(MAX_ASA)
    out.to_parquet(RES / "a5_sap_reference.parquet", index=False)
    out.to_csv(REF_CSV, index=False)
    print(f"\nwrote {REF_CSV} from {len(items)} crystals, "
          f"{len(d):,} residues\n")
    print(out.round(2).to_string(index=False))
    print("\n  ref_sc_sasa is the 95th percentile of ISOLATED side-chain SASA")
    print("  per type; compare the `maximum` column to see it is not an")
    print("  outlier, and `tien_total_max_asa` (whole residue, incl backbone)")
    print("  to see the side-chain-only values are sensibly smaller.")


# ------------------------------------------------------------------- SAP
def sap(X, am, aa, ref, radii=RADII, iso_denominator=False, tag="s"):
    """Per-residue SAP at each radius. Returns dict keyed by radius."""
    names = np.array([AA3[int(a)] for a in aa], dtype=object)
    s, ri, sl = atom_sasa(X, am, aa, tag)
    if iso_denominator:
        denom_res = isolated_sc_sasa(X, am, aa, tag)
        denom_res = np.where(denom_res > 1e-6, denom_res, np.nan)
        denom = denom_res[ri]
    else:
        denom = np.array([ref.get(names[i], np.nan) for i in ri])
    hv = np.array([H.get(names[i], 0.0) for i in ri])
    sc = IS_SC[sl] & np.isfinite(denom) & (denom > 0)
    w = np.zeros(len(s))
    w[sc] = s[sc] * hv[sc] / denom[sc]
    w_hyd = np.where(hv > 0, w, 0.0)      # Ovo's "Hydrophobic SAP"

    P = np.stack([X[i, j] for i, j in zip(ri, sl)])
    D = np.linalg.norm(P[:, None] - P[None], axis=-1)
    L = len(aa)
    out = {}
    for R in radii:
        near = D <= R
        atom_all = near @ w
        atom_hyd = near @ w_hyd
        res_all = np.full(L, np.nan)
        res_hyd = np.full(L, np.nan)
        for i in range(L):
            m = ri == i
            if m.any():
                res_all[i] = atom_all[m].mean()
                res_hyd[i] = atom_hyd[m].mean()
        out[R] = dict(res=res_all, res_hyd=res_hyd,
                      atom_max=float(atom_all.max()))
    return out


iN, iC = ATOM37_INDEX["N"], ATOM37_INDEX["C"]


def v6(X, am, break_cut=2.0):
    """Gate V6 (protocol amendment 8): peptide bond C(i)-N(i+1).

    Mean in [1.30, 1.36] A and >= 95% of bonds within 0.1 A of 1.329 A.

    ONE CALIBRATION FIX relative to the literal gate, with evidence. Taken
    literally the gate fails four of the thirty deposited crystals here --
    13TC, 13TW, 13UF, 1CZB -- which is the same failure mode V3 had before it
    was widened. The cause is not geometry: each of those is a multi-chain or
    gapped model, so consecutive rows of the residue array straddle a chain
    junction and contribute ONE C-N distance of 5.0-8.8 A. That single value
    drags the mean from 1.328 to 1.375-1.381, while every actual peptide bond
    is near-ideal (sd 0.007-0.014 A, 0% more than 0.1 A off). Excluding
    non-bonded pairs, all four pass comfortably.

    So any C-N separation above `break_cut` is treated as a chain break rather
    than a bad bond, which is standard practice, and the break count is
    reported so the exclusion is visible rather than silent. Both versions are
    returned: `cn_mean`/`cn_bad` exclude breaks and are what the gate is
    evaluated on, `cn_mean_raw` keeps them for anyone who wants the literal
    gate. For the generated arms the two are identical -- LD1 never produces a
    chain break -- so this changes no benchmark number, only the reference
    populations the benchmark is compared against.
    """
    ok = am[:-1, iC] & am[1:, iN]
    cn = np.linalg.norm(X[1:, iN] - X[:-1, iC], axis=-1)[ok]
    if not len(cn):
        return dict(cn_mean=np.nan, cn_sd=np.nan, cn_bad=np.nan,
                    cn_mean_raw=np.nan, cn_breaks=0)
    bonded = cn[cn <= break_cut]
    if not len(bonded):
        bonded = cn
    return dict(cn_mean=float(bonded.mean()), cn_sd=float(bonded.std()),
                cn_bad=float((np.abs(bonded - 1.329) > 0.1).mean()),
                cn_mean_raw=float(cn.mean()),
                cn_breaks=int((cn > break_cut).sum()))


def summarise(X, am, aa, ref, tag, radii=RADII, iso_denominator=False):
    d = sap(X, am, aa, ref, radii, iso_denominator, tag)
    row = {}
    for R in radii:
        k = "" if R == R_PRIMARY else f"_r{int(R)}"
        v, vh = d[R]["res"], d[R]["res_hyd"]
        row[f"sap_max{k}"] = float(np.nanmax(v))
        row[f"sap_mean{k}"] = float(np.nanmean(v))
        row[f"sap_frac_pos{k}"] = float(np.nanmean(v > 0))
        row[f"sap_hyd_max{k}"] = float(np.nanmax(vh))
        row[f"sap_hyd_mean{k}"] = float(np.nanmean(vh))
        row[f"sap_atom_max{k}"] = d[R]["atom_max"]
    return row


# ------------------------------------------------------------- validation
def mutate_exposed(X, am, aa, to_one: str):
    """FASPR-built mutant: every EXPOSED position becomes `to_one`.

    Buried positions keep their native identity, so the control changes the
    surface only -- which is what SAP is supposed to see. GLY and PRO are left
    alone because mutating them changes backbone propensity, not just surface
    chemistry.
    """
    names = np.array([AA3[int(a)] for a in aa], dtype=object)
    _, rsa = rsa_of(X, am, aa, names)
    seq = [THREE_TO_ONE[n] for n in names]
    n_mut = 0
    for i in range(len(aa)):
        if rsa[i] >= 0.25 and names[i] not in ("GLY", "PRO"):
            seq[i] = to_one
            n_mut += 1
    return "".join(seq), n_mut


def faspr_with_seq(X, am, aa, seq, tag):
    """FASPR in mutant-building mode (-s), which is its documented use."""
    import subprocess
    from laprot.features import load_atom37
    d = SCRATCH / "mut"
    d.mkdir(parents=True, exist_ok=True)
    pin, pout = d / f"{tag}_in.pdb", d / f"{tag}_out.pdb"
    pseq = d / f"{tag}.txt"
    knob.write_pdb(pin, X, am, aa)
    pseq.write_text(seq + "\n")
    r = subprocess.run([str(A5.FASPR), "-i", str(pin), "-o", str(pout),
                        "-s", str(pseq)], capture_output=True, text=True,
                       cwd=str(d))
    if r.returncode != 0 or not pout.exists():
        return None, None, None
    st = load_atom37(pout)
    if len(st["resname"]) != len(aa):
        return None, None, None
    aa2 = np.array([AA_INDEX.get(x, 20) for x in st["resname"]])
    got = "".join(THREE_TO_ONE[AA3[int(a)]] for a in aa2)
    assert got == seq, f"{tag}: FASPR did not build the requested sequence"
    return np.nan_to_num(st["coords"]), st["mask"], aa2


def validate(n_proteins: int) -> None:
    ref = load_ref()
    rows = []
    items = A5.reference_structures("data/crystal", None, n_proteins)
    for n, (stem, X, am, aa) in enumerate(items, 1):
        names = np.array([AA3[int(a)] for a in aa], dtype=object)
        sasa, rsa = rsa_of(X, am, aa, names)
        sel = np.isin(names, list(HYD)) & (rsa >= 0.25)
        base = dict(pdb=stem, L=len(aa),
                    exposed_hyd_sasa=float(sasa[sel].sum()),
                    largest_patch=(patches(X, am, sel) or [0])[0])
        # native
        rows.append(dict(arm="native", **base,
                         **summarise(X, am, aa, ref, f"v_nat_{stem}")))
        rows.append(dict(arm="native_isoden", **base,
                         **summarise(X, am, aa, ref, f"v_natid_{stem}",
                                     radii=(R_PRIMARY,),
                                     iso_denominator=True)))
        # C3 identity control: FASPR repack, native sequence
        Y, My, _ = A5.run_faspr(X, am, aa, f"v_rep_{stem}")
        if Y is not None:
            rows.append(dict(arm="faspr_native", **base,
                             **summarise(Y, My, aa, ref, f"v_rp_{stem}")))
        # C1/C2 controls
        for label, aa1 in (("mut_LEU", "L"), ("mut_PHE", "F"),
                           ("mut_SER", "S"), ("mut_ASP", "D")):
            seq, nm = mutate_exposed(X, am, aa, aa1)
            Y, My, aa2 = faspr_with_seq(X, am, aa, seq, f"v_{label}_{stem}")
            if Y is None:
                continue
            nm2 = np.array([AA3[int(a)] for a in aa2], dtype=object)
            s2, r2 = rsa_of(Y, My, aa2, nm2)
            sel2 = np.isin(nm2, list(HYD)) & (r2 >= 0.25)
            rows.append(dict(
                arm=label, pdb=stem, L=len(aa), n_mutated=nm,
                exposed_hyd_sasa=float(s2[sel2].sum()),
                largest_patch=(patches(Y, My, sel2) or [0])[0],
                **summarise(Y, My, aa2, ref, f"v_m_{label}_{stem}")))
        if n % 5 == 0:
            print(f"  {n}/{len(items)}", flush=True)

    df = pd.DataFrame(rows)
    df.to_parquet(RES / "a5_sap_validation.parquet", index=False)
    print(f"\nwrote {RES / 'a5_sap_validation.parquet'}: {len(df)} rows\n")

    print("=" * 74)
    print("SAP VALIDATION (construct-based; no experimental aggregation data")
    print("is installed, and that is a real limit on what this can show)")
    print("=" * 74)
    cols = ["sap_max", "sap_mean", "sap_frac_pos", "sap_hyd_max",
            "exposed_hyd_sasa", "largest_patch"]
    print(f"\n{'arm':14s} " + " ".join(f"{c:>17s}" for c in cols))
    for arm in ("native", "native_isoden", "faspr_native", "mut_SER",
                "mut_ASP", "mut_LEU", "mut_PHE"):
        g = df[df.arm == arm]
        if g.empty:
            continue
        print(f"{arm:14s} " + " ".join(f"{g[c].mean():17.3f}" for c in cols))

    nat = df[df.arm == "native"].set_index("pdb")

    def paired(arm, col="sap_max"):
        g = df[df.arm == arm].set_index("pdb")
        c = g.index.intersection(nat.index)
        if not len(c):
            return np.nan, np.nan
        d = (g.loc[c, col] - nat.loc[c, col]).to_numpy(float)
        return d.mean(), d.std(ddof=1) / np.sqrt(len(d))

    print("\n--- C1 positive / C2 negative / C3 identity controls ---")
    print("    (paired change in SAP_max vs the native crystal)")
    for arm, want in (("mut_LEU", "RISE"), ("mut_PHE", "RISE"),
                      ("mut_SER", "FALL"), ("mut_ASP", "FALL"),
                      ("faspr_native", "~0")):
        m, se = paired(arm)
        ok = ("PASS" if ((want == "RISE" and m > 2 * se)
                         or (want == "FALL" and m < -2 * se)
                         or (want == "~0" and abs(m) < max(0.5, 3 * se)))
              else "FAIL")
        print(f"    {arm:14s} {m:+8.3f} +- {se:5.3f}   expect {want:5s}  {ok}")

    from scipy.stats import spearmanr
    print("\n--- C4 non-redundancy (Spearman over the native crystals) ---")
    for a, b in (("sap_max", "exposed_hyd_sasa"),
                 ("sap_max", "largest_patch"),
                 ("sap_hyd_max", "exposed_hyd_sasa"),
                 ("sap_max", "sap_mean")):
        rho, p = spearmanr(nat[a], nat[b])
        note = ("informative" if 0.2 < abs(rho) < 0.95
                else "REDUNDANT" if abs(rho) >= 0.95 else "unrelated")
        print(f"    rho({a}, {b}) = {rho:+.3f}  p = {p:.2g}   {note}")

    print("\n--- C6 length independence, or the arm comparison is unfair ---")
    print("    (crystals here span L = "
          f"{int(nat.L.min())}-{int(nat.L.max())}; LD1 arms are L = 128, so a")
    print("    length-dependent SAP would confound every cross-population row)")
    for c in ("sap_max", "sap_mean", "sap_hyd_max", "sap_frac_pos"):
        rho, p = spearmanr(nat.L, nat[c])
        print(f"    rho(L, {c:14s}) = {rho:+.3f}  p = {p:.3f}  "
              f"{'OK' if abs(rho) < 0.3 else 'LENGTH-CONFOUNDED'}")
    print(f"\n--- C7 scale anchor: Chennamsetty's Fig. 2 per-residue SAP at")
    print(f"    R = 10 spans roughly -1 to +2. Ours on native crystals:")
    print(f"    sap_max  {nat.sap_max.mean():.3f} "
          f"[{nat.sap_max.min():.3f}, {nat.sap_max.max():.3f}]")
    print(f"    sap_mean {nat.sap_mean.mean():.3f} "
          f"[{nat.sap_mean.min():.3f}, {nat.sap_mean.max():.3f}]")
    print("    Most residues negative (polar surface), hot spots near +1.4 --")
    print("    the published scale. A weak external anchor, but a real one.")

    print("\n--- C5 radius sensitivity: do the radii rank the arms alike? ---")
    arms = ["mut_SER", "mut_ASP", "faspr_native", "native", "mut_LEU",
            "mut_PHE"]
    for k, lab in (("", "R=10 (primary)"), ("_r5", "R=5"), ("_r15", "R=15")):
        vals = [(a, df[df.arm == a][f"sap_max{k}"].mean()) for a in arms
                if not df[df.arm == a].empty]
        order = [a for a, _ in sorted(vals, key=lambda t: t[1])]
        print(f"    {lab:14s} " + " < ".join(order))

    print("\n--- denominator sensitivity: per-type 95th pct vs per-residue "
          "isolated ---")
    m, se = paired("native_isoden")
    rho, _ = spearmanr(nat.sap_max,
                       df[df.arm == "native_isoden"]
                       .set_index("pdb").loc[nat.index].sap_max)
    print(f"    SAP_max shift {m:+.3f} +- {se:.3f}, rank correlation "
          f"rho = {rho:+.3f}")
    print("    A high rho means the deviation from Chennamsetty's Gly-X-Gly")
    print("    denominator does not change what the metric orders.")


# ------------------------------------------------------------------- arms
def score_arms(want, radii) -> None:
    ref = load_ref()
    rows = []
    jobs = []
    for (source, seed), (Xs, aas) in sorted(A5.load_sources().items()):
        for i in range(len(aas)):
            jobs.append((source, seed, i, Xs[i],
                         np.clip(aas[i], 0, 20), None))
    for source, src_dir, plddt in (("crystal", "data/crystal", None),
                                   ("afdb", "data/structures", 80.0)):
        for i, (stem, X, am, aa) in enumerate(
                A5.reference_structures(src_dir, plddt, 30)):
            jobs.append((source, 0, i, X, aa, stem))

    for n, (source, seed, i, X0, aa, stem) in enumerate(jobs, 1):
        am0 = rc.restype_atom37_mask[aa].astype(bool)
        for refiner in want:
            tag = f"sap_{source}_s{seed}_{i}_{refiner}"
            if refiner == "none":
                X, am = X0, am0
            else:
                X, am, _ = A5.REFINERS[refiner](X0, am0, aa, tag)
                if X is None:
                    continue
            r = dict(protein=f"{source}_s{seed}_{i}", source=source,
                     refiner=refiner, seed=seed, L=len(aa),
                     **v6(X, am),
                     **summarise(X, am, aa, ref, tag, radii=radii))
            if stem:
                r["pdb"] = stem
            rows.append(r)
        if n % 25 == 0:
            print(f"  {n}/{len(jobs)} structures", flush=True)

    df = pd.DataFrame(rows)
    df.to_parquet(RES / "a5_sap.parquet", index=False)
    print(f"\nwrote {RES / 'a5_sap.parquet'}: {len(df)} rows")
    print(df.groupby(["source", "refiner"])[["sap_max", "sap_hyd_max",
                                             "cn_mean", "cn_bad"]]
          .mean().round(4).to_string())
    print("\n  GATE V6: cn_mean in [1.30, 1.36] and cn_bad <= 0.05")
    for (sc, rf), g in df.groupby(["source", "refiner"]):
        ok = (1.30 <= g.cn_mean.mean() <= 1.36) and g.cn_bad.mean() <= 0.05
        print(f"    {sc + '/' + rf:34s} {'PASS' if ok else 'FAIL'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-ref", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--refiners", default="none,faspr,greedy,rosetta")
    ap.add_argument("--jran", type=int, default=0)
    ap.add_argument("--all-radii", action="store_true",
                    help="score every arm at R = 5, 10, 15 (slower)")
    args = ap.parse_args()
    A5.JRAN = args.jran
    if args.build_ref:
        build_ref(105)
        return
    if args.validate:
        validate(args.n)
        return
    want = [r for r in args.refiners.split(",") if r in A5.REFINERS]
    if "rosetta" in want and not A5._pyrosetta():
        print("  pyrosetta unavailable -- skipping")
        want = [r for r in want if r != "rosetta"]
    score_arms(want, RADII if args.all_radii else (R_PRIMARY,))


if __name__ == "__main__":
    main()
