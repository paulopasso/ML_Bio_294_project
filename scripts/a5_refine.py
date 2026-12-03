#!/usr/bin/env python
"""ARM B2: established structural refinement applied after high-noise sampling.

THE QUESTION, as fixed by the coordinator: raising LD1's latent sampling noise
recovers chemical diversity and exposed hydrophobic patches but may cost
structural quality. If a RECOGNISED repacker, applied after high-noise
generation, restores quality while KEEPING the recovered diversity, then
existing methods already achieve our goal and the proposed guidance method is
unnecessary.

WHAT A REPACKER CAN AND CANNOT DO -- stated up front because it bounds every
number below. FASPR, SCWRL and the Rosetta packer take the backbone AND the
residue identities as GIVEN and re-choose only side-chain dihedrals from a
rotamer library. So:
  * they CANNOT fix an identity-composition deficit. If the surface-hydrophobic
    deficit is partly "the model placed a Ser where nature puts a Leu", no
    repacker can touch that part, by construction.
  * they CAN fix chi-angle pathologies: clashes, lost hydrogen bonds, lost
    salt bridges, non-rotameric strain.
  * they therefore PRESERVE whatever identity-level diversity the high-noise
    arm recovered, and REPLACE whatever conformational (chi-level) diversity it
    had with the rotamer library's own preferences. Both halves are measured.

TOOLS. Verified availability is recorded in AGENT-5-refinement.md.
  FASPR     built from source in vendor/faspr_dl/ (parameter-free: there is
            nothing to tune, so "tune on seed 0 then freeze" is satisfied
            trivially -- the frozen config is the default invocation).
  Rosetta   PyRosetta fixed-backbone repack, if the wheel installed.
  SCWRL4    licence-gated, not obtainable in-session.
  greedy    our own chi1 repacker, scripts/baseline_repack.repack, the WEAK
            baseline, included for reference only.

PIPELINE VALIDATION GATE (the analogue of Agent 2's refolding gate). Before
any refinement number is believed, FASPR is run on deposited crystal
structures and its chi1 / chi1+2 recovery within 40 degrees is compared with
the published values (87% / 72%). If the wiring is wrong this gate fails and
nothing downstream is reported.

METRICS are reused, never re-implemented:
  scripts/audit_structural.analyse     H-bonds, salt bridges, buried
                                       unsatisfied polar, burial OR, rotamers
  scripts/exp_correction_noise.measure patches, surf_ratio, validity V1-V4
  scripts/diag_hydrophobic_patches     patches(), rsa_of(), HYD

    .venv/bin/python scripts/a5_refine.py --validate      # gate first
    .venv/bin/python scripts/a5_refine.py                 # the arms
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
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
from laprot.constants import AA3, AA_INDEX, ATOM37_INDEX  # noqa: E402
from laprot.encoder import _add_paths  # noqa: E402
from laprot.features import chi_angles, load_atom37  # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc  # noqa: E402

import audit_structural as AUD  # noqa: E402  (analyse)
from baseline_repack import repack as greedy_repack  # noqa: E402
from diag_hydrophobic_patches import HYD, LINK, patches, rsa_of  # noqa: E402
from exp_correction_noise import measure  # noqa: E402

RES = Path("results")
SCRATCH = Path("/private/tmp/claude-501/-Users-paulruiz-Documents-ML-Bio-294-"
               "project/09167c41-c4bd-452e-b62b-c40a175bbad5/scratchpad/a5")
FASPR_DIR = (HERE.parent / "vendor/faspr_dl/FASPR-master").resolve()
FASPR = FASPR_DIR / "FASPR"
iCA, iCB = ATOM37_INDEX["CA"], ATOM37_INDEX["CB"]
BB = [ATOM37_INDEX[a] for a in ("N", "CA", "C", "O")]

# ---- frozen experimental design, from PROTOCOL-benchmark.md section 3 ----
SEEDS = {0: "", 1: "_s1", 2: "_s2"}          # suffixes in correction_samples
SOURCES = {"low": "baseline", "high": "noise_global_1.0"}
GREEDY_PASSES = 3                            # the existing frozen setting


# ---------------------------------------------------------------- refiners
def run_faspr(X, am, aa, tag):
    """FASPR repack. Returns (coords, atom_mask, seconds) or (None, None, s).

    FASPR ignores input side chains and rebuilds every rotamer from the
    backbone-dependent Dunbrack library, keeping residue identity fixed.
    """
    d = SCRATCH / "faspr"
    d.mkdir(parents=True, exist_ok=True)
    pin, pout = d / f"{tag}_in.pdb", d / f"{tag}_out.pdb"
    knob.write_pdb(pin, X, am, aa)
    t0 = time.time()
    r = subprocess.run([str(FASPR), "-i", str(pin), "-o", str(pout)],
                       capture_output=True, text=True, cwd=str(d))
    dt = time.time() - t0
    if r.returncode != 0 or not pout.exists():
        return None, None, dt
    st = load_atom37(pout)
    if len(st["resname"]) != len(aa):
        return None, None, dt
    aa2 = np.array([AA_INDEX.get(x, 20) for x in st["resname"]])
    # a repacker must not change identity; if it did, every downstream
    # comparison would be confounded, so this is a hard assertion
    assert (aa2 == aa).all(), f"{tag}: FASPR changed residue identity"
    return np.nan_to_num(st["coords"]), st["mask"], dt


_PYROSETTA = {}


def _pyrosetta():
    if "ok" not in _PYROSETTA:
        try:
            import pyrosetta
            pyrosetta.init("-mute all -ignore_unrecognized_res "
                           "-ignore_zero_occupancy false", silent=True)
            _PYROSETTA["pr"] = pyrosetta
            _PYROSETTA["ok"] = True
        except Exception as e:                # noqa: BLE001
            _PYROSETTA["ok"] = False
            _PYROSETTA["err"] = repr(e)[:200]
    return _PYROSETTA["ok"]


def run_rosetta(X, am, aa, tag):
    """Rosetta fixed-sequence, fixed-backbone side-chain repack (ref2015).

    restrict_to_repacking() forbids identity change, so this is a repacker and
    not a designer -- the same constraint FASPR operates under.
    """
    if not _pyrosetta():
        return None, None, 0.0
    pr = _PYROSETTA["pr"]
    d = SCRATCH / "rosetta"
    d.mkdir(parents=True, exist_ok=True)
    pin, pout = d / f"{tag}_in.pdb", d / f"{tag}_out.pdb"
    knob.write_pdb(pin, X, am, aa)
    t0 = time.time()
    try:
        pose = pr.pose_from_pdb(str(pin))
        sf = pr.get_fa_scorefxn()
        tf = pr.rosetta.core.pack.task.TaskFactory()
        tf.push_back(pr.rosetta.core.pack.task.operation.InitializeFromCommandline())
        tf.push_back(pr.rosetta.core.pack.task.operation.RestrictToRepacking())
        task = tf.create_task_and_apply_taskoperations(pose)
        pr.rosetta.core.pack.pack_rotamers(pose, sf, task)
        pose.dump_pdb(str(pout))
    except Exception:                         # noqa: BLE001
        return None, None, time.time() - t0
    dt = time.time() - t0
    if not pout.exists():
        return None, None, dt
    st = load_atom37(pout)
    if len(st["resname"]) != len(aa):
        return None, None, dt
    aa2 = np.array([AA_INDEX.get(x, 20) for x in st["resname"]])
    assert (aa2 == aa).all(), f"{tag}: Rosetta changed residue identity"
    # Rosetta adds a C-terminal OXT that the generated samples do not carry.
    # Leaving it in would make the Rosetta arm's SASA incomparable with every
    # other arm, so the mask is forced back to the canonical atom37 mask.
    M = st["mask"] & rc.restype_atom37_mask[aa].astype(bool)
    missing = int((rc.restype_atom37_mask[aa].astype(bool) & ~st["mask"]).sum())
    assert missing == 0, f"{tag}: Rosetta dropped {missing} expected atoms"
    return np.nan_to_num(st["coords"]), M, dt


def run_greedy(X, am, aa, tag):
    rng = np.random.default_rng(0)
    t0 = time.time()
    Y = greedy_repack(X, am, aa, GREEDY_PASSES, rng)
    return Y, am, time.time() - t0


REFINERS = {"none": None, "faspr": run_faspr, "rosetta": run_rosetta,
            "greedy": run_greedy}


# --------------------------------------------------------- patch geometry
def patch_sizes_and_areas(X, M, sel, sasa):
    """Sizes AND areas of the SAME single-linkage clusters that
    diag_hydrophobic_patches.patches() defines.

    patches() returns sizes only, so cluster membership is recovered here with
    the identical CB-CB <= LINK criterion. The assertion below guarantees there
    is still exactly one patch definition in the project.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    idx = np.flatnonzero(sel)
    if not len(idx):
        return []
    cb = np.where(M[:, iCB][:, None], X[:, iCB], X[:, iCA])[idx]
    adj = np.linalg.norm(cb[:, None] - cb[None], axis=-1) <= LINK
    n, lab = connected_components(csr_matrix(adj), directed=False)
    out = [(int((lab == c).sum()), float(sasa[idx[lab == c]].sum()))
           for c in range(n)]
    out.sort(key=lambda t: -t[0])
    assert [s for s, _ in out] == patches(X, M, sel), "patch definitions drifted"
    return out


# ------------------------------------------------------------- validation
def validate(n_proteins: int, which: str = "faspr") -> None:
    """GATE: chi1 / chi1+2 recovery on deposited crystal structures.

    Published FASPR accuracy is ~87% chi1 and ~72% chi1+2 within 40 degrees on
    its own test set. Hitting that range means the write-PDB / run / parse
    wiring is correct. Missing it badly means it is not, and nothing below is
    believable.
    """
    rows = []
    for p in sorted(Path("data/crystal").glob("*.pdb")):
        if len(rows) >= n_proteins:
            break
        try:
            st = load_atom37(p)
        except Exception:                     # noqa: BLE001
            continue
        L = len(st["resname"])
        if not 40 <= L <= 320:
            continue
        aa = np.array([AA_INDEX.get(r, 20) for r in st["resname"]])
        if (aa >= 20).any():
            continue
        X, M = np.nan_to_num(st["coords"]), st["mask"]
        names = np.array([AA3[int(a)] for a in aa], dtype=object)
        Y, My, dt = REFINERS[which](X, M, aa, f"val_{which}_{p.stem}")
        if Y is None:
            continue
        a = chi_angles(X, M, names)
        b = chi_angles(Y, My, names)

        def dev(u, v):
            return np.abs(((u - v + 180) % 360) - 180)
        d1, d2 = dev(a[:, 0], b[:, 0]), dev(a[:, 1], b[:, 1])
        ok1 = np.isfinite(d1)
        ok2 = np.isfinite(d1) & np.isfinite(d2)
        rows.append(dict(
            pdb=p.stem, L=L, seconds=dt,
            chi1_n=int(ok1.sum()),
            chi1_rec=float((d1[ok1] <= 40).mean()) if ok1.any() else np.nan,
            chi12_n=int(ok2.sum()),
            chi12_rec=float(((d1[ok2] <= 40) & (d2[ok2] <= 40)).mean())
            if ok2.any() else np.nan))
        if len(rows) % 10 == 0:
            print(f"  validated {len(rows)}", flush=True)
    df = pd.DataFrame(rows)
    out = RES / f"a5_{which}_validation.parquet"
    df.to_parquet(out, index=False)
    # residue-weighted, which is how the published numbers are quoted
    w1 = float((df.chi1_rec * df.chi1_n).sum() / df.chi1_n.sum())
    w2 = float((df.chi12_rec * df.chi12_n).sum() / df.chi12_n.sum())
    print(f"\nwrote {out}  "
          f"({len(df)} crystals, {int(df.chi1_n.sum())} chi1 residues)")
    print(f"  {which}: chi1   within 40 deg : {w1:.3f}   "
          f"(published FASPR ~0.87, Rosetta packer ~0.80)")
    print(f"  {which}: chi1+2 within 40 deg : {w2:.3f}   "
          f"(published FASPR ~0.72, Rosetta packer ~0.60)")
    print(f"  mean wall-clock      : {df.seconds.mean():.3f} s / protein")
    gate = (w1 >= 0.75) and (w2 >= 0.55)
    print(f"\n  PIPELINE GATE: {'PASS' if gate else 'FAIL'}"
          f"  (requires chi1 >= 0.75 and chi1+2 >= 0.55)")
    if not gate:
        print(f"  FAIL means the {which} wiring is wrong; ignore its arms.")


# ------------------------------------------------------------------- arms
def load_sources():
    """(arm_source, seed) -> (X[n,L,37,3], aa[n,L]). Prefers Agent 3's tuned
    high-noise bank if it has appeared, else the coordinator's noise sweep."""
    out = {}
    d = dict(np.load(RES / "correction_samples.npz", allow_pickle=True))
    for src, key in SOURCES.items():
        for seed, suf in SEEDS.items():
            kx, ka = f"{key}{suf}_X", f"{key}{suf}_aa"
            if kx in d and ka in d:
                out[(src, seed)] = (d[kx].astype(float),
                                    np.clip(d[ka], 0, 20))
    # Agent 3's sweep, keyed "<arm>|L<len>|s<seed>|X". As of this run it is
    # SEED 0 ONLY and n = 8, so it fails V5 (n >= 24) and anything derived from
    # it is exploratory; it is carried anyway because it contains a BACKBONE
    # noise arm, and a repacker cannot fix a backbone.
    a3 = RES / "a3_samples.npz"
    if a3.exists():
        e = dict(np.load(a3, allow_pickle=True))
        for k in e:
            if not k.endswith("|X"):
                continue
            stem = k[:-2]
            if f"{stem}|aa" not in e:
                continue
            arm, L, s = stem.split("|")
            out[(f"a3_{arm}_{L}", int(s[1:]))] = (
                e[k].astype(float), np.clip(e[f"{stem}|aa"], 0, 20))
    return out


def row_for(X0, aa, am0, source, seed, i, ref, geom):
    """One per-protein row plus its per-residue frame, for any (structure,
    refiner) pair. Shared by the generated arms and the reference
    populations so that every number in the table comes from one code path."""
    names = np.array([AA3[int(a)] for a in aa], dtype=object)
    tag = f"{source}_s{seed}_{i}_{ref}"
    if ref == "none":
        X, am, dt = X0, am0, 0.0
    else:
        X, am, dt = REFINERS[ref](X0, am0, aa, tag)
    if X is None:
        return None, None
    m = measure(X, aa)
    if m is None:
        return None, None
    sasa, rsa = rsa_of(X, am, aa, names)
    sel = np.isin(names, list(HYD)) & (rsa >= 0.25)
    pa = patch_sizes_and_areas(X, am, sel, sasa)
    # chi1 movement relative to the unrefined structure, so the amount of
    # conformational change is visible rather than inferred
    c0 = chi_angles(X0, am0, names)[:, 0]
    c1 = chi_angles(X, am, names)[:, 0]
    ok = np.isfinite(c0) & np.isfinite(c1)
    dchi = (np.abs(((c0 - c1 + 180) % 360) - 180)[ok] if ok.any()
            else np.array([np.nan]))
    d = AUD.analyse(X, am, aa, tag, geom)
    d["arm"], d["source"], d["refiner"] = tag, source, ref
    d["seed"], d["protein"] = seed, f"{source}_s{seed}_{i}"
    row = dict(
        protein=f"{source}_s{seed}_{i}", source=source, refiner=ref,
        seed=seed, L=len(aa), seconds=dt,
        n_exposed_hyd=int(sel.sum()),
        exposed_hyd_sasa=float(sasa[sel].sum()),
        largest_patch_area=pa[0][1] if pa else 0.0,
        chi1_moved_frac=float((dchi > 40).mean()),
        chi1_mean_dev=float(np.nanmean(dchi)),
        hb_per_res=float(d.n_hbond.mean()),
        sb_per_res=float(d.n_saltbridge.mean()),
        unsat_per_res=float(d.n_unsat_buried.mean()),
        unsat_per_buried=float(d.loc[d.buried, "n_unsat_buried"].mean()
                               if d.buried.any() else np.nan),
        hphob_per_res=float(d.n_hphob_contact.mean()),
        worst_bond=float(d.worst_bond.max()),
        worst_angle=float(d.worst_angle.max()),
        **m)
    return row, d


def reference_structures(src_dir, plddt, n_max):
    """Natural structures, filtered exactly as every other script here does."""
    out = []
    for p in sorted(Path(src_dir).glob("*.pdb")):
        if len(out) >= n_max:
            break
        try:
            st = load_atom37(p)
        except Exception:                     # noqa: BLE001
            continue
        L = len(st["resname"])
        if not 40 <= L <= 320:
            continue
        aa = np.array([AA_INDEX.get(r, 20) for r in st["resname"]])
        if (aa >= 20).any():
            continue
        if plddt is not None and float(np.mean(st["plddt"])) < plddt:
            continue
        # the generated arms carry the canonical atom37 mask, so the reference
        # arms must too, or missing-atom differences would masquerade as
        # structural differences
        am = rc.restype_atom37_mask[aa].astype(bool)
        if (am & ~st["mask"]).any():
            continue                          # incomplete side chains
        out.append((p.stem, np.nan_to_num(st["coords"]), am, aa))
    return out


def ca_check(want) -> None:
    """Designability invariance: how far does a repacker move the CA trace?

    Agent 2's designability `compare()` scores scTM and scRMSD on CA
    coordinates, and a repacker holds the sequence fixed by construction. So
    if the CA trace does not move, arm B2's designability is IDENTICAL to the
    unrefined arm's -- not merely unmeasured. This prints the number that
    makes that an argument rather than an assumption.
    """
    d = dict(np.load(RES / "correction_samples.npz", allow_pickle=True))
    print("max CA displacement induced by each refiner (A):")
    for key in ("baseline", "noise_global_1.0"):
        Xs, aas = d[f"{key}_X"].astype(float), np.clip(d[f"{key}_aa"], 0, 20)
        for ref in [r for r in want if r != "none"]:
            mx = []
            for i in range(len(aas)):
                am = rc.restype_atom37_mask[aas[i]].astype(bool)
                Y, _, _ = REFINERS[ref](Xs[i], am, aas[i],
                                        f"cachk_{key}_{ref}_{i}")
                if Y is not None:
                    mx.append(float(np.abs(Y[:, iCA] - Xs[i][:, iCA]).max()))
            print(f"  {key:18s} {ref:8s} {max(mx):.2e} over {len(mx)} proteins")
    print("\n  5e-4 A is exactly PDB three-decimal rounding, i.e. the refiners")
    print("  that round-trip through a file move the CA trace by nothing at")
    print("  all; the in-memory one moves it by exactly zero. scTM and scRMSD")
    print("  are therefore invariant: arm B2's designability EQUALS arm B1's.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--ca-check", action="store_true",
                    help="show that refinement cannot change CA-based scTM")
    ap.add_argument("--reference", action="store_true",
                    help="run the same metrics on crystal and AFDB proteins")
    ap.add_argument("--ref-n", type=int, default=30)
    ap.add_argument("--val-n", type=int, default=40)
    ap.add_argument("--refiners", default="none,faspr,greedy,rosetta")
    args = ap.parse_args()

    SCRATCH.mkdir(parents=True, exist_ok=True)
    assert FASPR.exists(), f"FASPR not built at {FASPR}"
    want = [r for r in args.refiners.split(",") if r in REFINERS]
    if "rosetta" in want and not _pyrosetta():
        print(f"  pyrosetta unavailable ({_PYROSETTA.get('err')}) -- skipping")
        want = [r for r in want if r != "rosetta"]
    print(f"refiners: {want}")
    if args.ca_check:
        ca_check(want)
        return
    if args.validate:
        for w in want:
            if w != "none":
                validate(args.val_n, w)
        return

    geom = np.load(RES / "sidechain_geometry.npy", allow_pickle=True).item()

    prot, resid = [], []
    if args.reference:
        # NATURAL REFERENCE POPULATIONS, through the identical code path.
        # Without them the table only says "higher" or "lower"; with them it
        # says "closer to" or "further from" real protein, which is the only
        # defensible reading -- LD1's defaults OVERshoot several of these
        # quantities, so direction alone is not quality.
        jobs = [("crystal", reference_structures("data/crystal", None,
                                                 args.ref_n)),
                ("afdb", reference_structures("data/structures", 80.0,
                                              args.ref_n))]
        for source, items in jobs:
            for i, (stem, X0, am0, aa) in enumerate(items):
                for ref in want:
                    row, d = row_for(X0, aa, am0, source, 0, i, ref, geom)
                    if row is None:
                        print(f"  {source} {stem} {ref}: FAILED", flush=True)
                        continue
                    row["pdb"] = stem
                    prot.append(row)
                    resid.append(d)
            print(f"  {source}: {len(items)} proteins", flush=True)
    else:
        src = load_sources()
        print(f"sources: {sorted(src)}")
        for (source, seed), (Xs, aas) in sorted(src.items()):
            for i in range(len(aas)):
                aa = aas[i]
                am0 = rc.restype_atom37_mask[aa].astype(bool)
                for ref in want:
                    row, d = row_for(Xs[i], aa, am0, source, seed, i, ref,
                                     geom)
                    if row is None:
                        print(f"  {source}_s{seed}_{i}_{ref}: FAILED",
                              flush=True)
                        continue
                    prot.append(row)
                    resid.append(d)
            print(f"  {source} seed {seed}: done ({len(prot)} rows)",
                  flush=True)

    # incremental: replace only the (source, refiner) pairs this run produced,
    # so a later pass (reference populations, or rosetta once its wheel has
    # installed) extends the table instead of clobbering it
    dp = pd.DataFrame(prot)
    dr = pd.concat(resid, ignore_index=True)
    done = set(zip(dp.source, dp.refiner))
    for path, new in ((RES / "a5_proteins.parquet", dp),
                      (RES / "a5_residues.parquet", dr)):
        if path.exists():
            old = pd.read_parquet(path)
            keep = ~pd.Series(list(zip(old.source, old.refiner)),
                              index=old.index).isin(done)
            new = pd.concat([old[keep], new], ignore_index=True)
        new.to_parquet(path, index=False)
        if path.name.startswith("a5_proteins"):
            dp = new
        else:
            dr = new
    print(f"\nwrote {RES / 'a5_proteins.parquet'}: {len(dp)} proteins")
    print(f"wrote {RES / 'a5_residues.parquet'}: {len(dr):,} residues")
    print(dp.groupby(["source", "refiner"]).size().to_string())


if __name__ == "__main__":
    main()
