#!/usr/bin/env python
"""AGENT 3 / sampling baselines: metrics over the generated noise-sweep bank.

Reads `results/a3_samples.npz` (written by `scripts/a3_gen.py`) and writes one
row per protein to `results/a3_noise_sweep.parquet`.

Metric definitions are NOT re-invented. `surf_ratio`, `largest_patch`,
`n_patches_ge3`, `mean_rsa` and the validity quantities come straight from
`scripts/exp_correction_noise.py::measure` / `::validity`; patches come from
`scripts/diag_hydrophobic_patches.py::patches` (RSA >= 0.25, CB-CB <= 8 A,
single linkage). What is added here, and only here:

  * `largest_patch_area` -- the Shrake-Rupley SASA (A^2) summed over the
    members of the largest patch, i.e. the aggregation-risk proxy the
    protocol asks for in A^2 rather than in residues. Needs patch MEMBERSHIP,
    which `patches()` does not return, so `patch_components()` reproduces the
    same single-linkage components and is ASSERTED to give an identical size
    list to `patches()` on every protein.
  * `exposed_hyd_sasa` -- as in diag_hydrophobic_patches.
  * `nearclash` -- heavy-atom pairs < 3.0 A per residue (protocol section 5).
  * V6 (protocol amendment): peptide bond C(i)-N(i+1) -- `pep_mean` and
    `pep_frac_ok`, the fraction within 0.1 A of 1.329 A. Measured, not assumed,
    even though pure noise changes should not touch it.
  * chemical diversity: 3-state chi1 rotamer entropy (bits), total variation
    distance of the chi1 rotamer distribution against AFDB
    (`results/audit_afdb.parquet`), mean within-well sd of chi1, and the
    Shannon entropy of the amino-acid composition (bits).

All of these are protein-level, which is what the protocol's protein-level
bootstrap requires.

    .venv/bin/python scripts/a3_metrics.py
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from diag_hydrophobic_patches import HYD, LINK, EXPOSED, patches, rsa_of  # noqa: E402
from exp_correction_noise import measure, validity  # noqa: E402
from laprot.constants import AA3, ATOM37_INDEX  # noqa: E402
from laprot.encoder import _add_paths  # noqa: E402
from laprot.features import chi_angles, rotamer_state  # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc  # noqa: E402

RES = Path("results")
NPZ = RES / "a3_samples.npz"
OUT = RES / "a3_noise_sweep.parquet"
iCA, iCB = ATOM37_INDEX["CA"], ATOM37_INDEX["CB"]
iN, iC = ATOM37_INDEX["N"], ATOM37_INDEX["C"]
PEP_IDEAL, PEP_TOL = 1.329, 0.1
ROT = ("m", "p", "t")


def patch_components(X, M, sel):
    """Same single-linkage patches as diag_hydrophobic_patches.patches, but
    returning the member residue indices rather than only the sizes."""
    idx = np.flatnonzero(sel)
    if not len(idx):
        return []
    cb = np.where(M[:, iCB][:, None], X[:, iCB], X[:, iCA])[idx]
    d = np.linalg.norm(cb[:, None] - cb[None], axis=-1) <= LINK
    seen, out = set(), []
    for a in range(len(idx)):
        if a in seen:
            continue
        stack, comp = [a], []
        while stack:
            k = stack.pop()
            if k in seen:
                continue
            seen.add(k)
            comp.append(k)
            stack.extend(np.flatnonzero(d[k]))
        out.append(idx[comp])
    return sorted(out, key=len, reverse=True)


def afdb_rot_reference() -> np.ndarray:
    d = pd.read_parquet(RES / "audit_afdb.parquet")
    v = d.rot1.astype(str).value_counts()
    c = np.array([float(v.get(s, 0)) for s in ROT])
    return c / c.sum()


def chi1_diversity(X, aa) -> dict:
    names = np.array([AA3[int(a)] for a in np.clip(aa, 0, 20)], dtype=object)
    am = rc.restype_atom37_mask[np.clip(aa, 0, 20)].astype(bool)
    chi = chi_angles(X, am, names)[:, 0].astype(float)
    st = np.asarray(rotamer_state(chi), dtype=object)
    ok = np.isin(st, list(ROT)) & np.isfinite(chi)
    out = dict(n_chi1=int(ok.sum()), chi1_entropy=np.nan, rot_tvd=np.nan,
               chi1_well_sd=np.nan)
    if ok.sum() < 10:
        return out
    c = np.array([float((st[ok] == s).sum()) for s in ROT])
    p = c / c.sum()
    nz = p[p > 0]
    out["chi1_entropy"] = float(-(nz * np.log2(nz)).sum())
    out["rot_tvd"] = float(0.5 * np.abs(p - AFDB_ROT).sum())
    sds = [np.std(chi[ok][st[ok] == s]) for s in ROT if (st[ok] == s).sum() >= 3]
    if sds:
        out["chi1_well_sd"] = float(np.mean(sds))
    return out


def peptide_bond(X) -> dict:
    """V6: C(i)-N(i+1) peptide bond length."""
    d = np.linalg.norm(X[1:, iN] - X[:-1, iC], axis=-1)
    d = d[np.isfinite(d) & (d > 0)]
    if not len(d):
        return dict(pep_mean=np.nan, pep_frac_ok=np.nan)
    return dict(pep_mean=float(d.mean()),
                pep_frac_ok=float((np.abs(d - PEP_IDEAL) <= PEP_TOL).mean()))


def nearclash(X, aa) -> float:
    aa = np.clip(np.asarray(aa), 0, 20)
    am = rc.restype_atom37_mask[aa].astype(bool)
    P = X[am]
    ri = np.repeat(np.arange(len(aa)), am.sum(1))
    D = np.linalg.norm(P[:, None] - P[None], axis=-1)
    np.fill_diagonal(D, 9e9)
    adj = np.abs(ri[:, None] - ri[None]) <= 1
    return float(((D < 3.0) & ~adj).sum() / 2 / len(aa))


def extras(X, aa) -> dict:
    aa = np.clip(np.asarray(aa), 0, 20)
    am = rc.restype_atom37_mask[aa].astype(bool)
    names = np.array([AA3[int(a)] for a in aa], dtype=object)
    sasa, rsa = rsa_of(X, am, aa, names)
    if sasa is None:
        return {}
    hyd = np.isin(names, list(HYD))
    sel = hyd & (rsa >= EXPOSED)
    comps = patch_components(X, am, sel)
    sizes = [len(c) for c in comps]
    assert sizes == patches(X, am, sel), "patch_components disagrees with patches()"
    _, cnt = np.unique(aa, return_counts=True)
    q = cnt / cnt.sum()
    out = dict(
        largest_patch_area=float(sasa[comps[0]].sum()) if comps else 0.0,
        exposed_hyd_sasa=float(sasa[sel].sum()),
        total_sasa=float(sasa.sum()),
        hyd_frac=float(hyd.mean()),
        aa_entropy=float(-(q * np.log2(q)).sum()),
        nearclash=nearclash(X, aa),
        xcheck_largest=sizes[0] if sizes else 0,
    )
    out.update(peptide_bond(X))
    out.update(chi1_diversity(X, aa))
    return out


AFDB_ROT = afdb_rot_reference()


# Canonical B0 bank (protocol amendment 9a): results/correction_samples.npz is
# CANONICAL for B0, 30 proteins over seeds 0/1/2 at n=10, L=128. Agent 2's
# designability runs against it, so every benchmark row must come from it.
# `noise_global_1.0` in the same file is the latent-only eta_z=1.0 arm on the
# same canonical footing, which makes it a free matched reference.
CANON = RES / "correction_samples.npz"
CANON_ARMS = {"baseline": "bb0.1_lat0.1", "noise_global_1.0": "bb0.1_lat1"}
CANON_SEED = {"": 0, "_s1": 1, "_s2": 2}


# arm-name suffix -> stage label, so the parquet never has to be guessed at
SUFFIX_STAGE = {"_FINAL": "final", "_SCALED": "final_scaled",
                "_PILOT": "pilot", "_P200": "parents_L200",
                # _EQ8 arms are bit-identity probes: regenerations of a
                # canonical seed-0 cell at matched batch and thread count,
                # so every protein duplicates one already in the canonical
                # bank. They must never land in `exploratory` and be counted
                # as samples -- they are evidence that the generator matches.
                "_EQ8": "equivalence_test"}


def STAGE_OF(arm: str) -> str:
    for suf, st in SUFFIX_STAGE.items():
        if arm.endswith(suf):
            return st
    return "exploratory"


def canonical_rows():
    """Yield (arm, L, seed, X, aa) for the canonical B0/eta_z=1.0 bank."""
    if not CANON.exists():
        return
    z = np.load(CANON, allow_pickle=True)
    for raw, arm in CANON_ARMS.items():
        for suf, seed in CANON_SEED.items():
            kx, ka = f"{raw}{suf}_X", f"{raw}{suf}_aa"
            if kx in z.files and ka in z.files:
                yield arm, 128, seed, z[kx], z[ka]


def main() -> None:
    print(f"AFDB chi1 rotamer reference m/p/t = {np.round(AFDB_ROT, 4)}")
    z = np.load(NPZ, allow_pickle=True)
    keys = sorted(k[:-2] for k in z.files if k.endswith("|X"))
    jobs = [(k.split("|")[0], int(k.split("|")[1][1:]), int(k.split("|")[2][1:]),
             z[f"{k}|X"], z[f"{k}|aa"], "a3_samples",
             STAGE_OF(k.split("|")[0]))
            for k in keys]
    jobs += [(arm, L, s_, X, A, "correction_samples", "canonical")
             for arm, L, s_, X, A in canonical_rows()]
    rows = []
    for arm, Lv, seed, X, A, bank, stage in jobs:
        key = f"{bank}:{arm}|L{Lv}|s{seed}"
        for i in range(len(A)):
            m = measure(X[i], A[i])
            if m is None:
                print(f"  SKIP {key}[{i}]: SASA failed")
                continue
            e = extras(X[i], A[i])
            assert e["xcheck_largest"] == m["largest_patch"], key
            bb = float(arm.split("_")[0][2:])
            lat = float(arm.split("_")[1][3:])
            rows.append(dict(arm=arm, bank=bank, stage=stage,
                             bb_noise=bb, lat_noise=lat,
                             L=Lv, seed=seed, idx=i,
                             **m, **{k: v for k, v in e.items()
                                     if k != "xcheck_largest"}))
        print(f"  {key}: {len(A)} proteins", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT, index=False)
    print(f"\nwrote {OUT}: {len(df)} proteins, {df.arm.nunique()} arms")


if __name__ == "__main__":
    main()
