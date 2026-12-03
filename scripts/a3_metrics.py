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
    out.update(chi1_diversity(X, aa))
    return out


AFDB_ROT = afdb_rot_reference()


def main() -> None:
    print(f"AFDB chi1 rotamer reference m/p/t = {np.round(AFDB_ROT, 4)}")
    z = np.load(NPZ, allow_pickle=True)
    keys = sorted(k[:-2] for k in z.files if k.endswith("|X"))
    rows = []
    for key in keys:
        arm, Lk, sk = key.split("|")
        X, A = z[f"{key}|X"], z[f"{key}|aa"]
        for i in range(len(A)):
            m = measure(X[i], A[i])
            if m is None:
                print(f"  SKIP {key}[{i}]: SASA failed")
                continue
            e = extras(X[i], A[i])
            assert e["xcheck_largest"] == m["largest_patch"], key
            bb = float(arm.split("_")[0][2:])
            lat = float(arm.split("_")[1][3:])
            rows.append(dict(arm=arm, bb_noise=bb, lat_noise=lat,
                             L=int(Lk[1:]), seed=int(sk[1:]), idx=i,
                             **m, **{k: v for k, v in e.items()
                                     if k != "xcheck_largest"}))
        print(f"  {key}: {len(A)} proteins", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT, index=False)
    print(f"\nwrote {OUT}: {len(df)} proteins, {df.arm.nunique()} arms")


if __name__ == "__main__":
    main()
