#!/usr/bin/env python
"""PRACTICAL SIGNIFICANCE: can LD1 produce surface hydrophobic patches?

Exposed hydrophobic patches are where proteins bind: protein-protein
interfaces, ligand pockets, oligomerisation surfaces. The audit found LD1
places 3-4x too few hydrophobic residues at RSA > 0.5 even after normalising
for composition. The question that decides whether this matters is whether the
survivors still CLUSTER into usable patches, or whether the surface is left
uniformly polar.

PRE-REGISTERED METRICS (patch = single-linkage cluster of exposed hydrophobic
residues with CB-CB <= 8 A, exposure RSA >= 0.25, both thresholds already
fixed in the pre-registration):
  primary   largest patch size per protein, and exposed hydrophobic SASA in A^2
  secondary number of patches of >= 3 residues

VALIDITY GATE. A patch metric must be sensitive to clustering, not merely to
count. Control: randomly reassign which residues are hydrophobic, holding the
count and the burial profile fixed. Real proteins must beat that shuffle, or
the metric is only re-measuring composition.

No autoencoder is needed, so this is pure geometry over cached structures.

    .venv/bin/python scripts/diag_hydrophobic_patches.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")
from laprot import knob  # noqa: E402
from laprot.constants import AA3, AA_INDEX, ATOM37_INDEX, MAX_ASA  # noqa: E402
from laprot.encoder import _add_paths  # noqa: E402
from laprot.features import load_atom37  # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc  # noqa: E402

RES = Path("results")
iCA, iCB = ATOM37_INDEX["CA"], ATOM37_INDEX["CB"]
HYD = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "CYS"}
EXPOSED, LINK = 0.25, 8.0
rng = np.random.default_rng(0)


def rsa_of(X, M, aa, names):
    import mdtraj as md
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        q = Path(td) / "s.pdb"
        knob.write_pdb(q, X, M, aa)
        t = md.load(str(q))
        pr = t.atom_slice(t.topology.select("protein"))
        s = md.shrake_rupley(pr, mode="residue")[0] * 100.0
    if len(s) != len(aa):
        return None, None
    return s, s / np.array([MAX_ASA.get(n, 200.0) for n in names])


def patches(X, M, sel):
    """Single-linkage clusters of the selected residues by CB-CB distance."""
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
            stack.extend(np.flatnonzero(d[k] & ~np.isin(np.arange(len(idx)),
                                                         list(seen))))
        out.append(len(comp))
    return sorted(out, reverse=True)


def analyse(X, M, aa, names, tag, arm):
    sasa, rsa = rsa_of(X, M, aa, names)
    if sasa is None:
        return None
    hyd = np.isin(names, list(HYD))
    sel = hyd & (rsa >= EXPOSED)
    ps = patches(X, M, sel)
    # gate control: same NUMBER of exposed-hydrophobic residues, but placed
    # at random among exposed positions, so clustering is destroyed while
    # count and burial profile are preserved
    expo = np.flatnonzero(rsa >= EXPOSED)
    shuf = []
    for _ in range(10):
        pick = rng.choice(expo, min(int(sel.sum()), len(expo)), replace=False)
        s2 = np.zeros(len(aa), bool)
        s2[pick] = True
        q = patches(X, M, s2)
        shuf.append(q[0] if q else 0)
    return dict(arm=arm, tag=tag, L=len(aa),
                n_exposed_hyd=int(sel.sum()),
                largest_patch=ps[0] if ps else 0,
                n_patches_ge3=int(sum(1 for v in ps if v >= 3)),
                exposed_hyd_sasa=float(sasa[sel].sum()),
                largest_patch_shuffled=float(np.mean(shuf)))


def main() -> None:
    rows = []
    for arm, src, plddt in (("experimental", "data/crystal", None),
                            ("afdb", "data/structures", 80.0)):
        n = 0
        for p in sorted(Path(src).glob("*.pdb")):
            if n >= 90:
                break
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
            if plddt is not None and float(np.mean(st["plddt"])) < plddt:
                continue
            r = analyse(np.nan_to_num(st["coords"]), st["mask"], aa,
                        np.array(st["resname"], dtype=object), p.stem, arm)
            if r:
                rows.append(r)
            n += 1
            if n % 30 == 0:
                print(f"  {arm} {n}", flush=True)
    for s in knob.load_bank(RES / "knob_samples.npz"):
        am = rc.restype_atom37_mask[np.clip(s["aa"], 0, 20)].astype(bool)
        names = np.array([AA3[int(a)] for a in s["aa"]], dtype=object)
        r = analyse(s["X"], am, s["aa"], names, s["tag"], "generated")
        if r:
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_parquet(RES / "hydrophobic_patches.parquet", index=False)
    print(f"\nwrote results/hydrophobic_patches.parquet: {len(df)} proteins\n")

    def ci(v):
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        b = np.array([np.mean(rng.choice(v, len(v), replace=True))
                      for _ in range(4000)])
        return v.mean(), *np.percentile(b, [2.5, 97.5])

    cols = [("n_exposed_hyd", "exposed hydrophobic residues"),
            ("largest_patch", "LARGEST exposed hydrophobic patch"),
            ("n_patches_ge3", "patches of >= 3 residues"),
            ("exposed_hyd_sasa", "exposed hydrophobic SASA (A^2)"),
            ("largest_patch_shuffled", "largest patch, SHUFFLED control")]
    for c, label in cols:
        print(f"--- {label} ---")
        for arm in ("experimental", "afdb", "generated"):
            g = df[df.arm == arm]
            m, lo, hi = ci(g[c])
            print(f"  {arm:14s} {m:9.3f}  [{lo:.3f}, {hi:.3f}]  ({len(g)})")
        print()

    print("=== VALIDITY GATE: does the patch metric see clustering? ===")
    for arm in ("experimental", "afdb", "generated"):
        g = df[df.arm == arm]
        d = (g.largest_patch - g.largest_patch_shuffled).to_numpy(float)
        m, lo, hi = ci(d)
        v = "beats shuffle" if lo > 0 else "NO clustering signal"
        print(f"  {arm:14s} real - shuffled = {m:+.3f} [{lo:+.3f}, {hi:+.3f}]"
              f"  {v}")

    print("\n=== normalised: largest patch per exposed hydrophobic residue ===")
    for arm in ("experimental", "afdb", "generated"):
        g = df[df.arm == arm]
        r = (g.largest_patch / g.n_exposed_hyd.replace(0, np.nan)).to_numpy()
        m, lo, hi = ci(r)
        print(f"  {arm:14s} {m:.4f} [{lo:.4f}, {hi:.4f}]")
    print("\n  This asks whether the FEWER exposed hydrophobics LD1 does")
    print("  place still cluster as well. If the ratio matches, the patch")
    print("  deficit is entirely a count deficit, not a placement one.")


if __name__ == "__main__":
    main()
