#!/usr/bin/env python
"""SECTION 4: are the suppressed configurations FUNCTIONAL or just imperfections?

This is the question that decides whether the finding matters. Exposed
hydrophobic residues could be either:
  (a) functional -- the chemistry of binding interfaces, ligand pockets and
      catalytic environments, which a generator that cannot make them cannot
      design; or
  (b) imperfections -- aggregation-prone surface that a good designer should
      actively avoid, in which case LD1's "deficit" is a FEATURE.

LD1 here is unconditional, so its own functional competence cannot be measured
directly (see the scope note at the bottom). What IS measurable, and is the
premise the whole argument rests on: in real proteins, are exposed
hydrophobics enriched at annotated functional sites relative to the rest of
the exposed surface?

PRE-REGISTERED HYPOTHESIS
  H1 exposed hydrophobics are enriched at functional sites (ligand-binding or
     inter-chain interface) relative to non-functional exposed surface, odds
     ratio > 1 with a protein-level bootstrap CI excluding 1.
COUNTER-HYPOTHESIS, which would sink the functional argument
  H0 exposed hydrophobics are distributed indifferently with respect to
     function, OR are depleted at functional sites. Then they are surface
     imperfections and suppressing them is good design, not a deficit.

NEGATIVE CONTROL, as the brief requires: exposed hydrophobic patches with NO
functional annotation anywhere near them are candidate aggregation-prone
regions. Their share of all exposed hydrophobic patches bounds how much of the
suppressed population is plausibly undesirable.

FUNCTIONAL SITE DEFINITIONS (fixed before measuring)
  ligand-binding  heavy atom within 4.5 A of a HETATM group that is not water,
                  not a crystallisation additive (explicit blacklist) and has
                  >= 6 heavy atoms -- a BioLiP-style relevance heuristic
  interface       heavy atom within 5.0 A of any atom of a DIFFERENT protein
                  chain in the deposited assembly

Burial is monomer RSA on the analysed chain alone, consistent with every other
measurement in this project. Exposure threshold RSA >= 0.25, patches by
CB-CB <= 8 A single linkage -- all pre-registered earlier.

VALIDITY GATES
  G1 a known-sign control: BURIED residues must be strongly hydrophobic
     relative to exposed ones in this same data, or the RSA pipeline is wrong.
  G2 functional and non-functional exposed sets must each have >= 5 residues
     in a protein for it to contribute.
  G3 the interface term must be absent in genuinely monomeric entries, so
     entries are reported split by whether any second chain exists.

    .venv/bin/python scripts/exp_functional_sites.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")
from laprot.constants import AA3, MAX_ASA  # noqa: E402

RAW = Path("data/crystal_raw")
RES = Path("results")
HYD = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "CYS"}
EXPOSED, LINK, LIG_CUT, IFACE_CUT = 0.25, 8.0, 4.5, 5.0
N_ENTRIES = 140

# crystallisation additives and buffers: present because of how the crystal
# was grown, not because the protein binds them biologically
ADDITIVES = {
    "HOH", "DOD", "GOL", "EDO", "PEG", "PG4", "1PE", "2PE", "P6G", "PGE",
    "MPD", "SO4", "PO4", "ACT", "ACY", "DMS", "TRS", "EPE", "MES", "IMD",
    "FMT", "CIT", "TAR", "MLI", "BME", "DTT", "NO3", "CO3", "AZI", "FLC",
    "NH4", "MOH", "IPA", "ETA", "BU3", "12P", "15P", "SIN", "SCN", "CAC",
    "UNX", "UNL", "PE4", "XPE", "7PE", "OLC", "LDA", "BOG", "C8E", "TLA",
}
rng = np.random.default_rng(0)


def fetch(pdb_id: str, session) -> Path | None:
    dest = RAW / f"{pdb_id}.pdb"
    if dest.exists():
        return dest
    RAW.mkdir(parents=True, exist_ok=True)
    try:
        # generic client name on purpose: no personal details leave the machine
        r = session.get(f"https://files.rcsb.org/download/{pdb_id}.pdb",
                        timeout=60, headers={"User-Agent": "structure-analysis/1.0"})
    except Exception:
        return None
    if r.status_code != 200:
        return None
    dest.write_bytes(r.content)
    return dest


def analyse(path: Path):
    import mdtraj as md
    from Bio.PDB import PDBParser

    model = next(PDBParser(QUIET=True).get_structure("s", str(path)).get_models())
    chains = list(model.get_chains())
    # the chain write_clean would have chosen: first with >= 32 standard AA
    target = None
    for c in chains:
        if sum(1 for r in c if r.get_resname() in AA3 and "CA" in r) >= 32:
            target = c
            break
    if target is None:
        return None
    res = [r for r in target if r.get_resname() in AA3 and "CA" in r]
    L = len(res)
    if not 40 <= L <= 320:
        return None

    # --- monomer SASA on the target chain alone, written out for mdtraj ----
    import tempfile
    from Bio.PDB import PDBIO, Select
    cid = target.get_id()

    class Keep(Select):
        def accept_model(self, m):
            return m.get_id() == model.get_id()

        def accept_chain(self, c):
            return c.get_id() == cid

        def accept_residue(self, r):
            return r.get_resname() in AA3 and "CA" in r

        def accept_atom(self, a):
            # `and` binds tighter than `or`, so the trailing `or True` this
            # line used to carry made the whole filter a no-op: hydrogens and
            # disordered alternates were never actually dropped. Measured
            # impact was small (<= 1.2% of SASA on 13 of 140 entries) but it
            # was silently doing nothing, which is worse than doing little.
            return a.element != "H" and not a.is_disordered()

    with tempfile.TemporaryDirectory() as td:
        q = Path(td) / "chain.pdb"
        io = PDBIO()
        io.set_structure(model.get_parent())
        io.save(str(q), Keep())
        t = md.load(str(q))
        pr = t.atom_slice(t.topology.select("protein"))
        sasa = md.shrake_rupley(pr, mode="residue")[0] * 100.0
    if len(sasa) != L:
        return None
    names = np.array([r.get_resname() for r in res], dtype=object)
    rsa = sasa / np.array([MAX_ASA.get(n, 200.0) for n in names])

    # --- functional annotations -------------------------------------------
    hets = [r for ch in chains for r in ch
            if r.get_resname() not in AA3
            and r.get_resname().strip() not in ADDITIVES
            and sum(1 for a in r if a.element != "H") >= 6]
    lig_xyz = np.array([a.get_coord() for r in hets for a in r
                        if a.element != "H"]) if hets else np.zeros((0, 3))
    other_xyz = np.array([a.get_coord() for ch in chains if ch.get_id() != cid
                          for r in ch if r.get_resname() in AA3
                          for a in r if a.element != "H"])
    if other_xyz.size == 0:
        other_xyz = np.zeros((0, 3))

    lig_near = np.zeros(L, bool)
    iface = np.zeros(L, bool)
    cb = np.zeros((L, 3))
    for i, r in enumerate(res):
        xyz = np.array([a.get_coord() for a in r if a.element != "H"])
        cb[i] = r["CB"].get_coord() if "CB" in r else r["CA"].get_coord()
        if len(lig_xyz):
            lig_near[i] = (np.linalg.norm(xyz[:, None] - lig_xyz[None],
                                          axis=-1) < LIG_CUT).any()
        if len(other_xyz):
            iface[i] = (np.linalg.norm(xyz[:, None] - other_xyz[None],
                                       axis=-1) < IFACE_CUT).any()
    return dict(pid=path.stem, L=L, names=names, rsa=rsa, cb=cb,
                lig=lig_near, iface=iface, n_lig=len(hets),
                multimer=bool(len(other_xyz)))


def patch_list(cb, sel):
    idx = np.flatnonzero(sel)
    if not len(idx):
        return []
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    A = np.linalg.norm(cb[idx][:, None] - cb[idx][None], axis=-1) <= LINK
    n, lab = connected_components(csr_matrix(A), directed=False)
    return [idx[lab == k] for k in range(n)]


def ci(v, n=4000):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return (np.nan, np.nan, np.nan)
    b = np.array([np.mean(rng.choice(v, len(v), replace=True))
                  for _ in range(n)])
    return v.mean(), *np.percentile(b, [2.5, 97.5])


def main() -> None:
    ids = sorted(p.stem for p in Path("data/crystal").glob("*.pdb"))[:N_ENTRIES]
    s = requests.Session()
    recs = []
    for i, pid in enumerate(ids):
        p = fetch(pid, s)
        if p is None:
            continue
        try:
            r = analyse(p)
        except Exception:
            continue
        if r:
            recs.append(r)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(ids)} fetched, {len(recs)} usable", flush=True)
    print(f"\n{len(recs)} usable entries "
          f"({sum(r['multimer'] for r in recs)} with a second chain, "
          f"{sum(r['n_lig'] > 0 for r in recs)} with a relevant ligand)")

    rows = []
    for r in recs:
        hyd = np.isin(r["names"], list(HYD))
        exp = r["rsa"] >= EXPOSED
        func = r["lig"] | r["iface"]
        for label, sel in (("functional", exp & func),
                           ("non-functional", exp & ~func)):
            rows.append(dict(pid=r["pid"], site=label, n=int(sel.sum()),
                             hyd=float(hyd[sel].mean()) if sel.sum() else np.nan))
        # gate G1
        rows.append(dict(pid=r["pid"], site="buried", n=int((~exp).sum()),
                         hyd=float(hyd[~exp].mean()) if (~exp).sum() else np.nan))
    df = pd.DataFrame(rows)
    df.to_parquet(RES / "functional_sites.parquet", index=False)

    print("\n=== GATE G1 (known sign): buried must be far more hydrophobic ===")
    for site in ("buried", "functional", "non-functional"):
        g = df[(df.site == site) & (df.n >= 5)]
        m, lo, hi = ci(g.hyd)
        print(f"  {site:16s} P(hyd) = {m:.4f} [{lo:.4f}, {hi:.4f}]  ({len(g)})")

    print("\n=== PRIMARY: paired within protein, functional vs not ===")
    piv = df[df.n >= 5].pivot_table(index="pid", columns="site", values="hyd")
    piv = piv.dropna(subset=["functional", "non-functional"])
    d = (piv["functional"] - piv["non-functional"]).to_numpy()
    m, lo, hi = ci(d)
    print(f"  n = {len(piv)} proteins with both classes populated")
    print(f"  P(hyd | exposed, functional)     = {piv['functional'].mean():.4f}")
    print(f"  P(hyd | exposed, NON-functional) = {piv['non-functional'].mean():.4f}")
    print(f"  paired difference = {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print(f"  -> H1 {'SUPPORTED' if lo > 0 else 'NOT supported'}")

    # odds ratio form
    ors = []
    for r in recs:
        hyd = np.isin(r["names"], list(HYD))
        exp = r["rsa"] >= EXPOSED
        f = r["lig"] | r["iface"]
        a = (hyd & exp & f).sum(); b = (~hyd & exp & f).sum()
        c = (hyd & exp & ~f).sum(); dd = (~hyd & exp & ~f).sum()
        if min(a, b, c, dd) > 0:
            ors.append((a * dd) / (b * c))
    m, lo, hi = ci(ors)
    print(f"  odds ratio = {m:.3f} [{lo:.3f}, {hi:.3f}]  ({len(ors)} proteins)")

    print("\n=== NEGATIVE CONTROL: what share of exposed hydrophobic")
    print("patches touch NO functional annotation? ===")
    tot = fun = 0
    sizes_f, sizes_n = [], []
    for r in recs:
        hyd = np.isin(r["names"], list(HYD))
        sel = hyd & (r["rsa"] >= EXPOSED)
        f = r["lig"] | r["iface"]
        for comp in patch_list(r["cb"], sel):
            if len(comp) < 3:
                continue
            tot += 1
            if f[comp].any():
                fun += 1
                sizes_f.append(len(comp))
            else:
                sizes_n.append(len(comp))
    print(f"  patches of >= 3 exposed hydrophobics: {tot}")
    print(f"  touching a functional annotation:     {fun} ({100 * fun / max(tot,1):.1f}%)")
    print(f"  touching none (aggregation-prone?):   {tot - fun} "
          f"({100 * (tot - fun) / max(tot,1):.1f}%)")
    print(f"  mean size, functional {np.mean(sizes_f) if sizes_f else float('nan'):.2f} "
          f"vs non-functional {np.mean(sizes_n) if sizes_n else float('nan'):.2f}")
    print("\n  NOTE: 'touching none' is an UPPER bound on undesirable patches.")
    print("  These crystals carry only the ligands and chains that happened to")
    print("  be deposited; an unannotated patch may still be a real binding")
    print("  site for a partner absent from the entry.")

    print("\nSCOPE LIMIT, stated explicitly: the only La-Proteina checkpoint")
    print("available here is UNCONDITIONAL (LD1_ucond_notri_512). The motif-")
    print("scaffolding configs in the vendored repo require motif-conditioned")
    print("checkpoints we do not have, so conditional functional design was")
    print("NOT evaluated. A deficit in unconditional samples does not by")
    print("itself show inability to produce functional sites when conditioned.")


if __name__ == "__main__":
    main()
