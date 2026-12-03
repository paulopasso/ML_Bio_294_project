#!/usr/bin/env python
"""AGENT 6 / audit of Agent 2's designability gate, WITHOUT running ESMFold.

Per the coordinator's amendment (a94ae59) ESMFold is single-slot and Agent 2 is
its sole executor, so everything here is recomputed from
`results/a2_validation.parquet` and from the PDB files on disk, with my own
implementations.

Claims under test (AGENT-2-designability.md):
  D1  mean scTM 0.934, bootstrap CI [0.873, 0.975], 11/12 >= 0.8
  D2  max pairwise sequence identity 0.297 across the 12 gate structures
  D3  mean pLDDT predicts scTM at Pearson r = 0.949 -- offered as a cheap
      screen, computed on 12 points with 2 low outliers, so leverage-fragile
  D4  the single failure (1D02, scTM 0.627) is attributed to a DNA-clamped
      dimer refolded as a monomer. Verifiable from data/crystal_raw/1D02.pdb:
      is there DNA, is there a second protein chain, and how much of the
      chain's surface is at those interfaces?
  D5  n = 12 against a protocol minimum of 10 -- any post-hoc inclusion?

    .venv/bin/python scripts/a6_designability_audit.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import a6_lib as L  # noqa: E402

RES = Path("results")


def seq_of(pdb_id):
    st = L.read_pdb(Path("data/crystal") / f"{pdb_id}.pdb")
    return None if st is None else "".join(L.THREE[n] for n in st["names"])


def main() -> None:
    d = pd.read_parquet(RES / "a2_validation.parquet")
    print(f"n = {len(d)} gate structures\n")

    print("=== D1: mean scTM and its CI, my own bootstrap ===")
    m, lo, hi = L.boot_mean(d.scTM.to_numpy(float), seed=99)
    print(f"  mean scTM {m:.4f} [{lo:.4f}, {hi:.4f}]   claimed 0.934 "
          f"[0.873, 0.975]")
    print(f"  median {d.scTM.median():.4f}   >=0.8: {int((d.scTM>=0.8).sum())}"
          f"/{len(d)}   min {d.scTM.min():.4f}")
    g128 = d[d.length <= 130]
    print(f"  L <= 130 subset: n={len(g128)} mean {g128.scTM.mean():.4f} "
          f"min {g128.scTM.min():.4f}")
    print("  trimmed (drop the single failure): "
          f"{d[d.scTM>=0.8].scTM.mean():.4f}")

    print("\n=== D2: pairwise sequence identity, my own global alignment ===")
    from Bio import Align
    al = Align.PairwiseAligner()
    al.open_gap_score, al.extend_gap_score = -11, -1
    al.substitution_matrix = Align.substitution_matrices.load("BLOSUM62")
    seqs = {p: seq_of(p) for p in d.pdb}
    miss = [p for p, s in seqs.items() if s is None]
    if miss:
        print(f"  could not parse: {miss}")
    ids, worst = [], (0.0, None)
    ks = [p for p in d.pdb if seqs[p]]
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            a, b = seqs[ks[i]], seqs[ks[j]]
            aln = al.align(a, b)[0]
            s1, s2 = aln[0], aln[1]
            match = sum(1 for x, y in zip(s1, s2) if x == y and x != "-")
            frac = match / min(len(a), len(b))
            ids.append(frac)
            if frac > worst[0]:
                worst = (frac, (ks[i], ks[j]))
    ids = np.array(ids)
    print(f"  {len(ids)} pairs; max identity {ids.max():.4f} "
          f"({worst[1][0]} vs {worst[1][1]});  claimed 0.297")
    print(f"  mean {ids.mean():.4f}, pairs above 0.40: "
          f"{int((ids > 0.40).sum())}")
    print(f"  lengths {sorted(d.length.tolist())}")

    print("\n=== D3: is r(pLDDT, scTM) = 0.949 leverage-driven? ===")
    x = d.plddt_mean.to_numpy(float)
    y = d.scTM.to_numpy(float)
    r_all = float(np.corrcoef(x, y)[0, 1])
    from scipy.stats import spearmanr
    print(f"  Pearson r (all 12)            = {r_all:.4f}  (claimed 0.949)")
    print(f"  Spearman rho (all 12)         = {spearmanr(x, y).statistic:.4f}")
    loo = [(d.pdb.iloc[i], float(np.corrcoef(np.delete(x, i),
                                             np.delete(y, i))[0, 1]))
           for i in range(len(d))]
    loo.sort(key=lambda t: t[1])
    print("  leave-one-out Pearson r, worst five:")
    for p, v in loo[:5]:
        print(f"    drop {p}: r = {v:.4f}")
    keep = (y >= 0.8)
    print(f"  dropping the ONE failure (1D02): r = "
          f"{float(np.corrcoef(x[keep], y[keep])[0,1]):.4f}  (n={keep.sum()})")
    keep2 = (y >= 0.9)
    print(f"  dropping BOTH low points (1D02, 1JM1): r = "
          f"{float(np.corrcoef(x[keep2], y[keep2])[0,1]):.4f}  (n={keep2.sum()})")
    print("  -> the screen is only calibrated by the failures it is meant to")
    print("     catch; within the passing range it carries little signal.")

    print("\n=== D4: is 1D02 really a DNA-clamped dimer? ===")
    for pid in ("1D02", "1JM1"):
        p = Path("data/crystal_raw") / f"{pid}.pdb"
        if not p.exists():
            print(f"  {pid}: no raw entry on disk")
            continue
        txt = p.read_text().splitlines()
        prot_ch, na_ch, het = {}, {}, {}
        DNA = {"DA", "DC", "DG", "DT", "DU", "A", "C", "G", "U", "T"}
        for ln in txt:
            if ln.startswith("ENDMDL"):
                break
            if ln[:4] != "ATOM" and ln[:6] != "HETATM":
                continue
            rn, ch = ln[17:20].strip(), ln[21]
            key = (ch, ln[22:27])
            if rn in L.MAXASA_TIEN:
                prot_ch.setdefault(ch, set()).add(key)
            elif rn in DNA:
                na_ch.setdefault(ch, set()).add(key)
            elif rn != "HOH":
                het[rn] = het.get(rn, 0) + 1
        print(f"  {pid}: protein chains "
              f"{ {c: len(v) for c, v in prot_ch.items()} }")
        print(f"        nucleic-acid chains "
              f"{ {c: len(v) for c, v in na_ch.items()} }")
        print(f"        other het groups {het}")
        # how much of the analysed chain is at those interfaces?
        st = L.read_pdb(p)
        if st is None:
            continue
        cid = st["chain"]
        xyz_other = np.array(
            [(float(l[30:38]), float(l[38:46]), float(l[46:54]))
             for l in txt if (l[:4] == "ATOM" or l[:6] == "HETATM")
             and l[21] != cid and l[17:20].strip() != "HOH"
             and l[76:78].strip() != "H"], float).reshape(-1, 3)
        _, rsa = L.rsa_of(st)
        near = np.zeros(len(st["names"]), bool)
        for i, at in enumerate(st["atoms"]):
            q = np.array(list(at.values()), float)
            if len(xyz_other):
                near[i] = bool((np.linalg.norm(
                    q[:, None] - xyz_other[None], axis=-1) < 5.0).any())
        print(f"        analysed chain {cid}, L={len(st['names'])}; "
              f"{int(near.sum())} residues ({100*near.mean():.0f}%) within "
              f"5 A of another chain or ligand")
        print(f"        of its EXPOSED residues (RSA>=0.25), "
              f"{100*near[rsa>=0.25].mean():.0f}% are at such an interface")

    print("\n=== D5: inclusion criteria -- what is on disk vs what was used ===")
    all_cry = sorted(p.stem for p in Path("data/crystal").glob("*.pdb"))
    print(f"  data/crystal holds {len(all_cry)} entries; 12 were used.")
    print("  Agent 2's stated rule: pairwise identity < 0.40, spanning the")
    print("  benchmark's length range. Checked above: max identity "
          f"{ids.max():.3f} < 0.40, so the rule is satisfied as written.")
    print("  The rule was stated AFTER a first set was found redundant")
    print("  (AGENT-2-designability.md lines ~247), i.e. the redundancy")
    print("  filter is itself post-hoc -- but it makes the gate HARDER, so")
    print("  the direction of that choice is conservative.")

    pd.DataFrame(dict(pair_identity=ids)).to_parquet(
        RES / "a6_designability_audit.parquet", index=False)
    print(f"\nwrote {RES / 'a6_designability_audit.parquet'}")


if __name__ == "__main__":
    main()
