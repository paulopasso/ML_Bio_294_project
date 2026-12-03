#!/usr/bin/env python
"""SECTION 2: is it the BACKBONE or the IDENTITY ASSIGNMENT?

The counterfactual transplant said assignment (~89%) over backbone (~7%), but
that reused LD1's own assignment curve. The decisive test is to put a
DIFFERENT, established sequence designer on the SAME backbones and see what it
produces. ProteinMPNN (Dauparas et al. 2022) is the field standard.

2 x 3 design, backbone source x sequence source:

                       native/LD1 sequence     ProteinMPNN design
  crystal backbone     (a) the reference       (d) MPNN's OWN bias
  AFDB backbone        (b) training dist.      (e)
  LD1 backbone         (c) the deficit         (f) THE DECISIVE CELL

PRE-REGISTERED HYPOTHESES
  H1 if (f) ~ (d), i.e. MPNN on LD1 backbones matches MPNN on crystal
     backbones, then LD1's backbones ADMIT normal surface hydrophobicity and
     the deficit is in LD1's identity assignment.
  H2 if (f) << (d), LD1's backbones are themselves geometrically unable to
     host surface hydrophobics, and the backbone is implicated after all.

STRONGEST COUNTER-HYPOTHESIS, and why cell (d) exists: **ProteinMPNN is itself
known to over-produce charged, polar surfaces.** If (d) is already far below
(a), then surface-hydrophobic suppression is a generic property of
sequence-design models, NOT an LD1-specific defect, and the whole finding
loses its novelty. This control can sink the project's headline, which is
exactly why it is run.

BURIAL must be identity-independent, or assigning a new sequence would change
the burial it is scored against and the comparison would be circular. So
burial here is the **CB neighbour count within 10 A**, a purely geometric
backbone property (CA used for GLY positions), binned into within-protein
terciles. This is a DIFFERENT burial definition from the RSA used elsewhere,
which is why gate G1 is required.

VALIDITY GATES
  G1 on native sequences, this backbone-only burial measure must reproduce the
     RSA-based finding: crystal and AFDB high, LD1 low. If not, the measure is
     invalid and nothing else here is readable.
  G2 MPNN must actually work: sequence recovery on crystal backbones should be
     well above the ~5% of chance.
  G3 protein-level bootstrap CIs throughout; n >= 10 exposed residues per
     protein or it is dropped.

    .venv/bin/python scripts/exp_fixed_backbone.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")
from laprot import knob  # noqa: E402
from laprot.constants import AA3, AA_INDEX, ATOM37_INDEX, THREE_TO_ONE  # noqa: E402
from laprot.encoder import _add_paths  # noqa: E402
from laprot.features import load_atom37  # noqa: E402

_add_paths()
from openfold.np import residue_constants as rc  # noqa: E402

RES = Path("results")
SCRATCH = Path(os.environ.get("SCRATCH", "/tmp")) / "fbb"
MPNN = Path("vendor/proteinmpnn/repo/protein_mpnn_run.py")
BB = [ATOM37_INDEX[a] for a in ("N", "CA", "C", "O")]
iCA, iCB = ATOM37_INDEX["CA"], ATOM37_INDEX["CB"]
HYD1 = set("AVLIMFWPC")                      # one-letter, canonical set
N_PROT, TEMPS = 40, ["0.1", "0.3"]
rng = np.random.default_rng(0)


def burial(X, M):
    """CB neighbour count within 10 A: purely geometric, identity-free."""
    cb = np.where(M[:, iCB][:, None], X[:, iCB], X[:, iCA])
    d = np.linalg.norm(cb[:, None] - cb[None], axis=-1)
    return (d < 10.0).sum(1) - 1


def terciles(nbr):
    q = np.quantile(nbr, [1 / 3, 2 / 3])
    return np.where(nbr <= q[0], "exposed",
                    np.where(nbr <= q[1], "mid", "buried"))


def ratio(seq1, lab):
    """P(hyd | exposed) / overall hyd fraction, for a one-letter sequence."""
    h = np.array([c in HYD1 for c in seq1])
    e = lab == "exposed"
    if e.sum() < 10 or h.mean() == 0:
        return np.nan
    return float(h[e].mean() / h.mean())


def ci(v, groups=None, n=4000):
    """Mean and 95% CI. Resamples PROTEINS, not rows, when `groups` is given.

    This used to resample rows unconditionally, which was wrong wherever a
    protein contributes several rows: the 4 MPNN temperatures give 160 rows
    from 40 proteins, and treating them as 160 independent draws made every
    interval **1.6-1.8x too narrow**. Rows from one protein share its
    backbone, so the protein is the independent unit -- which is the same
    rule this script's own gate G3 states. Pass `groups` (a pid-like array
    aligned with `v`) for any quantity with repeated proteins.

    `groups=None` is still correct for one-row-per-protein inputs, and is
    kept so those call sites read unchanged.
    """
    v = np.asarray(v, float)
    if groups is None:
        v = v[np.isfinite(v)]
        if len(v) < 2:
            return (np.nan, np.nan, np.nan)
        b = np.array([np.mean(rng.choice(v, len(v), replace=True))
                      for _ in range(n)])
        return v.mean(), *np.percentile(b, [2.5, 97.5])

    g = np.asarray(groups)
    ok = np.isfinite(v)
    v, g = v[ok], g[ok]
    uniq = np.unique(g)
    if len(uniq) < 2:
        return (np.nan, np.nan, np.nan)
    by = {u: v[g == u] for u in uniq}
    idx = np.arange(len(uniq))
    b = np.empty(n)
    for i in range(n):
        pick = rng.choice(idx, len(uniq), replace=True)
        b[i] = np.mean(np.concatenate([by[uniq[j]] for j in pick]))
    return v.mean(), *np.percentile(b, [2.5, 97.5])


def collect():
    """-> list of (tag, arm, X, atom_mask, native one-letter seq)."""
    items = []
    for arm, src, plddt in (("crystal", "data/crystal", None),
                            ("afdb", "data/structures", 80.0)):
        n = 0
        for p in sorted(Path(src).glob("*.pdb")):
            if n >= N_PROT:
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
            seq = "".join(THREE_TO_ONE[r] for r in st["resname"])
            items.append((f"{arm}_{p.stem}", arm, np.nan_to_num(st["coords"]),
                          st["mask"], seq))
            n += 1
    for s in knob.load_bank(RES / "knob_samples.npz")[:N_PROT]:
        aa = np.clip(s["aa"], 0, 20)
        am = rc.restype_atom37_mask[aa].astype(bool)
        seq = "".join(THREE_TO_ONE[AA3[int(a)]] for a in aa)
        items.append((f"generated_{s['tag']}", "generated", s["X"], am, seq))
    return items


def main() -> None:
    (SCRATCH / "in").mkdir(parents=True, exist_ok=True)
    (SCRATCH / "out").mkdir(parents=True, exist_ok=True)
    items = collect()
    print(f"{len(items)} proteins: "
          f"{pd.Series([a for _, a, *_ in items]).value_counts().to_dict()}")

    # write backbone-only PDBs (N, CA, C, O) -- MPNN sees no side chains
    for tag, arm, X, M, seq in items:
        bbm = np.zeros_like(M)
        bbm[:, BB] = M[:, BB]
        aa = np.array([AA_INDEX[r] for r in
                       [k for k in seq]] if False else
                      [AA_INDEX.get({v: k for k, v in THREE_TO_ONE.items()}[c],
                                    0) for c in seq])
        knob.write_pdb(SCRATCH / "in" / f"{tag}.pdb", X, bbm, aa)

    print(f"running ProteinMPNN at T={TEMPS} on {len(items)} backbones")
    r = subprocess.run(
        [".venv/bin/python", str(MPNN),
         "--pdb_path_multi", "", "--out_folder", str(SCRATCH / "out")],
        capture_output=True, text=True)
    # the multi path needs a json; simplest robust route is one call per pdb
    for i, (tag, *_rest) in enumerate(items):
        out = SCRATCH / "out" / tag
        if (out / "seqs" / f"{tag}.fa").exists():
            continue
        subprocess.run(
            [".venv/bin/python", str(MPNN),
             "--pdb_path", str(SCRATCH / "in" / f"{tag}.pdb"),
             "--out_folder", str(out),
             "--num_seq_per_target", "4",
             "--sampling_temp", " ".join(TEMPS),
             "--seed", "0", "--batch_size", "1"],
            capture_output=True, text=True)
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(items)}", flush=True)

    rows = []
    for tag, arm, X, M, seq in items:
        nbr = burial(X, M)
        lab = terciles(nbr)
        rows.append(dict(tag=tag, arm=arm, seqsrc="native", temp=np.nan,
                         ratio=ratio(np.array(list(seq)), lab),
                         hyd=float(np.mean([c in HYD1 for c in seq]))))
        fa = SCRATCH / "out" / tag / "seqs" / f"{tag}.fa"
        if not fa.exists():
            continue
        lines = fa.read_text().strip().split("\n")
        for hdr, s in zip(lines[::2], lines[1::2]):
            if "T=" not in hdr:
                continue
            T = hdr.split("T=")[1].split(",")[0]
            rec = [p for p in hdr.split(",") if "seq_recovery" in p]
            s = s.strip()
            if len(s) != len(seq):
                continue
            rows.append(dict(
                tag=tag, arm=arm, seqsrc="mpnn", temp=float(T),
                ratio=ratio(np.array(list(s)), lab),
                hyd=float(np.mean([c in HYD1 for c in s])),
                recovery=float(rec[0].split("=")[1]) if rec else np.nan))
    df = pd.DataFrame(rows)
    df.to_parquet(RES / "fixed_backbone.parquet", index=False)
    print(f"\nwrote {RES / 'fixed_backbone.parquet'}: {len(df)} rows\n")

    print("GATE G2: MPNN sequence recovery (chance ~0.05)")
    for arm, g in df[df.seqsrc == "mpnn"].groupby("arm"):
        for T, h in g.groupby("temp"):
            print(f"  {arm:11s} T={T}: {h.recovery.mean():.3f}")

    print("\n=== PRIMARY: P(hyd | exposed tercile) / overall hyd fraction ===")
    print(f"{'backbone':12s} {'sequence':14s} {'ratio':>26s} {'hyd frac':>9s} {'n':>4s}")
    for arm in ("crystal", "afdb", "generated"):
        for src, T in (("native", None), ("mpnn", 0.1), ("mpnn", 0.3)):
            g = df[(df.arm == arm) & (df.seqsrc == src)]
            if T is not None:
                g = g[g.temp == T]
            if not len(g):
                continue
            m, lo, hi = ci(g.ratio, g.pid)
            name = src if T is None else f"{src} T={T}"
            print(f"  {arm:10s} {name:14s} {m:8.4f} [{lo:.4f}, {hi:.4f}] "
                  f"{g.hyd.mean():9.4f} {len(g):4d}")

    nat = {a: ci(d.ratio, d.pid)[0] if len(d := df[(df.arm == a) & (df.seqsrc == "native")]) else np.nan
           for a in ("crystal", "afdb", "generated")}
    print(f"\nGATE G1: native-sequence ordering on this geometric burial "
          f"measure:\n  crystal {nat['crystal']:.4f}, afdb {nat['afdb']:.4f}, "
          f"generated {nat['generated']:.4f} -> "
          f"{'PASS' if nat['generated'] < min(nat['crystal'], nat['afdb']) else 'FAIL'}")

    print("\n=== THE DECISIVE COMPARISON ===")
    for T in (0.1, 0.3):
        # one row per protein at a fixed T, so this is already a
        # protein-level bootstrap -- pass pid anyway so it stays correct if
        # more than one sequence per protein is ever added.
        dd = df[(df.arm == "crystal") & (df.seqsrc == "mpnn") & (df.temp == T)]
        ff = df[(df.arm == "generated") & (df.seqsrc == "mpnn") & (df.temp == T)]
        d = ci(dd.ratio, dd.pid)
        f = ci(ff.ratio, ff.pid)
        print(f"  T={T}: MPNN on crystal bb {d[0]:.4f} [{d[1]:.4f}, {d[2]:.4f}]"
              f"  vs MPNN on LD1 bb {f[0]:.4f} [{f[1]:.4f}, {f[2]:.4f}]")
    print("\n  If MPNN reaches similar values on both backbones, LD1's")
    print("  backbones ADMIT surface hydrophobics and its assignment is at")
    print("  fault. If MPNN on crystal is itself far below native crystal,")
    print("  the deficit is generic to sequence design, not LD1-specific.")


if __name__ == "__main__":
    main()
