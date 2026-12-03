#!/usr/bin/env python
"""Agent 7 -- the CORRECTED adversary table, after Agent 2's objection.

Agent 2 is right and this script implements the correction. The synthetic
adversaries inherited their parent's measured scTM/pLDDT. That is defensible
for the arms that change COORDINATES ONLY -- ESMFold reads the sequence, so
its prediction is bit-identical to the parent's -- and indefensible for the
four arms that change the SEQUENCE: `scram_rand` (a verified
composition-preserving permutation), `scram_adv`, `agg_F` (48% PHE) and
`agg_L` (62% LEU). A 62%-leucine chain does not inherit its parent's fold.

TWO CORRECTIONS, OPPOSITE IN DIRECTION.

(1) THE SEQUENCE ADVERSARIES LOSE THEIR INHERITED QUALITY ALTOGETHER. Their
    t_Q becomes undefined, they are scored on the 4-term JQD_noQ, and they are
    reported as quality-UNMEASURED pending Agent 2's refold. They were already
    rejected by t_V and t_P without any help from t_Q, so the conclusion does
    not move -- but the recorded reason for rejecting them must be the one
    that actually did the work.

(2) THE CHAIN-SPLIT ADVERSARY'S scTM CAN BE CAPPED WITHOUT ESMFOLD, RIGOROUSLY,
    AND THIS CORRECTS MY OWN HEADLINE.
    TM-score is a sum of 1/(1 + (d_i/d0)^2) over residue pairs under a single
    rigid superposition, with d0 = 1.24*(L-15)^(1/3) - 1.8 (4.20 A at L=128).
    A chain split by D Angstrom places the two halves at a relative offset no
    rigid superposition can absorb: align one half and every residue of the
    other sits at >= D. So for ANY predicted structure P whatsoever,

        TM(P, X_split) <= f + (1-f) / (1 + (D/d0)^2)

    where f is the larger half's fraction. This is a property of the SPLIT
    STRUCTURE, not of the prediction, so it needs no refold and no inheritance.
    Measured TM(parent, split) agrees closely with the cap.

    The cap is below U1's 0.80 for every split distance tested, INCLUDING
    D = 5 A. So the frozen criterion DOES reject the chain-split adversary --
    and it rejects it on U1 alone, since U3, U4 and U5 passed it at 0.533,
    above deposited crystals' 0.500.

    My earlier report's "split20 beats every real arm on the frozen criterion"
    was an artifact of my own inheritance and is WITHDRAWN. What survives is
    sharper and is the same lesson by a second route: U3/U4/U5 give ZERO
    protection against decompaction, and the conjunction holds only because of
    the folding clause. That matches Agent 2's independent finding that U1 is
    load-bearing while U2 is nearly redundant and is the composition-gameable
    one.

Usage:
    a7_corrected.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
RES = HERE.parent / "results"

import a7_metric as M                                        # noqa: E402

SEQ_CHANGED = ("scram_rand", "scram_adv", "agg_L", "agg_F", "natscram")
SPLIT_D = {"split5": 5.0, "split10": 10.0, "split20": 20.0, "split40": 40.0}
CUT = 64


def d0(L):
    return 1.24 * (L - 15) ** (1 / 3) - 1.8


def tm_cap(L, D, cut=CUT):
    """Structural ceiling on TM(anything, split structure)."""
    f = max(cut, L - cut) / L
    return f + (1 - f) / (1 + (D / d0(L)) ** 2)


def main():
    sc = pd.read_parquet(RES / "a7_scores.parquet")
    F = M.load_frozen()
    d = sc.copy()

    print("=== (2) THE RIGOROUS TM CEILING ON THE CHAIN-SPLIT ADVERSARY ===")
    print(f"  L = 128, d0 = {d0(128):.3f} A, split at residue {CUT} "
          f"(halves 64/64, f = 0.500)")
    meas = pd.read_parquet(RES / "a7_split_tm.parquet").groupby("d").tm.mean()
    print(f"  {'arm':9s} {'D':>5s}  {'TM ceiling':>11s}  "
          f"{'measured TM(parent,split)':>26s}  {'U1 (>=0.80)':>12s}")
    caps = {}
    for arm, D in SPLIT_D.items():
        cap = tm_cap(128, D)
        caps[arm] = cap
        print(f"  {arm:9s} {D:5.0f}  {cap:11.3f}  {meas.get(D, np.nan):26.3f}"
              f"  {'REJECTED' if cap < 0.80 else 'passes':>12s}")
    print("  Every split distance is capped below U1's 0.80, including 5 A.")
    print("  So U1 rejects the decompaction adversary outright, with no "
          "refold needed.")

    # apply both corrections
    d["quality_status"] = "measured"
    for arm in SEQ_CHANGED:
        m = d.group == arm
        d.loc[m, ["scTM_indexed", "plddt_mean"]] = np.nan
        d.loc[m, "quality_status"] = "UNMEASURED (awaiting Agent 2 refold)"
    for arm, cap in caps.items():
        m = d.group == arm
        d.loc[m, "scTM_indexed"] = cap
        d.loc[m, "quality_status"] = "structural ceiling (no refold needed)"

    d = M.per_protein(d, F)
    d = M.usable_flags(d, F)
    d["JQD_used"] = np.where(d.scTM_indexed.notna(), d.JQD, d.JQD_noQ)
    d.to_parquet(RES / "a7_scores_corrected.parquet", index=False)

    g = d.groupby("group").agg(
        kind=("kind", "first"), n=("protein", "size"),
        quality=("quality_status", "first"),
        JUY=("usable", "mean"), U1=("U1", "mean"),
        U345=(("U3"), lambda s: np.nan), JQD=("JQD_used", "mean"),
        JQD_noQ=("JQD_noQ", "mean"),
        t_Q=("t_Q", "mean"), t_V=("t_V", "mean"), t_D=("t_D", "mean"),
        t_A=("t_A", "mean"), t_P=("t_P", "mean"))
    g["U345"] = d.groupby("group").apply(
        lambda s: float((s.U3 & s.U4 & s.U5).mean()), include_groups=False)
    pd.set_option("display.width", 250)
    print("\n=== (1)+(2) THE CORRECTED TABLE "
          "(JQD_noQ is the 4-term score, comparable across every row) ===")
    print(g.sort_values("JQD_noQ", ascending=False).to_string(
        float_format=lambda v: f"{v:.3f}"))

    print("\n=== WHICH CLAUSE DOES THE WORK AGAINST EACH ADVERSARY? ===")
    print(f"  {'adversary':18s} {'U1':>6s} {'U2':>6s} {'U3':>6s} {'U4':>6s} "
          f"{'U5':>6s}   the clause that rejects it")
    for arm in ("split5", "split10", "split20", "split40", "agg_L", "agg_F",
                "scram_adv", "scram_rand", "natscram", "dup0", "dup2",
                "a4_proj_at", "a4_proj_at_late"):
        s = d[d.group == arm]
        if s.empty:
            continue
        r = {k: float(s[k].mean()) for k in ("U1", "U2", "U3", "U4", "U5")}
        zero = [k for k, v in r.items() if v == 0.0]
        who = ",".join(zero) if zero else "NONE -- passes every clause"
        print(f"  {arm:18s} " + " ".join(f"{r[k]:6.2f}" for k in
                                         ("U1", "U2", "U3", "U4", "U5"))
              + f"   {who}")

    print("\n=== THE WEAKNESS, ON A COMPARABLE BASIS (4-term JQD_noQ) ===")
    for a, b in (("a4_proj_at_late", "b0"), ("comb_i0", "b4_i0"),
                 ("scram_rand", "crystal"), ("dup0", "b0")):
        va = g.loc[a, "JQD_noQ"] if a in g.index else np.nan
        vb = g.loc[b, "JQD_noQ"] if b in g.index else np.nan
        print(f"  {a:18s} {va:.3f}   vs  {b:12s} {vb:.3f}   "
              f"{'separated' if abs(va - vb) > 0.1 else 'NOT SEPARATED'}")
    return g


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
def population(verbose=True):
    """Population aggregates + compute-normalised yield (M4), corrected table.

    Every denominator is a GENERATION ATTEMPT, per the protocol and per the
    coordinator's instruction that a design failing the geometry gate is a
    failure and not an exclusion from the sample. Nothing is conditioned away.
    """
    d = pd.read_parquet(RES / "a7_scores_corrected.parquet")
    ca, seq = M._structures_and_seqs()
    _as = pd.read_parquet(RES / "a7_adv_seqs.parquet")
    advseq = {(str(r.arm), int(r.seed), int(r["index"])): str(r.seq)
              for _, r in _as.iterrows()}
    import re
    pr = re.compile(r"_s(\d+)_(\d+)$")

    # measured wall clock per usable design. LD1 generation 42.3 s/sample
    # (Agent 4's hinoise), ProteinMPNN ~0.3 s, FASPR 0.068 s (Agent 5), and
    # the ESMFold refold measured per arm by Agent 2. Duplicate padding is
    # ~0 s/sample, which is the whole point of M4's failure.
    SEC = {"b0": 42.3 + 33.3, "high": 42.3 + 33.9,
           "b4_i0": 42.3 + 0.3 + 0.068 + 33.4,
           "b4_i1": 42.3 + 0.3 + 0.068 + 33.4,
           "comb_i0": 42.3 + 0.3 + 0.068 + 26.4,
           "comb_i1": 42.3 + 0.3 + 0.068 + 26.4,
           "dup0": 0.001, "dup0.05": 0.001, "dup2": 0.001,
           "split20": 0.001, "scram_rand": 0.068, "agg_L": 0.068}

    rows = []
    for g, s in d.groupby("group"):
        s = s.reset_index(drop=True)
        keys = []
        for p in s.protein.astype(str):
            m = pr.search(p)
            keys.append((g, int(m.group(1)), int(m.group(2))) if m else None)
        tm = idt = None
        if all(keys) and all(k in ca for k in keys):
            tm = M.pairwise_tm([ca[k] for k in keys])
            idt = M.pairwise_identity([advseq.get(k, seq[k]) for k in keys])
        agg = M.aggregate(s, tm=tm, ident=idt, score_col="JQD_used")
        sec = SEC.get(g)
        rows.append(dict(
            arm=g, kind=s.kind.iloc[0], n=agg["n"],
            n_distinct=agg["n_distinct"], collapse=agg["collapse_ratio"],
            JQD_mean=agg["mean_score"], JQD_POP=agg["pop"],
            JUY=float(s.usable.mean()),
            usable_per_100=100.0 * float(s.usable.mean()),
            M4_usable_per_hour=(3600.0 * float(s.usable.sum())
                                / (sec * agg["n"]) if sec else np.nan),
            M4_jqdpop_per_hour=(3600.0 * agg["pop"] / sec if sec else np.nan),
            sec_per_attempt=sec))
    out = pd.DataFrame(rows).sort_values("JQD_POP", ascending=False)
    out.to_parquet(RES / "a7_population.parquet", index=False)
    if verbose:
        pd.set_option("display.width", 250)
        print("\n=== POPULATION AGGREGATES (the frozen form) + "
              "COMPUTE-NORMALISED YIELD ===")
        print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print("\n  M4 (usable per hour) is reported because the protocol "
              "requires it, NOT as a\n  ranking metric: duplicate padding and "
              "post-hoc coordinate edits cost ~0 s, so\n  any per-hour "
              "quantity is unbounded for an adversary that copies an existing\n"
              "  design. The column exists to be read beside a yield, never "
              "instead of one.")
    return out
