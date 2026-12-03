#!/usr/bin/env python
"""Near-duplicate collapse applied to the REFOLDED joint successes.

Brief 10 section 7: "Recompute duplicate-adjusted joint yields on refolded
structures." Amendment 61 reported that every real arm had collapse = 1.0 --
but that was measured on the DESIGN-side table, so "no correction expected"
was an expectation, not a measurement. This measures it.

The collapse rule is the project's frozen one (a7_metric.collapse): two
designs merge if sequence identity > 0.9 AND TM-score > 0.9. Both are
required, so distinct folds with similar sequences, and similar folds with
distinct sequences, both survive as separate designs.

Structures come from the ESMFold predictions actually scored
(results/a2_pred_<arm>.npz, atom37 Angstrom, CA = slot 1), so this collapses
the structures the success counts were computed on, not their inputs.
TM-score is computed with tmtools (Zhang & Skolnick TM-align), NOT foldseek
alntmscore, which this project banned.

Collapse is applied WITHIN each (arm, seed): duplicates across seeds are a
different question (reproducibility, not inflation) and merging them would
silently reduce n.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path("results")
THR, ID_CUT, TM_CUT = 28.0, 0.9, 0.9
SEEDS = [0, 1, 2]
AA = "ACDEFGHIKLMNPQRSTVWY"


def load_joint():
    sys.path.insert(0, "scripts")
    import importlib.util
    spec = importlib.util.spec_from_file_location("b4j", "scripts/coord_b4_joint.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    j = m.load()
    return j[j.mpnn_i <= 0].copy()


def preds(arm):
    p = RES / f"a2_pred_{arm.replace('.', '_')}.npz"
    return dict(np.load(p, allow_pickle=True)) if p.exists() else {}


def seqs_table():
    return pd.read_parquet(RES / "a2_mpnn_seqs.parquet")


def main():
    from tmtools import tm_align
    j = load_joint()
    mp = seqs_table()
    rows = []
    for arm, g in j.groupby("arm"):
        z = preds(arm)
        if not z:
            rows.append(dict(arm=arm, note="no prediction npz", n_succ=np.nan))
            continue
        for seed, gs in g.groupby("seed"):
            succ = gs[(gs.usable == 1) & (gs.apolar_pr >= THR)]
            if len(succ) == 0:
                rows.append(dict(arm=arm, seed=seed, n_succ=0, n_unique=0,
                                 collapse=np.nan))
                continue
            items = []
            for _, r in succ.iterrows():
                mi = int(r.mpnn_i)
                tag = (f"s{seed}_{int(r.idx):02d}_m{mi}" if mi >= 0
                       else f"s{seed}_{int(r.idx):02d}")
                ca = z.get(f"{tag}|atom37")
                msk = z.get(f"{tag}|mask")
                if ca is None:
                    continue
                ca1 = ca[:, 1, :].astype(np.float64)
                if mi >= 0:
                    q = mp[(mp.arm == arm) & (mp.seed == seed)
                           & (mp["index"] == int(r.idx)) & (mp.mpnn_i == mi)]
                    sq = str(q.iloc[0].seq) if len(q) else None
                else:
                    sq = None
                items.append((tag, ca1, sq))
            n = len(items)
            # union-find over the collapse relation
            parent = list(range(n))

            def find(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                return a

            tms = {}
            for a, b in itertools.combinations(range(n), 2):
                ta, xa, sa = items[a]
                tb, xb, sb = items[b]
                L = min(len(xa), len(xb))
                try:
                    res = tm_align(xa[:L], xb[:L], "A" * L, "A" * L)
                    tm = max(res.tm_norm_chain1, res.tm_norm_chain2)
                except Exception:
                    tm = np.nan
                if sa is not None and sb is not None and len(sa) == len(sb):
                    ident = float(np.mean([x == y for x, y in zip(sa, sb)]))
                else:
                    ident = np.nan
                # frozen rule: BOTH must exceed. A missing identity cannot
                # satisfy it, so the pair is kept distinct -- conservative in
                # the direction of NOT deflating the success count.
                tms[(a, b)] = tm
                if np.isfinite(tm) and tm > TM_CUT and np.isfinite(ident) \
                        and ident > ID_CUT:
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[ra] = rb
            uniq = len({find(i) for i in range(n)})

            # ---- TM-ONLY collapse, because the frozen rule can be VACUOUS.
            # The frozen rule needs identity AND TM. For own-sequence arms
            # (B0, highnoise, rep_hyd6) no MPNN sequence row exists, identity
            # comes out NaN, and the conjunction can therefore NEVER fire --
            # so "collapse = 1.0" for those arms would be an artifact of a
            # missing column, not a measurement. Those are precisely the arms
            # with the most successes. TM-only applies to every arm
            # identically and is strictly more aggressive, so if it also
            # returns 1.0 the no-duplicates claim is real.
            parent2 = list(range(n))

            def find2(a):
                while parent2[a] != a:
                    parent2[a] = parent2[parent2[a]]
                    a = parent2[a]
                return a

            for a, b in itertools.combinations(range(n), 2):
                if np.isfinite(tms[(a, b)]) and tms[(a, b)] > TM_CUT:
                    ra, rb = find2(a), find2(b)
                    if ra != rb:
                        parent2[ra] = rb
            uniq_tm = len({find2(i) for i in range(n)})
            mx = max([v for v in tms.values() if np.isfinite(v)], default=np.nan)

            rows.append(dict(arm=arm, seed=seed, n_succ=n, n_unique=uniq,
                             collapse=uniq / n if n else np.nan,
                             n_unique_tmonly=uniq_tm,
                             collapse_tmonly=uniq_tm / n if n else np.nan,
                             max_pair_tm=mx,
                             ident_available=bool(any(
                                 s is not None for _, _, s in items))))
    d = pd.DataFrame(rows)
    d.to_parquet(RES / "coord_dup_refold.parquet", index=False)
    print("NEAR-DUPLICATE COLLAPSE ON REFOLDED JOINT SUCCESSES")
    print(f"rule: seq identity > {ID_CUT} AND TM > {TM_CUT}, within (arm, seed)\n")
    print(d.to_string(index=False))
    tot = d.groupby("arm")[["n_succ", "n_unique", "n_unique_tmonly"]].sum()
    tot["collapse"] = tot.n_unique / tot.n_succ.replace(0, np.nan)
    tot["collapse_tmonly"] = tot.n_unique_tmonly / tot.n_succ.replace(0, np.nan)
    print("\nper-arm totals over seeds 0-2:")
    print(tot.to_string())
    print("\nwrote results/coord_dup_refold.parquet")


if __name__ == "__main__":
    main()
