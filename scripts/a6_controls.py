#!/usr/bin/env python
"""AGENT 6 / controls C1-C7 with directions pre-stated in AGENT-6-audit.md.

Exits non-zero if any gate fails: nothing downstream is readable until these
pass, because the thing being tested here is MY reimplementation.

    .venv/bin/python scripts/a6_controls.py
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
fails, rows = [], []


def note(name, ok, detail):
    rows.append(dict(control=name, passed=bool(ok), detail=detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    if not ok:
        fails.append(name)


def nat_structs(src, n, plddt_min=None):
    out = []
    for p in sorted(Path(src).glob("*.pdb")):
        if len(out) >= n:
            break
        st = L.read_pdb(p)
        if st is None or not 40 <= len(st["names"]) <= 320:
            continue
        if plddt_min is not None:
            b = [float(l[60:66]) for l in p.read_text().splitlines()
                 if l.startswith("ATOM") and l[12:16].strip() == "CA"]
            if not b or np.mean(b) < plddt_min:
                continue
        st["tag"] = p.stem
        out.append(st)
    return out


def main() -> None:
    print("=== C0: data tables diffed against independent sources ===")
    from laprot.constants import MAX_ASA, AA3
    d = {k: (MAX_ASA[k], L.MAXASA_TIEN[k]) for k in L.MAXASA_TIEN
         if MAX_ASA[k] != L.MAXASA_TIEN[k]}
    note("C0a MAX_ASA vs Tien 2013 (hand-typed)", not d,
         f"{len(L.MAXASA_TIEN)}/20 identical" if not d else f"differ: {d}")
    L._add = None
    from laprot.encoder import _add_paths
    _add_paths()
    from openfold.np import residue_constants as rc
    of = [rc.restype_1to3[c] for c in rc.restypes]
    note("C0b aatype ordering", of == L.AATYPE_ORDER,
         f"openfold {of[:4]}... == mine {L.AATYPE_ORDER[:4]}...")
    note("C0c laprot AA3 agrees with openfold ordering",
         list(AA3[:20]) == of, f"AA3[:4]={list(AA3[:4])}")

    print("\n=== C4: patch clustering on hand-computed synthetic cases ===")
    cases = [
        ("3 collinear, 5 A apart", np.array([[0, 0, 0], [5, 0, 0], [10, 0, 0]],
                                            float), [3]),
        ("two pairs 40 A apart", np.array([[0, 0, 0], [4, 0, 0], [40, 0, 0],
                                           [44, 0, 0]], float), [2, 2]),
        ("four points 9 A apart", np.array([[0, 0, 0], [9, 0, 0], [18, 0, 0],
                                            [27, 0, 0]], float), [1, 1, 1, 1]),
        ("chain at EXACTLY 8.0 A (inclusive)",
         np.array([[0, 0, 0], [8, 0, 0], [16, 0, 0]], float), [3]),
        ("chain at 8.01 A (exclusive)",
         np.array([[0, 0, 0], [8.01, 0, 0], [16.02, 0, 0]], float), [1, 1, 1]),
        ("single point", np.array([[0, 0, 0]], float), [1]),
        ("empty selection", np.zeros((0, 3)), []),
    ]
    for nm, pts, want in cases:
        got = L.patch_sizes(pts, np.ones(len(pts), bool))
        note(f"C4 {nm}", got == want, f"want {want} got {got}")

    print("\n=== loading structures ===")
    cry = nat_structs("data/crystal", 40)
    print(f"  {len(cry)} crystal structures parsed by my own reader")

    print("\n=== C7: my Biopython SASA vs the project's mdtraj SASA ===")
    import mdtraj as md
    import tempfile
    from laprot import knob
    from laprot.features import load_atom37
    rel = []
    for st in cry[:12]:
        p = Path("data/crystal") / f"{st['tag']}.pdb"
        mine = L.sasa_biopython(st)
        pr = md.load(str(p))
        pr = pr.atom_slice(pr.topology.select("protein"))
        theirs = md.shrake_rupley(pr, mode="residue")[0] * 100.0
        if len(theirs) != len(mine):
            continue
        ok = mine > 5.0
        rel.append(float(np.abs(mine[ok] - theirs[ok]).sum() / theirs[ok].sum()))
    mre = float(np.mean(rel))
    note("C7 SASA cross-implementation agreement", mre < 0.05,
         f"mean relative deviation {mre:.4f} over {len(rel)} structures")

    print("\n=== C5: buried residues must be more hydrophobic (known sign) ===")
    rsa_cache = {st["tag"]: L.rsa_of(st)[1] for st in cry}
    pb, pe = [], []
    for st in cry:
        rsa = rsa_cache[st["tag"]]
        h = np.isin(st["names"], list(L.HYD9))
        b, e = rsa < 0.25, rsa >= 0.25
        if b.sum() >= 5 and e.sum() >= 5:
            pb.append(h[b].mean()); pe.append(h[e].mean())
    note("C5 P(hyd|buried) > P(hyd|exposed)", np.mean(pb) > np.mean(pe) + 0.15,
         f"buried {np.mean(pb):.4f} vs exposed {np.mean(pe):.4f} "
         f"({len(pb)} proteins)")

    print("\n=== C1: inflating a structure 1.5x must raise exposure ===")
    before, after = [], []
    for st in cry[:15]:
        r0 = rsa_cache[st["tag"]]
        cen = np.mean([v for at in st["atoms"] for v in at.values()], axis=0)
        st2 = dict(st, atoms=[{k: tuple(cen + 1.5 * (np.array(v) - cen))
                               for k, v in at.items()} for at in st["atoms"]])
        _, r1 = L.rsa_of(st2)
        h = np.isin(st["names"], list(L.HYD9))
        before.append((h & (r0 >= 0.25)).sum() / max(h.sum(), 1))
        after.append((h & (r1 >= 0.25)).sum() / max(h.sum(), 1))
    note("C1 exposed-hydrophobic fraction rises on 1.5x inflation",
         np.mean(after) > np.mean(before) + 0.3,
         f"{np.mean(before):.3f} -> {np.mean(after):.3f}")

    print("\n=== C2: shuffling the sequence must collapse the burial OR ===")
    rg = np.random.default_rng(0)

    def pooled_or(sts, perm=False):
        a = b = c = d = 0
        for st in sts:
            rsa = rsa_cache[st["tag"]]
            nm = st["names"]
            if perm:
                nm = rg.permutation(nm)
            h = np.isin(nm, list(L.HYD9))
            bur = rsa < 0.25
            a += int((h & bur).sum()); b += int((~h & bur).sum())
            c += int((h & ~bur).sum()); d += int((~h & ~bur).sum())
        return (a * d) / max(b * c, 1)
    real = pooled_or(cry[:20])
    shuf = np.mean([pooled_or(cry[:20], perm=True) for _ in range(3)])
    note("C2 sequence shuffle collapses burial OR toward 1",
         real > 3.0 and abs(shuf - 1.0) < 0.25,
         f"real OR {real:.3f} -> shuffled {shuf:.3f}")

    print("\n=== C3: patch shuffle must reduce the largest patch ===")
    dd = []
    for st in cry[:25]:
        rsa = rsa_cache[st["tag"]]
        cb = L.cb_points(st)
        h = np.isin(st["names"], list(L.HYD9))
        sel = h & (rsa >= 0.25)
        ps = L.patch_sizes(cb, sel)
        expo = np.flatnonzero(rsa >= 0.25)
        if sel.sum() == 0 or len(expo) == 0:
            continue
        sh = []
        for _ in range(10):
            pick = rg.choice(expo, min(int(sel.sum()), len(expo)),
                             replace=False)
            s2 = np.zeros(len(h), bool); s2[pick] = True
            q = L.patch_sizes(cb, s2)
            sh.append(q[0] if q else 0)
        dd.append((ps[0] if ps else 0) - float(np.mean(sh)))
    m, lo, hi = L.boot_mean(dd)
    note("C3 real largest patch beats count-matched shuffle", lo > 0,
         f"real - shuffled = {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    print("\n=== C6: random 9-of-20 'hydrophobic' relabel collapses surf_ratio ===")
    from laprot import knob as _k
    gen = [L.from_atom37(s["X"], s["aa"])
           for s in _k.load_bank(RES / "knob_samples.npz")[:40]]
    # RSA computed ONCE per structure, then relabelled: the relabel must not
    # change geometry, and recomputing would only waste time.
    cache = {}
    cache["gen"] = [(st["names"], L.rsa_of(st)[1]) for st in gen]
    cache["cry"] = [(st["names"], rsa_cache[st["tag"]]) for st in cry]

    def sr(key, hset):
        v = []
        for names, rsa in cache[key]:
            h = np.isin(names, list(hset))
            e = rsa > 0.5
            if e.sum() >= 10 and h.mean() > 0:
                v.append(h[e].mean() / h.mean())
        return float(np.mean(v)) if v else float("nan")
    true_gen, true_cry = sr("gen", L.HYD9), sr("cry", L.HYD9)
    rnd_gen, rnd_cry = [], []
    for k in range(8):
        hs = set(np.random.default_rng(k).choice(L.AA3_ORDER, 9, replace=False))
        rnd_gen.append(sr("gen", hs)); rnd_cry.append(sr("cry", hs))
    note("C6 random relabel pushes generated surf_ratio toward 1",
         abs(np.mean(rnd_gen) - 1.0) < abs(true_gen - 1.0),
         f"generated true {true_gen:.3f} vs random-set {np.mean(rnd_gen):.3f} "
         f"(sd {np.std(rnd_gen):.3f});  crystal true {true_cry:.3f} vs "
         f"random {np.mean(rnd_cry):.3f}")

    pd.DataFrame(rows).to_parquet(RES / "a6_controls.parquet", index=False)
    print(f"\nwrote {RES / 'a6_controls.parquet'}")
    if fails:
        print(f"\n*** {len(fails)} CONTROL(S) FAILED: {fails} ***")
        sys.exit(1)
    print("\nAll controls pass. Downstream verdicts are readable.")


if __name__ == "__main__":
    main()
