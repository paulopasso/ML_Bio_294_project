#!/usr/bin/env python
"""AGENT 6: the combination arm's patch gain is alanine, not hydrophobicity.

The identity-free patch metric (`a5_b4.py:205`) selects residues with
HYD9 = {ALA VAL LEU ILE MET PHE TRP PRO CYS}. ALA is in that set, and
ProteinMPNN at T=0.1 over-assigns ALA -- more so on the high-noise backbones
it finds hard to design. So a method that adds alanine moves the metric
without moving the physical property the metric stands in for.

This script recomputes the largest exposed patch under HYD9 and under the
strict HYD6 = {VAL LEU ILE MET PHE TRP}, on identical backbones, with an
identical burial definition and identical linkage -- the only thing that
changes is whether ALA, PRO and CYS count as hydrophobic. It also reports the
natural composition, so "above natural" is measured and not an impression.

    .venv/bin/python scripts/a6_comb_hyd6.py
"""
import sys, collections
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, 'scripts'); sys.path.insert(0, '.')
import a6_lib as L
from scipy import stats
sys.argv = ['x']
import importlib.util
spec = importlib.util.spec_from_file_location('atk', 'scripts/a6_comb_attack.py')
atk = importlib.util.module_from_spec(spec); spec.loader.exec_module(atk)

RES = Path('results')
sq = pd.read_parquet(RES/'a2_mpnn_seqs.parquet')
nat = pd.read_parquet(RES/'a6_u3_natural.parquet')
bank = atk.bank_backbones()
cut = 17

# natural composition
rows = {}
for arm, src in (('crystal','data/crystal'),('afdb','data/structures')):
    c = collections.Counter()
    for t in nat[nat.arm==arm].tag:
        st = L.read_pdb(Path(src)/f'{t}.pdb')
        if st is None: continue
        c.update(L.THREE.get(n,'X') for n in st['names'])
    n = sum(c.values()); rows[arm] = {k:v/n for k,v in c.items()}
print('frac       ' + ' '.join(f'{a:>5s}' for a in 'AVLIMFWPCG'))
for k,v in rows.items():
    print(f'{k:10s} ' + ' '.join(f'{v.get(a,0):.3f}' for a in 'AVLIMFWPCG')
          + f'   HYD9 {sum(v.get(a,0) for a in set("AVLIMFWPC")):.3f}'
          + f'  HYD6 {sum(v.get(a,0) for a in set("VLIMFW")):.3f}')

# --- patch metric under HYD9 vs HYD6 ---
print('\n--- largest exposed patch: HYD9 (Agent 5 set) vs HYD6 (strict) ---')
out = []
ARMS = {'comb': ('mpnn_highnoise','noise_global_1.0'), 'b4': ('B4_mpnn','baseline')}
for arm,(a2arm,pref) in ARMS.items():
    g = sq[(sq.arm==a2arm) & (sq.mpnn_i.isin([0,1]))]
    for _, r in g.iterrows():
        tag = (f"{pref}_{int(r['index'])}" if r['seed']==0
               else f"{pref}_s{int(r['seed'])}_{int(r['index'])}")
        X = bank[tag]['X']; nb, adj = atk.prep(X); exp = nb <= cut
        for lab, seq in (('mpnn', r['seq']), ('ld1', r['native_seq'])):
            if lab=='ld1' and r['mpnn_i']!=0: continue
            h9 = np.array([c in set('AVLIMFWPC') for c in seq])
            h6 = np.array([c in set('VLIMFW') for c in seq])
            out.append(dict(arm=arm, lab=lab, tag=tag, mpnn_i=int(r['mpnn_i']),
                            p9=atk.largest(adj, h9 & exp),
                            p6=atk.largest(adj, h6 & exp)))
for ref, src in (('crystal','data/crystal'),('afdb','data/structures')):
    for t in nat[nat.arm==ref].tag:
        st = L.read_pdb(Path(src)/f'{t}.pdb')
        if st is None: continue
        Xb = np.stack([[st['atoms'][i].get(a,[np.nan]*3) for a in ('N','CA','C')]
                       for i in range(len(st['atoms']))])
        keep = np.isfinite(Xb).all(axis=(1,2))
        if keep.sum() < 40: continue
        nb, adj = atk.prep(Xb[keep]); exp = nb <= cut
        nm = np.array(st['names'])[keep]
        out.append(dict(arm=ref, lab='native', tag=t, mpnn_i=-1,
                        p9=atk.largest(adj, np.isin(nm, list(L.HYD9)) & exp),
                        p6=atk.largest(adj, np.isin(nm, list(L.HYD6)) & exp)))
P = pd.DataFrame(out)
P.to_parquet(RES/'a6_comb_hyd6.parquet', index=False)
print(f"{'arm/label':15s} {'n':>3s} {'HYD9':>7s} {'HYD6':>7s}")
for k,g in P.groupby(['arm','lab']):
    print(f"  {k[0]+'/'+k[1]:13s} {len(g):3d} {g.p9.mean():7.3f} {g.p6.mean():7.3f}")
c=P[(P.arm=='comb')&(P.lab=='mpnn')]; b=P[(P.arm=='b4')&(P.lab=='mpnn')]
cl=P[(P.arm=='comb')&(P.lab=='ld1')]; bl=P[(P.arm=='b4')&(P.lab=='ld1')]
print(f"\n  comb-b4 gain  HYD9 {c.p9.mean()-b.p9.mean():+.3f}   HYD6 {c.p6.mean()-b.p6.mean():+.3f}")
print(f"  MPNN over its own parent, comb: HYD9 {c.p9.mean()-cl.p9.mean():+.3f}  HYD6 {c.p6.mean()-cl.p6.mean():+.3f}")
print(f"  MPNN over its own parent, b4  : HYD9 {b.p9.mean()-bl.p9.mean():+.3f}  HYD6 {b.p6.mean()-bl.p6.mean():+.3f}")
cr=P[P.arm=='crystal']
for nm,g in (('comb',c),('b4',b)):
    print(f"  {nm} gap closed vs crystal:  HYD9 {100*(g.p9.mean()-bl.p9.mean())/(cr.p9.mean()-bl.p9.mean()):.1f}%"
          f"   HYD6 {100*(g.p6.mean()-bl.p6.mean())/(cr.p6.mean()-bl.p6.mean()):.1f}%")
# per-backbone k=6 test under HYD6
for col in ('p9','p6'):
    cc = np.array([g[col].max() for _,g in c.groupby('tag')]) >= 6
    bb = np.array([g[col].max() for _,g in b.groupby('tag')]) >= 6
    orr,p = stats.fisher_exact([[int(cc.sum()),int((~cc).sum())],[int(bb.sum()),int((~bb).sum())]])
    print(f"  k=6 best-of-2 {col}: comb {int(cc.sum())}/30 vs b4 {int(bb.sum())}/30  p={p:.4f}")
