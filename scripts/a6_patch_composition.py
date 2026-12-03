#!/usr/bin/env python
"""AGENT 6: what the largest exposed patch is actually MADE OF.

Amendment 23 refutes the weak-residue objection partly on the ground that
"the combination's hydrophobic fraction is higher rather than lower, so the
patch is not being filled with weak residues". That fraction is HYD9, which
contains ALA -- the residue under suspicion -- so the argument cannot settle
the question. This script opens the largest patch and counts its residues.

    .venv/bin/python scripts/a6_patch_composition.py
"""
import sys, collections, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0,'scripts'); sys.path.insert(0,'.')
import a6_lib as L
from scipy import stats
spec=importlib.util.spec_from_file_location('atk','scripts/a6_comb_attack.py')
atk=importlib.util.module_from_spec(spec); spec.loader.exec_module(atk)
from scipy.sparse.csgraph import connected_components
RES=Path('results'); cut=17
H9=set('AVLIMFWPC')
def biggest(adj,sel):
    i=np.flatnonzero(sel)
    if not len(i): return np.array([],int)
    n,lab=connected_components(adj[i][:,i],directed=False)
    return i[lab==np.bincount(lab).argmax()]
sq=pd.read_parquet(RES/'a2_mpnn_seqs.parquet'); nat=pd.read_parquet(RES/'a6_u3_natural.parquet')
bank=atk.bank_backbones(); rows=[]
for arm,(a2arm,pref) in {'comb':('mpnn_highnoise','noise_global_1.0'),'b4':('B4_mpnn','baseline')}.items():
    for _,r in sq[(sq.arm==a2arm)&(sq.mpnn_i.isin([0,1]))].iterrows():
        tag=(f"{pref}_{int(r['index'])}" if r['seed']==0 else f"{pref}_s{int(r['seed'])}_{int(r['index'])}")
        nb,adj=atk.prep(bank[tag]['X']); exp=nb<=cut
        for lab,seq in (('mpnn',r['seq']),('ld1',r['native_seq'])):
            if lab=='ld1' and r['mpnn_i']!=0: continue
            s=np.array(list(seq)); h=np.isin(s,list(H9))
            idx=biggest(adj,h&exp)
            if not len(idx): continue
            res=s[idx]
            rows.append(dict(arm=arm,lab=lab,size=len(idx),
                ala=float((res=='A').mean()),
                weak=float(np.isin(res,list('APCG')).mean()),
                strong=float(np.isin(res,list('VLIMFW')).mean())))
for ref,src in (('crystal','data/crystal'),('afdb','data/structures')):
    for t in nat[nat.arm==ref].tag:
        st=L.read_pdb(Path(src)/f'{t}.pdb')
        if st is None: continue
        Xb=np.stack([[st['atoms'][i].get(a,[np.nan]*3) for a in ('N','CA','C')] for i in range(len(st['atoms']))])
        k=np.isfinite(Xb).all(axis=(1,2))
        if k.sum()<40: continue
        nb,adj=atk.prep(Xb[k]); exp=nb<=cut
        nm=np.array(st['names'])[k]
        s=np.array([L.THREE.get(x,'X') for x in nm]); h=np.isin(s,list(H9))
        idx=biggest(adj,h&exp)
        if not len(idx): continue
        res=s[idx]
        rows.append(dict(arm=ref,lab='native',size=len(idx),
            ala=float((res=='A').mean()),weak=float(np.isin(res,list('APCG')).mean()),
            strong=float(np.isin(res,list('VLIMFW')).mean())))
P=pd.DataFrame(rows); P.to_parquet(RES/'a6_patch_composition.parquet',index=False)
print(f"{'arm/label':15s} {'n':>3s} {'size':>6s} {'%ALA':>7s} {'%strong':>8s}")
for k,g in P.groupby(['arm','lab']):
    print(f"  {k[0]+'/'+k[1]:13s} {len(g):3d} {g['size'].mean():6.2f} {100*g.ala.mean():7.1f} {100*g.strong.mean():8.1f}")
c=P[(P.arm=='comb')&(P.lab=='mpnn')]; cl=P[(P.arm=='comb')&(P.lab=='ld1')]
b=P[(P.arm=='b4')&(P.lab=='mpnn')]; cr=P[P.arm=='crystal']
print(f"\n  ALA share of the largest patch: comb {100*c.ala.mean():.1f}%  its parent {100*cl.ala.mean():.1f}%  B4 {100*b.ala.mean():.1f}%  crystal {100*cr.ala.mean():.1f}%")
u,p=stats.mannwhitneyu(c.ala,cr.ala); print(f"  comb vs crystal ALA share: MWU p={p:.3g}")
print(f"  strong-hydrophobic COUNT in the largest patch: comb {(c['size']*c.strong).mean():.2f}  B4 {(b['size']*b.strong).mean():.2f}  parent {(cl['size']*cl.strong).mean():.2f}  crystal {(cr['size']*cr.strong).mean():.2f}")
a5=pd.read_parquet(RES/'a5_b4.parquet')
print('\n  exposed hydrophobic SASA and area per residue (a5 columns):')
for arm in ('high','comb_i0','b4_i0','b0','crystal','afdb'):
    g=a5[a5.arm==arm]; g=g[g.refiner=='faspr'] if (g.refiner=='faspr').any() else g
    print(f"    {arm:9s} exp_hyd_sasa {g.exposed_hyd_sasa.mean():8.1f}  n_exp_hyd {g.n_exposed_hyd.mean():5.1f}  per-residue {g.exposed_hyd_sasa.mean()/g.n_exposed_hyd.mean():6.2f}")
