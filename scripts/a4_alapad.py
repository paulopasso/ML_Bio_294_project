"""Is the combination's patch advantage real hydrophobic surface, or ALA padding?
Agent 6's complication: crystals carry 22.8% ALA in their OWN largest patch.
From-scratch, imports nothing from a5_*/a6_*."""
import numpy as np, pandas as pd, sys
sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
from a4_strictset import (my_virtual_cb, my_burial, NBR_CUT, LINK, SETS, KD, EIS)

def comp_of_largest(cb, sel, seq, link=LINK):
    idx=np.flatnonzero(sel)
    if not len(idx): return None
    p=cb[idx]; d=np.sqrt(((p[:,None,:]-p[None,:,:])**2).sum(-1))
    adj=[set(np.flatnonzero(d[i]<=link))-{i} for i in range(len(idx))]
    unseen=set(range(len(idx))); best=[]
    while unseen:
        r=unseen.pop(); comp,q={r},[r]
        while q:
            u=q.pop()
            for v in adj[u]:
                if v not in comp: comp.add(v); unseen.discard(v); q.append(v)
        if len(comp)>len(best): best=list(comp)
    res=[seq[idx[k]] for k in best]
    return res

BANK={"high":{0:"noise_global_1.0",1:"noise_global_1.0_s1",2:"noise_global_1.0_s2"},
      "b0":{0:"baseline",1:"baseline_s1",2:"baseline_s2"}}
MSEQ={"high":("mpnn_highnoise","mpnn_highnoise"),"b0":("B4_mpnn","b4")}
z=np.load('results/correction_samples.npz'); mp=pd.read_parquet('results/a2_mpnn_seqs.parquet')
rows=[]
for parent in ("high","b0"):
    marm,mtag=MSEQ[parent]
    for seed in (0,1,2):
        X_all=z[f"{BANK[parent][seed]}_X"]
        for i in range(10):
            X=np.asarray(X_all[i],dtype=float); cb=my_virtual_cb(X); nb=my_burial(cb)
            ex=nb<=NBR_CUT
            r=mp[(mp.arm==marm)&(mp.tag==f"{mtag}_s{seed}_{i:02d}")&(mp.mpnn_i==0)]
            if not len(r): continue
            for arm,seq in (("ld1",r.iloc[0].native_seq),("mpnn",r.iloc[0].seq)):
                hyd=np.array([c in SETS["S9_project"] for c in seq])
                res=comp_of_largest(cb,hyd&ex,seq)
                if not res: continue
                rows.append(dict(parent=parent,arm=arm,seed=seed,index=i,
                    size=len(res),
                    ala_in_patch=float(np.mean([c=='A' for c in res])),
                    gly_pro_in_patch=float(np.mean([c in 'GP' for c in res])),
                    kd_mass=float(sum(KD[c] for c in res)),
                    eis_mass=float(sum(EIS[c] for c in res)),
                    kd_per_res=float(np.mean([KD[c] for c in res])),
                    eis_per_res=float(np.mean([EIS[c] for c in res]))))
d=pd.DataFrame(rows)
print("="*100)
print("COMPOSITION OF THE LARGEST PATCH ITSELF  (crystals: 22.8% ALA -- Agent 6)")
print("="*100)
print(f"  {'parent':6s} {'arm':5s} {'size':>6s} {'%ALA in patch':>14s} {'%PRO/GLY':>9s} "
      f"{'KD mass':>8s} {'KD/res':>7s} {'Eis mass':>9s} {'Eis/res':>8s}")
for (p,a),g in d.groupby(["parent","arm"],sort=False):
    print(f"  {p:6s} {a:5s} {g['size'].mean():6.2f} {100*g.ala_in_patch.mean():14.1f} "
          f"{100*g.gly_pro_in_patch.mean():9.1f} {g.kd_mass.mean():8.2f} "
          f"{g.kd_per_res.mean():7.2f} {g.eis_mass.mean():9.2f} {g.eis_per_res.mean():8.3f}")
hi=d[(d.parent=='high')&(d.arm=='mpnn')]; b4=d[(d.parent=='b0')&(d.arm=='mpnn')]
rng=np.random.default_rng(3)
print("\n  combination vs B4, bootstrap difference of means:")
for k,lab in (('size','patch SIZE (count)'),('kd_mass','KD-weighted MASS'),
              ('eis_mass','Eisenberg MASS'),('ala_in_patch','%ALA in patch')):
    c,b=hi[k].values,b4[k].values
    bs=rng.choice(c,(6000,len(c))).mean(1)-rng.choice(b,(6000,len(b))).mean(1)
    lo,h=np.percentile(bs,[2.5,97.5])
    print(f"    {lab:22s} {c.mean()-b.mean():+8.3f}  [{lo:+7.3f},{h:+7.3f}]  "
          f"{'EXCLUDES 0' if (lo>0 or h<0) else 'includes 0'}")
print("\n  If %ALA in the combination's patch far exceeds the crystal 22.8%, the")
print("  patch-COUNT advantage is partly ALA padding; the weighted MASS is then")
print("  the quantity to compare, since ALA contributes little real surface.")
