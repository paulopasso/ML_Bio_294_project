import sys, numpy as np, pandas as pd
sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
from scipy import stats
d  = pd.read_parquet("results/a4_anchor270.parquet")
old= pd.read_parquet("results/a4_crystal_area.parquet")
g  = pd.read_parquet("results/a4_sulfur.parquet")
rng= np.random.default_rng(0); K="per_res_C+S"
def ci(v,B=20000):
    v=np.asarray(v,float); m=rng.choice(v,(B,len(v))).mean(1)
    return v.mean(), *np.percentile(m,[2.5,97.5]), v.std(ddof=1), v.std(ddof=1)/np.sqrt(len(v))

print("="*78); print("P1  FULL ANCHOR n=269"); print("="*78)
m,lo,hi,sd,se = ci(d[K])
print(f"  mean {m:.3f}  CI [{lo:.3f},{hi:.3f}]  sd {sd:.3f}  SE {se:.3f}  n={len(d)}")
mo,loo,hio,sdo,seo = ci(old[K])
print(f"  old60: mean {mo:.3f} CI [{loo:.3f},{hio:.3f}] SE {seo:.3f}")
print(f"  P1 band [26.0,28.0] -> {'CONFIRMED' if 26.0<=m<=28.0 else 'REFUTED'}")
print(f"  new mean inside old CI [{loo:.3f},{hio:.3f}] -> {'yes, truncation was not biased on this statistic' if loo<=m<=hio else 'NO - truncation WAS biased'}")
print(f"  SE tightening {seo/se:.2f}x (predicted 2.1x)")
# is the unused 210 different from the used 60?
un = d[~d.pdb.isin(set(old.pdb))]
print(f"  unused subset n={len(un)} mean {un[K].mean():.3f} ; used mean {mo:.3f} ; "
      f"Mann-Whitney p={stats.mannwhitneyu(un[K],old[K]).pvalue:.4f}")

print(); print("="*78); print("P2  LENGTH DEPENDENCE"); print("="*78)
rho,pr = stats.spearmanr(d.L, d[K]); r,pp = stats.pearsonr(d.L, d[K])
print(f"  Spearman rho {rho:+.3f} p={pr:.3g}   Pearson r {r:+.3f} p={pp:.3g}  n={len(d)}")
print(f"  P2 predicted rho in [-0.5,-0.2], p<0.01 -> "
      f"{'CONFIRMED' if -0.5<=rho<=-0.2 and pr<0.01 else 'REFUTED'}")
lg = stats.linregress(np.log(d.L), np.log(d[K]))
print(f"  log-log slope {lg.slope:+.4f} +/- {lg.stderr:.4f}  (predicted -0.24 from Rg~L^0.38)")
b_lo,b_hi = lg.slope-1.96*lg.stderr, lg.slope+1.96*lg.stderr
print(f"    slope CI [{b_lo:+.4f},{b_hi:+.4f}] -> -0.24 {'INSIDE' if b_lo<=-0.24<=b_hi else 'OUTSIDE'}; "
      f"zero {'INSIDE' if b_lo<=0<=b_hi else 'EXCLUDED'}")

print(); print("="*78); print("P3  LENGTH-MATCHED ANCHOR"); print("="*78)
sub = d[d.L<=140]
ms,los,his,sds,ses = ci(sub[K])
print(f"  L<=140  n={len(sub)}  mean {ms:.3f}  CI [{los:.3f},{his:.3f}]  SE {ses:.3f}")
print(f"  P3 band [29.0,31.5] -> {'CONFIRMED' if 29.0<=ms<=31.5 else 'REFUTED'}")
for band in [(100,160),(110,150),(118,138)]:
    s2=d[(d.L>=band[0])&(d.L<=band[1])]
    if len(s2)>5:
        m2,l2,h2,_,e2 = ci(s2[K]); print(f"  L in {band} n={len(s2):3d} mean {m2:.3f} CI [{l2:.3f},{h2:.3f}]")
pred128 = np.exp(lg.intercept + lg.slope*np.log(128))
print(f"  regression prediction at L=128 exactly: {pred128:.3f}")

print(); print("="*78); print("P4/P5  SEPARATION"); print("="*78)
arms={}
for arm,gg in g.groupby("arm",sort=False):
    v=gg["area_C+S"].values/128
    mm=rng.choice(v,(20000,len(v))).mean(1)
    arms[arm]=(v.mean(),*np.percentile(mm,[2.5,97.5]))
hi_arm=max(arms,key=lambda a:arms[a][0])
print(f"  highest arm: {hi_arm} {arms[hi_arm][0]:.3f} upper CI {arms[hi_arm][2]:.3f}")
for lab,(mm,ll,hh) in [("full n=269",(m,lo,hi)),("L<=140",(ms,los,his))]:
    ok = ll > arms[hi_arm][2]
    print(f"  anchor {lab:11s} lower bound {ll:.3f} vs {arms[hi_arm][2]:.3f} -> "
          f"P4 {'MET: all arms below natural, |dev|=area ordering' if ok else 'NOT met'}")
print()
for lab,(mm,ll,hh) in [("full n=269",(m,lo,hi)),("L<=140",(ms,los,his))]:
    print(f"  -- vs anchor {lab} ({mm:.3f}) --")
    for arm in sorted(arms,key=lambda a:-arms[a][0]):
        av,al,ah=arms[arm]
        pos="INSIDE anchor CI" if ll<=av<=hh else ("below" if av<ll else "above")
        print(f"    {arm:11s} {av:7.3f} [{al:.3f},{ah:.3f}] |dev| {abs(av-mm):6.3f}  {pos}")
