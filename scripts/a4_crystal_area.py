"""Natural anchor for exposed apolar area, per residue (length-normalised)."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS","4")
import numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
import a5_sap as SAP
from a4_sulfur import MASKS
from laprot.constants import THREE_TO_ONE, AA_INDEX
from laprot.features import load_atom37

rows=[]
for p in sorted(Path("data/crystal").glob("*.pdb")):
    if len(rows)>=60: break
    try:
        st=load_atom37(p)
        seq="".join(THREE_TO_ONE.get(r,"X") for r in st["resname"])
        if len(seq)<50 or "X" in seq: continue
        X=np.nan_to_num(st["coords"]); am=st["mask"].astype(bool)
        aa=np.array([AA_INDEX.get(r,20) for r in st["resname"]])
        s,ri,sl=SAP.atom_sasa(X,am,aa,f"a4cry_{p.stem}")
        r={"pdb":p.stem,"L":len(seq)}
        for k,m in MASKS.items():
            keep=m[sl]; r[f"area_{k}"]=float(s[keep].sum()); r[f"per_res_{k}"]=float(s[keep].sum())/len(seq)
        rows.append(r)
    except Exception as e: pass
d=pd.DataFrame(rows); d.to_parquet("results/a4_crystal_area.parquet",index=False)
rng=np.random.default_rng(0)
def ci(v,B=20000):
    v=np.asarray(v,float); m=rng.choice(v,(B,len(v))).mean(1); return v.mean(),*np.percentile(m,[2.5,97.5])
print(f"{len(d)} crystals, mean L {d.L.mean():.0f}\n")
print("NATURAL exposed apolar area PER RESIDUE (length-normalised):")
for k in MASKS:
    m,lo,hi=ci(d[f"per_res_{k}"]); print(f"  {k:8s} {m:7.3f} A^2/res [{lo:.3f},{hi:.3f}]")
print()
g=pd.read_parquet("results/a4_sulfur.parquet")
print("OUR ARMS, same statistic (L=128):")
print(f"  {'arm':11s} " + " ".join(f"{k:>10s}" for k in MASKS))
for arm,gg in g.groupby("arm",sort=False):
    print(f"  {arm:11s} " + " ".join(f"{gg[f'area_{k}'].mean()/128:10.3f}" for k in MASKS))
print()
print("|deviation from natural| per residue, convention C+S:")
nat=ci(d["per_res_C+S"])[0]
print(f"  natural = {nat:.3f} A^2/res")
for arm,gg in g.groupby("arm",sort=False):
    v=gg["area_C+S"].mean()/128
    print(f"  {arm:11s} {v:7.3f}  |dev| {abs(v-nat):6.3f}  {'BELOW' if v<nat else 'ABOVE'} natural")
