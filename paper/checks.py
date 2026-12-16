"""Post hoc checks for the manuscript. Only the two named Git snapshots are read."""
from pathlib import Path
import io
import subprocess
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score
from scipy.stats import spearmanr

def read(name, rev="a7dd1d7"):
    blob = subprocess.check_output(["git", "show", f"{rev}:results/{name}.parquet"],
                                   cwd=Path(__file__).resolve().parent)
    return pd.read_parquet(io.BytesIO(blob))

p=read("canonicalised")
y=p.rotamer.to_numpy()
folds=list(GroupKFold(5).split(p,groups=p.pid))
aa=pd.get_dummies(p.aa3,dtype=float).values
for weight in ["balanced",None]:
    for frame in ["type","raw","can","raw+type","can+type"]:
        pred=np.empty_like(y)
        for tr,te in folds:
            if frame=="type":
                x=aa
            else:
                v=p.filter(regex="^"+frame[:3]+"[0-7]$").values
                x=StandardScaler().fit(v[tr]).transform(v)
                if "+" in frame:
                    x=np.column_stack((x,aa))
            model=LogisticRegression(max_iter=3000,class_weight=weight)
            pred[te]=model.fit(x[tr],y[tr]).predict(x[te])
        print(weight,frame,"pooled, macro recall, VAL, THR",
              np.round([np.mean(y==pred),balanced_accuracy_score(y,pred),
                        *[np.mean((y==pred)[p.aa3==r]) for r in ("VAL","THR")]],5))
        if frame in ("raw","can","can+type"):
            for r in ("VAL","THR"):
                m=p.aa3==r
                print(r,pd.crosstab(y[m],pred[m]).to_dict())
s=read("steering_frames","d76cc7a")
s["hit"]=s.target==s.new_state
s["strict"]=s.hit & s.identity_ok & s.clashes.eq(0)
print(s[s.arm=="can_direction"].groupby("dose")[["hit","strict"]].mean())
z=s[s.dose==6]
for cols in [["aa3"],["aa3","transition"]]:
    v=z.groupby(cols+["arm"]).hit.mean().unstack()
    v["gain"]=v.can_direction-v.can_random
    v["n"]=z[z.arm=="can_direction"].groupby(cols).size()
    print(v.round(3).to_string())
    print("groups, positive, under ten, macro, smallest, largest",len(v),
          sum(v.gain>0),sum(v.n<10),v.mean(),v.n.min(),v.n.max())
    print("gain without largest 5",np.average(v.nsmallest(len(v)-5,"n").gain,
          weights=v.nsmallest(len(v)-5,"n").n))
print("random half width",np.sqrt(np.log(2/.05)/(2*509)))
print("fit counts",pd.crosstab(p.aa3,p.rotamer))
d=read("a2_designability")
for arm in ["B0_default","real_crops","ae2_small_200k","big34_50k"]:
    a=d[d.arm==arm].sort_values(["seed","index"])
    print(arm,len(a),a.scRMSD.median(),sum(a.scRMSD<2),a.seed.unique(),
          a.gen_rg.mean(),a.gen_ca_ca_sd.mean())
    print("rho with scRMSD: spacing SD and radius")
    for metric in ["gen_ca_ca_sd","gen_rg"]:
        print(metric,spearmanr(a[metric],a.scRMSD))
    if arm=="ae2_small_200k":
        for group in (a.iloc[:13],a.iloc[13:]):
            print("first 13 vs rest",group.scRMSD.median(),group.gen_rg.mean(),group.gen_ca_ca_sd.mean())
