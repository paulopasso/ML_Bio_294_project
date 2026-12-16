"""Rebuild appendix figures and check manuscript numbers from the author's Git snapshots."""
from pathlib import Path
import subprocess, io, json
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parent
mpl.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42, "font.size":8.5})
accent, grey, ink = "#9B3929", "#706D69", "#201F1D"
def blob(name,revision='a7dd1d7'):
    return io.BytesIO(subprocess.check_output(['git','show',f'{revision}:results/{name}'],cwd=root))
s=pd.read_parquet(blob('steering_frames.parquet','d76cc7a'))
s=s[s.dose==6]
# Appendix. Keep denominators visible, especially for small groups.
g=s.assign(hit=s.new_state.eq(s.target)).groupby(['aa3','arm']).hit.agg(['sum','size','mean'])
v=g['mean'].unstack().sort_values("can_direction")
n=g.xs("can_direction",level="arm")["size"].loc[v.index]
fig,ax=plt.subplots(figsize=(5.5,1.86))
x=np.arange(len(v))
ax.vlines(x,100*v.can_random,100*v.can_direction,color='#C3C0BB',lw=1.7)
for a,mark,col,name in [('can_random','o',grey,'Random'),('can_direction','s',accent,'Fitted')]:
    ax.scatter(x,100*v[a],s=21,marker=mark,c=col,label=name,zorder=3)
ax.set(xticks=x,xticklabels=[f"{aa.title()}\n{k}" for aa,k in n.items()],
       ylabel='Target reached (%)',yticks=[0,25,50,75,100],ylim=(-6,106),xlim=(-.55,15.55))
ax.grid(axis='y',color='#E6E5E2',lw=.6)
ax.set_axisbelow(True)
ax.spines[['left','right','top','bottom']].set_visible(False)
ax.tick_params(length=0,pad=5,labelcolor=ink)
ax.legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.5,1))
fig.savefig(root/'types.pdf',bbox_inches='tight',pad_inches=.03,metadata={'CreationDate':None,'ModDate':None})

def check(a,b):
    np.testing.assert_allclose(a,b,atol=0.000051,rtol=0)

pose=pd.read_csv(blob("pose_cost.csv")).iloc[0]
assert pose.n_residues==4519
check(pose.chi1_mae_deposited,2.20925)
check(pose.chi1_mae_rotated,2.20835)
j=pd.read_csv(blob("pose_jitter.csv"))
assert len(j)==3894 and (j.n_bins>1).sum()==17
print("Angular distance to bin edge",abs((j.chi1_true+60)%120-60).groupby(j.n_bins>1).median())
print("Decoder sensitivity",pd.read_csv(blob("code_rank.csv")).query("target=='aa3'").to_string(index=False))
x=pd.read_csv(blob("burial_control.csv"))
b=x[(x.model=="gbm")&x.target.isin(["buried","ss3","rotamer"])]
print(b.pivot(index=["dataset","target"],columns="spec",values="accuracy"))
print(pd.read_csv(blob("angle_control.csv")).pivot(index="dataset",columns="spec",values="accuracy"))
z=pd.read_parquet(blob("steering_frames.parquet","d76cc7a"))
z=z[z.arm=="can_direction"].copy()
z["hit"]=z.new_state.eq(z.target)
z["both"]=z.hit & z.identity_ok
z["strict"]=z.both & z.clashes.eq(0)
ile=(z.aa3=="ILE") & (z.transition=="m->p")
print(z.groupby(["dose",ile])[["hit","both","strict"]].sum())
check(z.groupby("dose").strict.sum(),[0,0,43,142,249,313,274])
wide=pd.read_parquet(blob("hb/hb6_dls_wide.parquet","1124dec"))
test=wide[(wide.half=="test")&(wide.dose>0)]
assert test.tag.nunique()==6 and test.groupby(["tag","resi"]).ngroups==731
rates=test.groupby("arm")[["hit_strict","identity_ok"]].mean()
check(rates.loc[["a0","a1","dls1","random"]].values,
      [[.4410,.7858],[.2854,.8739],[.4818,.8627],[.0703,.626]])
print("Hit with identity by strength",test.groupby(["arm","dose"]).hit_strict.mean().unstack().loc[["a0","a1","dls1"]])
floor=pd.read_parquet(blob("hb/hb10_floor.parquet","1124dec"))
print(floor[floor.dose>0].groupby(["op","floor"]).hit_strict.mean().unstack())
print("Test contrast",json.load(blob("hb/hb8_wide_analysis.json","1124dec"))["primary"]["hit_dls1_vs_a0"])
print("Floor contrast",json.load(blob("hb/hb12_floor_analysis.json","1124dec"))["gap_change_0_to_0.5"])
hist=pd.read_json(blob("ae2/FRESH_local.jsonl"),lines=True).dropna(subset=["val_loss"])
assert len(hist)==40
fig,ax=plt.subplots(figsize=(5.35,1.95))
for name,label,c,marker in [("raw","Raw weights",grey,"o"),("ema","Moving average",accent,"s")]:
    ax.plot(hist.step/1000,hist["val_rmsd_"+name+"_A"],marker=marker,lw=1.35,
            color=c,ms=2.7,ls="--" if name=="raw" else "-",label=label)
ax.set(xlim=(0,405),xticks=[0,50,100,150,200,250,300,350,400],ylabel="Crop RMSD (Å)",
       xlabel="Training updates (thousands)",yticks=[.12,.16,.20,.24,.28,.32],ylim=(.115,.321))
ax.spines[["top","right"]].set_visible(False)
ax.grid(axis="y",color="#E6E5E2",lw=.6)
ax.tick_params(length=0,pad=5)
ax.legend(frameon=False,loc="upper right")
fig.savefig(root/"learning.pdf",bbox_inches="tight",pad_inches=.04,metadata={"CreationDate":None,"ModDate":None})
for n in ("FRESHFLOW","BIG34"):
    f=pd.read_json(blob("ae2/"+n+"_flow.jsonl"),lines=True).dropna(subset=["val_loss"])
    print(n,f.loc[f.step.isin([10000,50000,190000,200000,250000]),["step","val_loss"]])
print("Final weight comparisons")
for n in ("AE1_full_split","FRESH_final_raw","FRESH_final_ema"):
    a=json.load(blob("ae2/eval_"+n+".json"))
    print(n,a["n_proteins"],a["rmsd_A"],a["chi1_mae_deg"])

# Cross-check denominators and the conditional comparisons reported in the text.
assert j.pid.nunique() == 24 and j.n.eq(24).all() and j.seq_all.all()
check(j.groupby(j.n_bins > 1).pose_sd.median(), [.76537, 7.02264])
check(abs((j.chi1_true + 60) % 120 - 60).groupby(j.n_bins > 1).median(),
      [53.44576, 10.90549])
check(b.pivot(index=["dataset", "target"], columns="spec",
              values="accuracy")[["aa+ca", "z+ca"]].values,
      [[.86350,.86080],[.77045,.798475],[.91985,.916525],
       [.880075,.878225],[.740142,.770266],[.912375,.90885]])
check(x.query("target == 'buried' and model == 'linear' and spec == 'z'")
      [["accuracy", "null_accuracy_within"]].values,
      [[.613375, .611675],[.62135,.622575]])
check(z.groupby("dose")[["hit", "both"]].sum().values,
      [[0,0],[0,0],[52,52],[190,188],[348,344],[472,465],[461,441]])
check(z[ile].groupby("dose").hit.sum(), [0,0,2,11,26,28,9])
check(z[~ile & z.dose.isin([6,8])].groupby("dose").strict.sum(), [293,272])
by_chain = test.groupby(["tag", "arm"]).hit_strict.mean().unstack()
assert (by_chain.dls1 > by_chain.a0).all()
assert wide.groupby(["tag", "resi"]).ngroups == 1400
assert floor.tag.nunique() == 8 and floor.groupby(["tag","resi"]).ngroups == 600
placement = pd.read_parquet(blob("hb/hb11_place.parquet", "1124dec"))
ratio = placement.groupby(["iters", "arm"]).surf_ratio.mean().unstack()
check(ratio.DLS, .496275)
check(ratio.loc[30, "JT"], .558342)
check(hist.set_index("step").loc[[10000,230000,400000],
      ["val_rmsd_raw_A","val_rmsd_ema_A"]].values,
      [[.30316,.24854],[.14167,.13322],[.13499,.13148]])
print("Appendix checks passed.")
