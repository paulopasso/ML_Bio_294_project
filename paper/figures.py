"""Recreate figures and numerical checks from the author's committed records."""
import io, json, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

out = Path(__file__).resolve().parent
def data(name, commit="a7dd1d7"):
    return io.BytesIO(subprocess.check_output(
        ["git", "show", f"{commit}:results/{name}"], cwd=out))
def save(fig, name):
    fig.savefig(out / (name+".pdf"), bbox_inches="tight", pad_inches=.035,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
accent, grey, ink = "#9B3929", "#706D69", "#201F1D"
mpl.rcParams.update({"font.size":9,"pdf.fonttype":42,"axes.spines.top":False,
    "axes.spines.right":False,"axes.edgecolor":"#B8B6B2","axes.labelcolor":ink,
    "text.color":ink,"xtick.color":ink,"ytick.color":ink,"xtick.major.size":0,
    "ytick.major.size":0,"axes.axisbelow":True,"axes.titlelocation":"left"})
print(pd.read_csv(data("equivariance.csv")).filter(regex="_rel").mean())
print(pd.read_csv(data("canonicalisation.csv")))
p = pd.read_parquet(data("canonicalised.parquet"))
y = p.rotamer.to_numpy()
folds = list(GroupKFold(5).split(p, groups=p.pid))
for cols in ["raw","can","both","type"]:
    x = p.filter(regex="^(raw|can)[0-7]$" if cols=="both" else "^"+cols).values
    pred = np.empty_like(y)
    for a,b in folds:
        if cols=="type":
            majority = p.iloc[a].groupby("aa3").rotamer.agg(lambda z:z.mode()[0])
            pred[b] = p.iloc[b].aa3.map(majority)
        else:
            scale = StandardScaler().fit(x[a])
            model = LogisticRegression(max_iter=3000,class_weight="balanced")
            pred[b] = model.fit(scale.transform(x[a]),y[a]).predict(scale.transform(x[b]))
    print(cols, np.mean(pred==y), [round(np.mean(pred[b]==y[b]),4) for a,b in folds])
    p[cols] = pred==y
print("By type",p.groupby("aa3")[["raw","can"]].mean())
s = pd.read_parquet(data("steering_frames.parquet","d76cc7a"))
s["hit"] = s.new_state==s.target
s["same"] = s.hit & s.identity_ok
s["strict"] = s.same & s.clashes.eq(0)
assert len(s)==509*4*7 and not set(p.pid)&set(s.pid)
print(s[s.dose==6].groupby("arm")[["hit","identity_ok","same","strict"]].sum())
print(s[s.dose==6].groupby("arm").size())
print(s[s.dose==6].groupby(["arm","aa3"]).hit.mean().unstack(0))
fig,axes = plt.subplots(1,2,figsize=(5.48,1.87),sharey=True)
for ax,arm,title,col in zip(axes,["can","raw"],["Aligned frame","Deposited frame"],[accent,ink]):
    for mode,style,c in [("direction","o-",col),("random","s--",grey)]:
        v=s[s.arm==arm+"_"+mode].groupby("dose").hit.mean()*100
        ax.plot(v.index,v,style,c=c,lw=1.8,ms=4,markeredgecolor="white",mew=.55,
                label="Fitted" if mode=="direction" else "Random")
    ax.set(xticks=[0,1,2,3,4,6,8],yticks=[0,25,50,75,100],ylim=(-4,104),xlabel="Edit strength  $k$")
    ax.set_title(title,fontsize=10,weight="bold")
    ax.grid(axis="y",color="#E6E5E2",lw=.65)
axes[0].set_ylabel("Target reached (%)")
axes[0].legend(frameon=False,loc="upper left",fontsize=8)
axes[1].legend(frameon=False,loc="upper left",fontsize=8)
fig.subplots_adjust(wspace=.13)
save(fig,"steering")
for k in ["AE1_full_split","FRESH_final_ema","FRESH_final_raw"]:
    d=json.load(data("ae2/eval_"+k+".json"))
    z=pd.read_parquet(data("ae2/eval_"+k+".parquet"))
    assert np.isclose(np.sqrt(z.sq_dev.sum()/z.n_atoms.sum()),d["rmsd_A"])
    print(k,d["rmsd_A"],d["params"],z.shape)
d=pd.read_parquet(data("a2_designability.parquet"))
groups=["real_crops","ae2_small_200k","big34_50k"]

for a,f in zip(groups,["real_crops_30","ae2_samples_200k","ae2_samples_big34_50k"]):
    t=d[d.arm==a]
    z=np.load(data(f+".npz"))
    ca=z[z.files[0]][:,:,1,:]
    ds=np.linalg.norm(np.diff(ca,axis=1),axis=2)
    print(a,"spacing mean, mean SD, outside, Rg",ds.mean(),ds.std(1).mean(),
        ((ds<3.6)|(ds>4)).mean(),np.sqrt(((ca-ca.mean(1,keepdims=True))**2).sum(2).mean(1)).mean())
    v=np.sort(t.scRMSD.values)
    assert len(v)==30
    print("quartiles",np.quantile(v,[0,.25,.5,.75,1]),sum(v<2))
# Summarize the dense cluster below 2 Å without overprinting individual points.
# Use the manuscript's T1 Times fonts for the labels, ticks and summary columns.
with mpl.rc_context({"text.usetex": True, "font.family": "serif",
                     "font.serif": ["Times"], "text.latex.preamble": r"\usepackage[T1]{fontenc}"}):
    fig,ax=plt.subplots(figsize=(5.48,1.87))
    fig.subplots_adjust(left=.195,right=.715,top=.84,bottom=.26)
    rows=["B0_default",*groups]
    for i,arm in enumerate(rows):
        x=d.loc[d.arm==arm,"scRMSD"].to_numpy()
        assert np.isfinite(x).all()
        if arm=="B0_default":
            assert len(x)==100 and sum(x<2)==90
        lo,q1,med,q3,hi=np.quantile(x,[0,.25,.5,.75,1])
        y=3-i
        shade,mark=("#E6C68D","#90601E") if i<2 else ("#E9AC99",accent)
        ax.hlines(y,lo,hi,color="#AAA39A",lw=1.05,zorder=2)
        ax.vlines([lo,hi],y-.10,y+.10,color="#AAA39A",lw=.95,zorder=2)
        ax.hlines(y,q1,q3,color=shade,lw=6.7,zorder=3)
        ax.vlines(med,y-.23,y+.23,color=mark,lw=1.35,zorder=4)
        for xpos,value in [(1.15,f"{med:.2f}"),(1.43,f"{sum(x<2)}/{len(x)}")]:
            ax.text(xpos,y,value,transform=ax.get_yaxis_transform(),
                    ha="center",va="center",fontsize=8.8,color="#494440")
    for xpos,label in [(1.15,"Median (Å)"),(1.43,"< 2 Å")]:
        ax.text(xpos,3.86,rf"\textbf{{{label}}}",transform=ax.get_yaxis_transform(),
                ha="center",va="center",fontsize=8.6,color="#514943")
    ax.axvline(2,color="#8A7C6F",lw=.9,ls=(0,(3,2)),zorder=1)
    ax.set(yticks=[3,2,1,0],yticklabels=["LD1","AFDB crops","14.4M · 190k","34M · 50k"],
           xticks=range(0,31,5),xlim=(-.45,30.5),ylim=(-.48,3.48),
           xlabel="Self-consistency RMSD (Å)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y",pad=5)
    ax.tick_params(axis="both",colors="#494440")
    ax.grid(axis="x",color="#EDEAE6",lw=.6)
    save(fig,"refolding")
# Paired comparisons, with the residue names ordered by gain.
v=p.groupby("aa3")[["raw","can"]].mean()*100
v=v.loc[(v["can"]-v["raw"]).sort_values(ascending=False).index]
fig,ax=plt.subplots(figsize=(5.5,2.12))
x=np.arange(len(v))
ax.vlines(x,v.raw,v["can"],lw=1.6,color="#C3C0BB")
ax.scatter(x,v.raw,c=ink,s=22,label="Deposited",zorder=3)
ax.scatter(x,v["can"],c=accent,s=23,marker="s",label="Aligned",zorder=3)
ax.set(xticks=x,xticklabels=[s.title() for s in v.index],ylim=(0,103),
       yticks=[0,25,50,75,100],ylabel="Correct rotamer (%)",xlim=(-.6,16.6))
ax.tick_params(axis="x",labelsize=8)
ax.grid(axis="y",color="#E6E5E2",lw=.65)
ax.legend(ncol=2,frameon=False,loc="lower center",bbox_to_anchor=(.5,.98))
save(fig,"probe")
# Restrict the sequence control to the 13 complete groups, matching by parent.
m=d[d.arm=="mpnn_ae2_200k"].groupby(["seed","index"]).scRMSD.agg(["size","min"])
m=m[m["size"]==4].join(d[d.arm=="ae2_small_200k"].set_index(["seed","index"]).scRMSD)
assert len(m)==13 and m.scRMSD.notna().all()
print("same parents: original, best of four",m.scRMSD.median(),m["min"].median())
# Schematic of the backbone plane. Preserve distances through a rigid rotation.
fig,ax=plt.subplots(figsize=(5.45,1.15))
ax.set_aspect("equal")
ax.set_axis_off()
def motif(x,theta):
    t=np.deg2rad(theta)
    r=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    q=np.array([[-.35,.90],[0.,0.],[1.,0.]])@r.T + [x,0]
    ax.plot(*q.T,color=grey,lw=2,zorder=1)
    ax.scatter(*q.T,c=[ink,accent,grey],s=[220,270,220],zorder=2)
    for name,(u,v) in zip(["N",r"C$_\alpha$","C"],q):
        ax.text(u,v,name,color="white",ha="center",va="center",fontsize=8,weight="bold")
for x,theta in [(0,54),(2.7,-65),(6.1,0)]:motif(x,theta)
ax.annotate("",xy=(5.15,.16),xytext=(3.98,.16),arrowprops=dict(arrowstyle="->",lw=1.6,color=ink))
ax.text(4.57,.48,"Align",ha="center",fontsize=9)
ax.set(xlim=(-1.43,7.6),ylim=(-1.26,1.35))
save(fig,"frame")
