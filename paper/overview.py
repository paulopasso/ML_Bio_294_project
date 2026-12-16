"""First-page overview. Run with the project's plotting environment.
PyMOL is only required to recreate the included molecular rendering.
"""
from pathlib import Path
import subprocess, io, json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib import patheffects as pe
root=Path(__file__).resolve().parent
def blob(name,revision='a7dd1d7'):
    return io.BytesIO(subprocess.check_output(['git','show',f'{revision}:results/{name}'],cwd=root))
d=pd.read_parquet(blob('canonicalised.parquet'))
leu=d[(d.aa3=='LEU') & d.rotamer.isin(['m','t'])].reset_index(drop=True)
m=(leu.rotamer=='m').values
assert (m.sum(),(~m).sum())==(460,213)
s=pd.read_parquet(blob('steering_frames.parquet','d76cc7a'))
s=s[s.dose==6]
hits=(s.target==s.new_state).groupby(s.arm).mean()
ae1,ae2=[json.load(blob('ae2/eval_'+a+'.json')) for a in ('AE1_full_split','FRESH_final_ema')]
r=pd.read_parquet(blob('a2_designability.parquet'))
for arm in ['big34_50k','ae2_small_200k']:
    v=r.loc[r.arm==arm,'scRMSD']
    assert len(v)==30 and (v<2).sum()==0
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':8})
W,H=396,179
fig=plt.figure(figsize=(W/72,H/72),dpi=180)
ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,W),ylim=(0,H));ax.axis('off')
ink='#132f43'; coral='#ce501d'; jade='#00796f'; grey='#455e6e'; hair='#becdd2'
def label(x,y,t,sz=8,col=ink,bold=False,align='left',**kw):
    ax.text(x,y,t,ha=align,va='center',fontsize=sz,color=col,weight='bold' if bold else 'normal',**kw)
def line(x,y,u,v,c=hair,w=.6):
    ax.plot([x,u],[y,v],color=c,lw=w,clip_on=False)
for x,ch,t in [(1,'A','Leucine states'),(133,'B','Deposited codes'),(268,'C','Aligned codes')]:
    label(x,H-9,ch,9,jade,True); label(x+13,H-9,t,9,ink,True)
line(0,H-19,W,H-19)
a=plt.imread(root/'leucine.png')
ax.imshow(a,extent=(-1,120,57,159.38),aspect='auto',zorder=0)
label(5,140,'−62°',8.7,coral,True)
label(116,140,'−174°',8.7,jade,True,'right')
line(27,137,36,134,coral,.7);line(92,137,85,136,jade,.7)
for j,field in enumerate(['raw','can']):
    pc=PCA(n_components=2,svd_solver="full")
    xy=pc.fit_transform(leu.filter(regex='^'+field+'[0-7]$').values.astype(float))
    if xy[m,0].mean()>xy[~m,0].mean(): xy[:,0]*=-1
    x0=195+j*133
    xx,yy=xy[:,0]*16.1+x0,xy[:,1]*16.1+114
    print(field,pc.explained_variance_ratio_,xx.min(),xx.max(),yy.min(),yy.max())
    for state,c,marker in [(m,'#e56125','o'),(~m,'#008f82','^')]:
        ax.scatter(xx[state],yy[state],s=6.4 if marker=='o' else 10,marker=marker,
                   facecolor=c,edgecolors='white',lw=.18,alpha=.66)
    centers=np.array([[np.mean(xx[q]),np.mean(yy[q])] for q in [m,~m]])
    if j:
        arr=FancyArrowPatch(centers[0],centers[1],arrowstyle='-|>',mutation_scale=11,
                            color=ink,lw=1.5,shrinkA=2,shrinkB=0,zorder=8)
        arr.set_path_effects([pe.Stroke(linewidth=3.3,foreground='white'),pe.Normal()])
        ax.add_patch(arr)
        ax.scatter(*centers[0],s=19,color=ink,edgecolor='white',lw=.7,zorder=9)
    label(x0,63,('States overlap','Fitted direction')[j],7.7,grey,False,'center')
ax.add_patch(Rectangle((0,0),W,55,fc='#f1f5f6',ec='none',zorder=-2))
line(0,55,W,55,ink,.8)
for x in (129,266):line(x,5,x,48)
for x,k,t,b in [(6,'Rotamer hits',f"{hits['raw_direction']:.1%} → {hits['can_direction']:.1%}",'Deposited → aligned'),
                (139,'Autoencoder',f"{ae1['params']/ae2['params']:.1f}× smaller",'1.74× the error'),
                (276,'Refolding < 2 Å','0 of 30 pass','Each compact flow')]:
    label(x,43,k,8,grey,True)
    label(x,26,t,11.6,jade if x==2 else ink,True)
    label(x,10,b,7.6,grey)
fig.savefig(root/'overview.pdf',metadata={'CreationDate':None,'ModDate':None})
fig.savefig(root/'overview.png',dpi=400)

# Appendix. Keep denominators visible, especially for small groups.
g=s.assign(hit=s.new_state.eq(s.target)).groupby(['aa3','arm']).hit.agg(['sum','size','mean'])
v=g['mean'].unstack().sort_values("can_direction")
n=g.xs("can_direction",level="arm")["size"].loc[v.index]
fig,ax=plt.subplots(figsize=(5.5,1.86))
x=np.arange(len(v))
ax.vlines(x,100*v.can_random,100*v.can_direction,color='#c7d5da',lw=1.7)
for a,mark,col,name in [('can_random','o',grey,'Random'),('can_direction','s',jade,'Fitted')]:
    ax.scatter(x,100*v[a],s=21,marker=mark,c=col,label=name,zorder=3)
ax.set(xticks=x,xticklabels=[f"{aa.title()}\n{k}" for aa,k in n.items()],
       ylabel='Target reached (%)',yticks=[0,25,50,75,100],ylim=(-6,106),xlim=(-.55,15.55))
ax.grid(axis='y',color='#e4ebee',lw=.6)
ax.set_axisbelow(True)
ax.spines[['left','right','top','bottom']].set_visible(False)
ax.tick_params(length=0,pad=5,labelcolor=ink)
ax.legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.5,1))
fig.savefig(root/'types.pdf',bbox_inches='tight',pad_inches=.03,metadata={'CreationDate':None,'ModDate':None})
