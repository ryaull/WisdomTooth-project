import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
S1,S2,S3="#257de0","#f47230","#00b894"; RED="#ec4647"
TXT,TXT2,GRID="#191919","#666666","#e6e6e6"
plt.rcParams.update({"figure.facecolor":"white","axes.facecolor":"white","axes.edgecolor":GRID,
 "axes.labelcolor":TXT,"text.color":TXT,"xtick.color":TXT2,"ytick.color":TXT2,"font.size":10,
 "axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":GRID,
 "grid.linewidth":0.8,"axes.axisbelow":True})
FIG="/home/claude/ian/figures"
fin=pd.read_csv("/home/claude/ian/results/final_comparison.csv")
util=pd.read_csv("/home/claude/ian/results/clinical_utility.csv")
yte=np.load("/home/claude/ian/derived/arr_Test.npz")["y"]

# ---- fig5: final model comparison -------------------------------------
f=fin.sort_values("auc")
short={"ENSEMBLE tabular + 2 CNNs":"ensemble\n(tabular + 2 CNNs)",
 "ENSEMBLE tabular + CNN(image+masks)":"ensemble\n(tabular + 1 CNN)",
 "CNN image+masks":"CNN\nimage + masks","tabular (shipped+geometry), LogReg":"tabular\nshipped + geometry",
 "CNN masks_only":"CNN\nmasks only","CNN image_only":"CNN\nimage only",
 "tabular (shipped+geometry), GradBoost":"tabular\n(gradient boosting)"}
fig,ax=plt.subplots(figsize=(8.6,5.2))
cols=[S1 if "ENSEMBLE" in m else (S3 if m.startswith("CNN") else S2) for m in f.model]
b=ax.barh(range(len(f)),f.auc,color=cols,height=0.62)
ax.set_yticks(range(len(f))); ax.set_yticklabels([short.get(m,m) for m in f.model],fontsize=9)
ax.set_xlim(0.5,0.90); ax.set_xlabel("AUC on the official held-out test set (n=444)")
for r,v in zip(b,f.auc): ax.text(v+0.004,r.get_y()+r.get_height()/2,f"{v:.3f}",va="center",fontsize=9.5)
ax.axvline(0.7741,color=TXT2,ls="--",lw=1.2)
ax.text(0.7741-0.004,-0.75,"published-features baseline  0.774",ha="right",fontsize=8.5,color=TXT2)
ax.grid(axis="y",visible=False)
ax.set_title("Correcting the masks and adding the image lifts AUC from 0.774 to 0.816",
             loc="left",fontsize=12,weight="bold",pad=14)
fig.tight_layout(); fig.savefig(f"{FIG}/fig5_final_models.png",dpi=170); plt.close(fig)
print("fig5 ok")

# ---- fig6: ROC final ---------------------------------------------------
pe=(lambda: None)
p_tab=np.load("/home/claude/ian/results/probs_tabular.npy")
p_cnn=np.load("/home/claude/ian/results/cnn_probs_image+masks.npy")
p_ens=np.load("/home/claude/ian/results/probs_ensemble.npy")
fig,ax=plt.subplots(figsize=(6.4,5.8))
for p,c,nm in [(p_tab,S2,"tabular features"),(p_cnn,S3,"CNN (image + masks)"),(p_ens,S1,"ensemble")]:
    fpr,tpr,_=roc_curve(yte,p); ax.plot(fpr,tpr,color=c,lw=2.1,label=f"{nm} — AUC {roc_auc_score(yte,p):.3f}")
ax.plot([0,1],[0,1],color=TXT2,lw=1,ls=":")
ax.scatter([1-0.8192],[0.8636],s=80,color=RED,zorder=5,edgecolor="white",linewidth=1.5)
ax.annotate("operating point reported\nin the source paper",xy=(1-0.8192,0.8636),xytext=(0.34,0.60),
            fontsize=9,color=RED,arrowprops=dict(arrowstyle="-",color=RED,lw=1))
ax.set_xlabel("false positive rate  (1 − specificity)"); ax.set_ylabel("sensitivity")
ax.set_xlim(-0.02,1.02); ax.set_ylim(-0.02,1.02)
ax.legend(frameon=False,loc="lower right",fontsize=9)
ax.set_title("Best model still falls short of the published operating point",
             loc="left",fontsize=12,weight="bold",pad=12)
fig.tight_layout(); fig.savefig(f"{FIG}/fig6_roc_final.png",dpi=170); plt.close(fig)
print("fig6 ok")

# ---- fig7: clinical utility -------------------------------------------
n=len(yte)
u=util.sort_values("target_sens")
fig,ax=plt.subplots(figsize=(8.2,5.0))
x=np.arange(len(u)); w=0.36
av=u.scans_avoided/n*100; ms=u.contacts_missed/n*100
b1=ax.bar(x-w/2,av,w,color=S3,label="CBCT scans avoided")
b2=ax.bar(x+w/2,ms,w,color=RED,label="true contacts missed")
ax.set_xticks(x); ax.set_xticklabels([f"{t:.0%}\nsensitivity" for t in u.target_sens])
ax.set_ylabel("% of the 444 test molars"); ax.set_ylim(0,18)
for rs,vs,ns in [(b1,av,u.scans_avoided),(b2,ms,u.contacts_missed)]:
    for r,v,k in zip(rs,vs,ns):
        ax.text(r.get_x()+r.get_width()/2,v+0.35,f"{k}",ha="center",fontsize=9.5)
ax.legend(frameon=False,loc="upper left",fontsize=9.5); ax.grid(axis="x",visible=False)
ax.set_title("The honest clinical payoff is small",loc="left",fontsize=12,weight="bold",pad=12)
fig.text(0.012,0.004,"Numbers on the bars are molars. At 95% sensitivity the model avoids 42 of 444 scans "
         "and misses 16 real contacts.",fontsize=9,color=TXT2)
fig.tight_layout(rect=[0,0.035,1,1]); fig.savefig(f"{FIG}/fig7_clinical_utility.png",dpi=170); plt.close(fig)
print("fig7 ok")
