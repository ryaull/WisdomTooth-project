import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
S1,S2,S3="#257de0","#f47230","#00b894"; TXT,TXT2,GRID="#191919","#666666","#e6e6e6"
plt.rcParams.update({"figure.facecolor":"white","axes.facecolor":"white","axes.edgecolor":GRID,
 "axes.labelcolor":TXT,"text.color":TXT,"xtick.color":TXT2,"ytick.color":TXT2,"font.size":10,
 "axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":GRID,
 "grid.linewidth":0.8,"axes.axisbelow":True})
rb=json.load(open("/home/claude/ian/results/robustness.json"))
seeds=json.load(open("/home/claude/ian/results/cnn_seeds.json"))
d=np.load("/home/claude/ian/results/bootstrap_diff.npy")

fig,ax=plt.subplots(1,2,figsize=(11.5,4.4))
# panel A: AUC with CIs
names=["baseline\nshipped features","ours\nfull ensemble"]
vals=[rb["auc_base"],rb["auc_ens"]]
cis=[rb["ci_base"],rb["ci_ens"]]
x=np.arange(2)
ax[0].bar(x,vals,color=[S2,S1],width=0.45)
for i,(v,ci) in enumerate(zip(vals,cis)):
    ax[0].plot([i,i],ci,color=TXT,lw=2)
    ax[0].plot([i-0.08,i+0.08],[ci[0]]*2,color=TXT,lw=2)
    ax[0].plot([i-0.08,i+0.08],[ci[1]]*2,color=TXT,lw=2)
    ax[0].text(i,ci[1]+0.012,f"{v:.3f}",ha="center",fontsize=10)
ax[0].set_xticks(x); ax[0].set_xticklabels(names); ax[0].set_ylim(0.5,0.95)
ax[0].set_ylabel("AUC (official test set, n=444)")
ax[0].set_title("Confidence intervals overlap heavily",loc="left",fontsize=11,weight="bold")
ax[0].grid(axis="x",visible=False)
# panel B: bootstrap difference
ax[1].hist(d,bins=60,color=S1,edgecolor="white",linewidth=0.3)
lo,hi=rb["delta_ci"]
ax[1].axvline(0,color="#ec4647",lw=1.8)
ax[1].axvline(lo,color=TXT2,ls="--",lw=1.2); ax[1].axvline(hi,color=TXT2,ls="--",lw=1.2)
ax[1].set_xlabel("AUC difference (ours − baseline), 5000 bootstrap resamples")
ax[1].set_ylabel("count")
ax[1].text(0.002,ax[1].get_ylim()[1]*0.93,"no difference",color="#ec4647",fontsize=9)
ax[1].set_title(f"Δ = {rb['delta']:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}] — crosses zero",
                loc="left",fontsize=11,weight="bold")
ax[1].grid(axis="x",visible=False)
fig.suptitle("The improvement is not statistically significant",x=0.02,ha="left",fontsize=13,weight="bold")
fig.text(0.02,0.005,"With 444 test cases, a gap of this size is within sampling noise.",fontsize=9.5,color=TXT2)
fig.tight_layout(rect=[0,0.035,1,0.93])
fig.savefig("/home/claude/ian/figures/fig8_robustness.png",dpi=170); plt.close(fig)

# seed stability
s=pd.DataFrame(seeds)
fig,ax=plt.subplots(figsize=(7.6,4.2))
w=0.2; x=np.arange(len(s))
for k,(col,c) in enumerate([("auc",S1),("sens",S2),("spec",S3)]):
    b=ax.bar(x+(k-1)*w,s[col],w,color=c,label={"auc":"AUC","sens":"sensitivity","spec":"specificity"}[col])
    for r,v in zip(b,s[col]): ax.text(r.get_x()+r.get_width()/2,v+0.015,f"{v:.2f}",ha="center",fontsize=8)
ax.set_xticks(x); ax.set_xticklabels([f"seed {i}" for i in s.seed]); ax.set_ylim(0,1.12)
ax.legend(frameon=False,ncol=3,fontsize=9,loc="upper center")
ax.set_title("Same CNN, four random seeds: AUC is stable, the operating point is not",
             loc="left",fontsize=11,weight="bold")
ax.grid(axis="x",visible=False)
fig.text(0.012,0.004,"Sensitivity at a fixed 0.5 threshold ranges from 0.38 to 0.91 across seeds.",
         fontsize=9,color=TXT2)
fig.tight_layout(rect=[0,0.04,1,1]); fig.savefig("/home/claude/ian/figures/fig9_seed_stability.png",dpi=170)
print("figs 8 and 9 ok")
