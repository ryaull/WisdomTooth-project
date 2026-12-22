"""Robustness: is the improvement real or noise?

1. Paired bootstrap of the AUC difference on the official test set.
2. DeLong-style check via bootstrap of the difference distribution.
3. Repeated random splits (50x) for the tabular contribution, with CIs.
"""
import warnings, json; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata

root="/home/claude/contact_raw/data"
tr=pd.read_excel(f"{root}/trainImageFeatures.xlsx"); tr["split"]="Train"
te=pd.read_excel(f"{root}/testImageFeatures.xlsx"); te["split"]="Test"
SHIP=["Obscuration","Deflection","NarrowingRoots","NarrowingCanal","DiscontinuityCanal","CanalDeviation"]
lab=pd.concat([tr,te])[["ImageNum","Class","split"]].rename(columns={"ImageNum":"num"})
ship=pd.concat([tr,te])[["ImageNum"]+SHIP].rename(columns={"ImageNum":"num"})
geo=pd.read_csv("/home/claude/ian/derived/geometry_v2.csv").drop(columns=["split"])
GEO=[c for c in geo.columns if c!="num"]
df=lab.merge(ship,on="num").merge(geo,on="num").sort_values(["split","num"])
trn,tst=df[df.split=="Train"].sort_values("num"),df[df.split=="Test"].sort_values("num")
y=tst.Class.values

p_base=make_pipeline(SimpleImputer(),GradientBoostingClassifier(random_state=0)).fit(
        trn[SHIP],trn.Class).predict_proba(tst[SHIP])[:,1]
p_tab=np.load("/home/claude/ian/results/probs_tabular.npy")
p_ens=np.load("/home/claude/ian/results/probs_ensemble.npy")

print("="*92); print("1. PAIRED BOOTSTRAP OF AUC ON THE OFFICIAL TEST SET (n=444, 5000 resamples)")
print("="*92)
rng=np.random.RandomState(0); B=5000
models={"baseline: shipped features":p_base,"ours: shipped+geometry":p_tab,"ours: full ensemble":p_ens}
boot={k:np.empty(B) for k in models}
diff_ens=np.empty(B); diff_tab=np.empty(B)
n=len(y); idx_pos=np.where(y==1)[0]; idx_neg=np.where(y==0)[0]
for b in range(B):
    i=np.concatenate([rng.choice(idx_pos,len(idx_pos),replace=True),
                      rng.choice(idx_neg,len(idx_neg),replace=True)])
    yy=y[i]
    for k,p in models.items(): boot[k][b]=roc_auc_score(yy,p[i])
    diff_ens[b]=boot["ours: full ensemble"][b]-boot["baseline: shipped features"][b]
    diff_tab[b]=boot["ours: shipped+geometry"][b]-boot["baseline: shipped features"][b]
for k,p in models.items():
    lo,hi=np.percentile(boot[k],[2.5,97.5])
    print(f"  {k:32s} AUC {roc_auc_score(y,p):.4f}  95% CI [{lo:.4f}, {hi:.4f}]")
print()
for nm,d in [("full ensemble − baseline",diff_ens),("shipped+geometry − baseline",diff_tab)]:
    lo,hi=np.percentile(d,[2.5,97.5]); pval=2*min((d<=0).mean(),(d>=0).mean())
    sig="YES" if lo>0 else "NO"
    print(f"  {nm:30s} Δ={d.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  p≈{pval:.4f}  "
          f"excludes zero: {sig}")

print("\n"+"="*92); print("2. DOES GEOMETRY HELP? 50 REPEATED RANDOM SPLITS, PAIRED PER SPLIT")
print("="*92)
sss=StratifiedShuffleSplit(n_splits=50,test_size=0.2,random_state=1)
a_s,a_g,a_b=[],[],[]
for i,j in sss.split(df[SHIP],df.Class):
    ytr_,yte_=df.Class.values[i],df.Class.values[j]
    m1=make_pipeline(SimpleImputer(),StandardScaler(),LogisticRegression(max_iter=4000)).fit(df.iloc[i][SHIP],ytr_)
    m2=make_pipeline(SimpleImputer(),StandardScaler(),LogisticRegression(max_iter=4000)).fit(df.iloc[i][SHIP+GEO],ytr_)
    a_s.append(roc_auc_score(yte_,m1.predict_proba(df.iloc[j][SHIP])[:,1]))
    a_g.append(roc_auc_score(yte_,m2.predict_proba(df.iloc[j][SHIP+GEO])[:,1]))
a_s,a_g=np.array(a_s),np.array(a_g); d=a_g-a_s
print(f"  shipped only      AUC {a_s.mean():.4f} ± {a_s.std():.4f}")
print(f"  shipped+geometry  AUC {a_g.mean():.4f} ± {a_g.std():.4f}")
lo,hi=np.percentile(d,[2.5,97.5])
from scipy.stats import wilcoxon
w=wilcoxon(a_g,a_s)
print(f"  paired difference {d.mean():+.4f}  95% range [{lo:+.4f}, {hi:+.4f}]  "
      f"wins {int((d>0).sum())}/50  Wilcoxon p={w.pvalue:.2e}")

json.dump({"auc_ens":float(roc_auc_score(y,p_ens)),
           "ci_ens":[float(x) for x in np.percentile(boot['ours: full ensemble'],[2.5,97.5])],
           "auc_base":float(roc_auc_score(y,p_base)),
           "ci_base":[float(x) for x in np.percentile(boot['baseline: shipped features'],[2.5,97.5])],
           "delta":float(diff_ens.mean()),
           "delta_ci":[float(x) for x in np.percentile(diff_ens,[2.5,97.5])]},
          open("/home/claude/ian/results/robustness.json","w"),indent=2)
np.save("/home/claude/ian/results/bootstrap_diff.npy",diff_ens)
print("\nsaved -> results/robustness.json")
