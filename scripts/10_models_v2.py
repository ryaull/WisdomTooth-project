import warnings, json; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, confusion_matrix, roc_curve
from sklearn.model_selection import StratifiedShuffleSplit

root = "/home/claude/contact_raw/data"
tr = pd.read_excel(f"{root}/trainImageFeatures.xlsx"); tr["split"]="Train"
te = pd.read_excel(f"{root}/testImageFeatures.xlsx"); te["split"]="Test"
SHIP = ["Obscuration","Deflection","NarrowingRoots","NarrowingCanal","DiscontinuityCanal","CanalDeviation"]
lab  = pd.concat([tr,te])[["ImageNum","Class","split"]].rename(columns={"ImageNum":"num"})
ship = pd.concat([tr,te])[["ImageNum"]+SHIP].rename(columns={"ImageNum":"num"})
geo  = pd.read_csv("/home/claude/ian/derived/geometry_v2.csv").drop(columns=["split"])
GEO  = [c for c in geo.columns if c!="num"]
df = lab.merge(ship,on="num").merge(geo,on="num")
trn, tst = df[df.split=="Train"], df[df.split=="Test"]
ytr, yte = trn.Class.values, tst.Class.values

def mets(y,p,t=0.5):
    pr=(p>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,pr,labels=[0,1]).ravel()
    return dict(acc=(tp+tn)/len(y), sens=tp/max(tp+fn,1), spec=tn/max(tn+fp,1),
                f1=2*tp/max(2*tp+fp+fn,1), auc=roc_auc_score(y,p))
def spec_at(y,p,target):
    fpr,tpr,_=roc_curve(y,p); ok=tpr>=target
    return (1-fpr[np.argmax(ok)]) if ok.any() else 0.0

M = {"LogReg": lambda: make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=4000)),
     "RandomForest": lambda: make_pipeline(SimpleImputer(), RandomForestClassifier(n_estimators=700, min_samples_leaf=2, random_state=0, n_jobs=2)),
     "ExtraTrees": lambda: make_pipeline(SimpleImputer(), ExtraTreesClassifier(n_estimators=700, min_samples_leaf=2, random_state=0, n_jobs=2)),
     "GradBoost": lambda: make_pipeline(SimpleImputer(), GradientBoostingClassifier(random_state=0))}
SETS = {"shipped(6)":SHIP, "geometry_v2(41)":GEO, "shipped+geometry_v2":SHIP+GEO}

print("="*104); print("OFFICIAL HELD-OUT TEST SPLIT — geometry v2 (overlap-aware)")
print("="*104)
print(f"{'features':<22}{'model':<14}{'AUC':>8}{'acc':>8}{'sens':>8}{'spec':>8}{'F1':>8}{'spec@90':>9}{'spec@95':>9}")
res=[]
for sn,cols in SETS.items():
    for mn,mk in M.items():
        m=mk().fit(trn[cols],ytr); p=m.predict_proba(tst[cols])[:,1]
        mt=mets(yte,p); s90,s95=spec_at(yte,p,.90),spec_at(yte,p,.95)
        res.append(dict(featset=sn,model=mn,**mt,spec_at_90sens=s90,spec_at_95sens=s95))
        print(f"{sn:<22}{mn:<14}{mt['auc']:8.4f}{mt['acc']:8.4f}{mt['sens']:8.4f}{mt['spec']:8.4f}"
              f"{mt['f1']:8.4f}{s90:9.4f}{s95:9.4f}")
pd.DataFrame(res).to_csv("/home/claude/ian/results/official_split_v2.csv",index=False)
print(f"\n  majority-class accuracy = {max(yte.mean(),1-yte.mean()):.4f}")
print(f"  paper's reported best   = acc 0.8545  sens 0.8636  spec 0.8192")

print("\n"+"="*104); print("30 REPEATED RANDOM 80/20 SPLITS (the paper's stated protocol)")
print("="*104)
print(f"{'features':<22}{'model':<14}{'AUC':>17}{'acc':>17}{'sens':>17}{'spec':>17}")
sss=StratifiedShuffleSplit(n_splits=30,test_size=0.2,random_state=0); res2=[]
for sn,cols in SETS.items():
    for mn,mk in M.items():
        a,b,c_,d=[],[],[],[]
        for i,j in sss.split(df[cols],df.Class):
            mm=mk().fit(df.iloc[i][cols],df.Class.values[i])
            p=mm.predict_proba(df.iloc[j][cols])[:,1]; t=mets(df.Class.values[j],p)
            a.append(t["auc"]);b.append(t["acc"]);c_.append(t["sens"]);d.append(t["spec"])
        res2.append(dict(featset=sn,model=mn,auc=np.mean(a),auc_sd=np.std(a),acc=np.mean(b),acc_sd=np.std(b),
                         sens=np.mean(c_),sens_sd=np.std(c_),spec=np.mean(d),spec_sd=np.std(d)))
        print(f"{sn:<22}{mn:<14}{np.mean(a):9.4f}±{np.std(a):.3f}{np.mean(b):10.4f}±{np.std(b):.3f}"
              f"{np.mean(c_):10.4f}±{np.std(c_):.3f}{np.mean(d):10.4f}±{np.std(d):.3f}")
pd.DataFrame(res2).to_csv("/home/claude/ian/results/repeated_splits_v2.csv",index=False)

print("\n"+"="*104); print("SINGLE-FEATURE AUC (official test) — top 20")
print("="*104)
sg={}
for c in SHIP+GEO:
    v=tst[c].values.astype(float)
    if np.all(np.isnan(v)) or np.nanstd(v)==0: continue
    v=np.nan_to_num(v,nan=np.nanmedian(v))
    a=roc_auc_score(yte,v); sg[c]=max(a,1-a)
s=pd.Series(sg).sort_values(ascending=False); print(s.head(20).round(4).to_string())
s.to_csv("/home/claude/ian/results/single_feature_auc_v2.csv")

print("\n"+"="*104); print("PERMUTATION IMPORTANCE — best model")
print("="*104)
from sklearn.inspection import permutation_importance
best=max(res,key=lambda r:r["auc"]); cols=SETS[best["featset"]]
m=M[best["model"]]().fit(trn[cols],ytr)
pi=permutation_importance(m,tst[cols],yte,n_repeats=20,random_state=0,scoring="roc_auc",n_jobs=2)
imp=pd.Series(pi.importances_mean,index=cols).sort_values(ascending=False)
print(f"best: {best['featset']} / {best['model']}  AUC {best['auc']:.4f}\n")
print(imp.head(18).round(4).to_string()); imp.to_csv("/home/claude/ian/results/feature_importance_v2.csv")
json.dump({"best":best}, open("/home/claude/ian/results/best_v2.json","w"), indent=2, default=float)
