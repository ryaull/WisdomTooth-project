"""Final comparison + clinical utility.

Combines the tabular features with the CNN output and expresses the result the
way the decision is actually made: at a sensitivity the clinic would accept,
how many CBCT referrals does the model avoid, and how many true contacts does
it miss?
"""
import warnings, json; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

root = "/home/claude/contact_raw/data"
tr = pd.read_excel(f"{root}/trainImageFeatures.xlsx"); tr["split"]="Train"
te = pd.read_excel(f"{root}/testImageFeatures.xlsx"); te["split"]="Test"
SHIP=["Obscuration","Deflection","NarrowingRoots","NarrowingCanal","DiscontinuityCanal","CanalDeviation"]
lab=pd.concat([tr,te])[["ImageNum","Class","split"]].rename(columns={"ImageNum":"num"})
ship=pd.concat([tr,te])[["ImageNum"]+SHIP].rename(columns={"ImageNum":"num"})
geo=pd.read_csv("/home/claude/ian/derived/geometry_v2.csv").drop(columns=["split"])
GEO=[c for c in geo.columns if c!="num"]
df=lab.merge(ship,on="num").merge(geo,on="num").sort_values(["split","num"])
trn,tst=df[df.split=="Train"].sort_values("num"),df[df.split=="Test"].sort_values("num")
ytr,yte=trn.Class.values,tst.Class.values
test_nums=np.load("/home/claude/ian/derived/arr_Test.npz")["nums"]
assert list(test_nums)==list(tst.num.values), "test ordering mismatch"

cnn={n:np.load(f"/home/claude/ian/results/cnn_probs_{n}.npy") for n in
     ["image_only","masks_only","image+masks"]}

def ev(y,p,name):
    fpr,tpr,_=roc_curve(y,p)
    pr=(p>=0.5).astype(int); tn,fp,fn,tp=confusion_matrix(y,pr,labels=[0,1]).ravel()
    g=lambda t: (1-fpr[np.argmax(tpr>=t)]) if (tpr>=t).any() else 0.0
    return dict(model=name,auc=roc_auc_score(y,p),acc=(tp+tn)/len(y),
                sens=tp/max(tp+fn,1),spec=tn/max(tn+fp,1),
                spec_at_85=g(.85),spec_at_90=g(.90),spec_at_95=g(.95))

rows=[]
mt=make_pipeline(SimpleImputer(),StandardScaler(),LogisticRegression(max_iter=4000)).fit(trn[SHIP+GEO],ytr)
p_tab=mt.predict_proba(tst[SHIP+GEO])[:,1]
rows.append(ev(yte,p_tab,"tabular (shipped+geometry), LogReg"))
mg=make_pipeline(SimpleImputer(),GradientBoostingClassifier(random_state=0)).fit(trn[SHIP+GEO],ytr)
p_gb=mg.predict_proba(tst[SHIP+GEO])[:,1]
rows.append(ev(yte,p_gb,"tabular (shipped+geometry), GradBoost"))
for n,p in cnn.items(): rows.append(ev(yte,p,f"CNN {n}"))
# rank-average ensembles
from scipy.stats import rankdata
r=lambda v: rankdata(v)/len(v)
p_ens=(r(p_tab)+r(cnn["image+masks"]))/2
rows.append(ev(yte,p_ens,"ENSEMBLE tabular + CNN(image+masks)"))
p_ens3=(r(p_tab)+r(cnn["image+masks"])+r(cnn["masks_only"]))/3
rows.append(ev(yte,p_ens3,"ENSEMBLE tabular + 2 CNNs"))

out=pd.DataFrame(rows).sort_values("auc",ascending=False)
print("="*112); print("FINAL COMPARISON — official held-out test split (n=444)"); print("="*112)
print(out.to_string(index=False,float_format=lambda v:f"{v:.4f}"))
out.to_csv("/home/claude/ian/results/final_comparison.csv",index=False)
np.save("/home/claude/ian/results/probs_ensemble.npy",p_ens)
np.save("/home/claude/ian/results/probs_tabular.npy",p_tab)

print("\n"+"="*112); print("CLINICAL UTILITY — what the best model would do in a clinic")
print("="*112)
best_p=p_ens if out.iloc[0].model.startswith("ENSEMBLE") else cnn["image+masks"]
best_nm=out.iloc[0].model
n_pos,n_neg=int((yte==1).sum()),int((yte==0).sum())
print(f"model: {best_nm}")
print(f"test set: {len(yte)} molars — {n_pos} true contact, {n_neg} true non-contact")
print(f"\ncurrent practice (refer everyone for CBCT): {len(yte)} scans, 0 missed contacts\n")
print(f"{'target sens':>12}{'threshold':>11}{'sens':>8}{'spec':>8}{'scans avoided':>15}{'% avoided':>11}{'contacts missed':>17}")
fpr,tpr,thr=roc_curve(yte,best_p)
for t in [0.99,0.98,0.95,0.90,0.85]:
    if not (tpr>=t).any(): continue
    i=np.argmax(tpr>=t); th=thr[i]
    pr=(best_p>=th).astype(int)
    tn,fp,fn,tp=confusion_matrix(yte,pr,labels=[0,1]).ravel()
    print(f"{t:12.2f}{th:11.4f}{tpr[i]:8.4f}{1-fpr[i]:8.4f}{tn:15d}{tn/len(yte)*100:10.1f}%{fn:17d}")
print("\n'scans avoided' = true non-contact molars the model would not send for CBCT.")
print("'contacts missed' = true contacts wrongly cleared. This is the number that matters.")

util=[]
for t in [0.99,0.98,0.95,0.90,0.85]:
    if not (tpr>=t).any(): continue
    i=np.argmax(tpr>=t); th=thr[i]
    pr=(best_p>=th).astype(int)
    tn,fp,fn,tp=confusion_matrix(yte,pr,labels=[0,1]).ravel()
    util.append(dict(target_sens=t,threshold=float(th),sens=float(tpr[i]),spec=float(1-fpr[i]),
                     scans_avoided=int(tn),pct_avoided=float(tn/len(yte)),contacts_missed=int(fn)))
pd.DataFrame(util).to_csv("/home/claude/ian/results/clinical_utility.csv",index=False)
json.dump({"best_model":best_nm,"best_auc":float(out.iloc[0].auc)},
          open("/home/claude/ian/results/headline.json","w"),indent=2)
print("\nsaved -> results/final_comparison.csv, results/clinical_utility.csv")
