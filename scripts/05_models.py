import sys, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, confusion_matrix, roc_curve

root = "/home/claude/contact_raw/data"
tr = pd.read_excel(f"{root}/trainImageFeatures.xlsx"); tr["split"] = "Train"
te = pd.read_excel(f"{root}/testImageFeatures.xlsx");  te["split"] = "Test"
lab = pd.concat([tr, te])[["ImageNum", "Class", "split"]].rename(columns={"ImageNum": "num"})
SHIP = ["Obscuration","Deflection","NarrowingRoots","NarrowingCanal","DiscontinuityCanal","CanalDeviation"]
ship = pd.concat([tr, te])[["ImageNum"]+SHIP].rename(columns={"ImageNum":"num"})
geo = pd.read_csv("/home/claude/ian/derived/geometry_features.csv").drop(columns=["split"])
GEO = [c for c in geo.columns if c != "num"]
df = lab.merge(ship, on="num").merge(geo, on="num")
print(f"merged: {df.shape}  train={len(df[df.split=='Train'])} test={len(df[df.split=='Test'])}")

def metrics(y, p, thr=0.5):
    pr = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0,1]).ravel()
    sens = tp/max(tp+fn,1); spec = tn/max(tn+fp,1)
    return dict(acc=(tp+tn)/len(y), sens=sens, spec=spec,
                f1=2*tp/max(2*tp+fp+fn,1), auc=roc_auc_score(y,p))

def spec_at_sens(y, p, target=0.95):
    fpr, tpr, thr = roc_curve(y, p)
    ok = tpr >= target
    if not ok.any(): return 0.0, 1.0
    i = np.argmax(ok)
    return 1-fpr[i], thr[i]

MODELS = {
 "LogReg": lambda: make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=4000, C=1.0)),
 "RandomForest": lambda: make_pipeline(SimpleImputer(), RandomForestClassifier(n_estimators=600, min_samples_leaf=2, random_state=0, n_jobs=2)),
 "ExtraTrees": lambda: make_pipeline(SimpleImputer(), ExtraTreesClassifier(n_estimators=600, min_samples_leaf=2, random_state=0, n_jobs=2)),
 "GradBoost": lambda: make_pipeline(SimpleImputer(), GradientBoostingClassifier(random_state=0)),
}
SETS = {"shipped(6)": SHIP, "geometry(36)": GEO, "shipped+geometry": SHIP+GEO}

trn, tst = df[df.split=="Train"], df[df.split=="Test"]
ytr, yte = trn.Class.values, tst.Class.values
print(f"\nmajority-class accuracy on official test = {max(yte.mean(),1-yte.mean()):.4f}\n")
print("="*96)
print("OFFICIAL HELD-OUT TEST SPLIT (train on 1034, test on 444)")
print("="*96)
print(f"{'features':<18}{'model':<14}{'AUC':>7}{'acc':>8}{'sens':>8}{'spec':>8}{'F1':>8}{'spec@95sens':>13}")
res = []
for sname, cols in SETS.items():
    for mname, mk in MODELS.items():
        m = mk().fit(trn[cols], ytr)
        p = m.predict_proba(tst[cols])[:,1]
        mt = metrics(yte, p); s95, _ = spec_at_sens(yte, p, 0.95)
        res.append(dict(featset=sname, model=mname, **mt, spec_at_95sens=s95))
        print(f"{sname:<18}{mname:<14}{mt['auc']:7.4f}{mt['acc']:8.4f}{mt['sens']:8.4f}"
              f"{mt['spec']:8.4f}{mt['f1']:8.4f}{s95:13.4f}")
pd.DataFrame(res).to_csv("/home/claude/ian/results/official_split.csv", index=False)

print("\n" + "="*96)
print("REPRODUCIBILITY CHECK: same models, 30 REPEATED RANDOM 80/20 SPLITS")
print("(the paper reports 'mean of 30 experiments'; if its 85% came from random")
print(" resplits rather than the official test set, these numbers will be higher)")
print("="*96)
from sklearn.model_selection import StratifiedShuffleSplit
X_all = df; y_all = df.Class.values
sss = StratifiedShuffleSplit(n_splits=30, test_size=0.2, random_state=0)
print(f"{'features':<18}{'model':<14}{'AUC':>16}{'acc':>16}{'sens':>16}{'spec':>16}")
res2 = []
for sname, cols in SETS.items():
    for mname, mk in MODELS.items():
        accs, aucs, sens_, spec_ = [], [], [], []
        for itr, ite in sss.split(X_all[cols], y_all):
            m = mk().fit(X_all.iloc[itr][cols], y_all[itr])
            p = m.predict_proba(X_all.iloc[ite][cols])[:,1]
            mt = metrics(y_all[ite], p)
            accs.append(mt["acc"]); aucs.append(mt["auc"]); sens_.append(mt["sens"]); spec_.append(mt["spec"])
        row = dict(featset=sname, model=mname,
                   auc=np.mean(aucs), auc_sd=np.std(aucs), acc=np.mean(accs), acc_sd=np.std(accs),
                   sens=np.mean(sens_), sens_sd=np.std(sens_), spec=np.mean(spec_), spec_sd=np.std(spec_))
        res2.append(row)
        print(f"{sname:<18}{mname:<14}"
              f"{np.mean(aucs):8.4f}±{np.std(aucs):.3f}{np.mean(accs):9.4f}±{np.std(accs):.3f}"
              f"{np.mean(sens_):9.4f}±{np.std(sens_):.3f}{np.mean(spec_):9.4f}±{np.std(spec_):.3f}")
pd.DataFrame(res2).to_csv("/home/claude/ian/results/repeated_random_splits.csv", index=False)

print("\n" + "="*96); print("TOP GEOMETRY FEATURES (permutation importance, best model on official split)")
print("="*96)
from sklearn.inspection import permutation_importance
best = max(res, key=lambda r: r["auc"])
cols = SETS[best["featset"]]
m = MODELS[best["model"]]().fit(trn[cols], ytr)
pi = permutation_importance(m, tst[cols], yte, n_repeats=15, random_state=0, scoring="roc_auc", n_jobs=2)
imp = pd.Series(pi.importances_mean, index=cols).sort_values(ascending=False)
print(f"best: {best['featset']} / {best['model']}  (test AUC {best['auc']:.4f})\n")
print(imp.head(15).round(4).to_string())
imp.to_csv("/home/claude/ian/results/feature_importance.csv")

print("\n" + "="*96); print("SINGLE-FEATURE AUCs (official test), top 15")
print("="*96)
singles = {}
for c in SHIP+GEO:
    v = tst[c].values.astype(float)
    if np.isnan(v).any(): v = np.nan_to_num(v, nan=np.nanmedian(v))
    if np.std(v) == 0: continue
    a = roc_auc_score(yte, v); singles[c] = max(a, 1-a)
s = pd.Series(singles).sort_values(ascending=False)
print(s.head(15).round(4).to_string())
s.to_csv("/home/claude/ian/results/single_feature_auc.csv")
