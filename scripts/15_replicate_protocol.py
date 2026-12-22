"""Replicate the source paper's ACTUAL evaluation protocol.

From the paper's Methods:
  - "Thirty experiments were conducted for each configuration. In each
     experiment, random subsampling, specifically Monte Carlo cross-validation,
     was employed by randomly splitting the data into subsets."
  - ANN3 = entire dataset split 80% train / 20% test, irrespective of label.
  - ANN4/5/6 = ANN3 with the output threshold set to 0.75 / 0.70 / 0.65.
  - Model = MLP, training goal 0.001, adaptive LR init 0.01, up to 65,000 epochs.

So ANN6 is NOT evaluated on the official Train/Test folders. Our earlier
comparison was not like-for-like. This script fixes that.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import ShuffleSplit
from sklearn.metrics import confusion_matrix, roc_auc_score

root = "/home/claude/contact_raw/data"
tr = pd.read_excel(f"{root}/trainImageFeatures.xlsx")
te = pd.read_excel(f"{root}/testImageFeatures.xlsx")
F = ["Obscuration","Deflection","NarrowingRoots","NarrowingCanal","DiscontinuityCanal","CanalDeviation"]
allf = pd.concat([tr, te], ignore_index=True)
X, y = allf[F].values, allf.Class.values
print(f"whole dataset: {X.shape}, contact rate {y.mean():.4f}")
print("protocol: 30 Monte Carlo 80/20 splits over the WHOLE dataset (not the official folders)\n")

def run(hidden, etas, n=30, seed=0):
    ss = ShuffleSplit(n_splits=n, test_size=0.2, random_state=seed)
    acc = {e: [] for e in etas}; sen = {e: [] for e in etas}
    spe = {e: [] for e in etas}; f1 = {e: [] for e in etas}; aucs = []
    for i, (a, b) in enumerate(ss.split(X)):
        m = make_pipeline(StandardScaler(),
                          MLPClassifier(hidden_layer_sizes=hidden, max_iter=3000,
                                        learning_rate_init=0.01, learning_rate="adaptive",
                                        tol=1e-4, random_state=i, early_stopping=False))
        m.fit(X[a], y[a])
        p = m.predict_proba(X[b])[:, 1]
        aucs.append(roc_auc_score(y[b], p))
        for e in etas:
            pr = (p >= e).astype(int)
            tn, fp, fn, tp = confusion_matrix(y[b], pr, labels=[0,1]).ravel()
            acc[e].append((tp+tn)/len(b)); sen[e].append(tp/max(tp+fn,1))
            spe[e].append(tn/max(tn+fp,1)); f1[e].append(2*tp/max(2*tp+fp+fn,1))
    return acc, sen, spe, f1, aucs

PAPER = {0.50: ("ANN3", 88.10, 93.08, 97.39, 44.91),
         0.75: ("ANN4", 80.08, 86.48, 79.14, 84.29),
         0.70: ("ANN5", 83.08, 89.23, 87.07, 66.59),
         0.65: ("ANN6", 85.45, 90.76, 86.36, 81.92)}
etas = [0.50, 0.65, 0.70, 0.75]

for hidden in [(10,), (20,), (50,), (100, 50)]:
    acc, sen, spe, f1, aucs = run(hidden, etas)
    print("="*96)
    print(f"MLP hidden={hidden}   mean test AUC over 30 splits = {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
    print(f"{'threshold':>10}{'cfg':>7}{'our acc':>10}{'paper':>8}{'our F1':>10}{'paper':>8}"
          f"{'our SE':>10}{'paper':>8}{'our SP':>10}{'paper':>8}")
    for e in etas:
        nm, pa, pf, ps, pp = PAPER[e]
        print(f"{e:10.2f}{nm:>7}{np.mean(acc[e])*100:10.2f}{pa:8.2f}{np.mean(f1[e])*100:10.2f}{pf:8.2f}"
              f"{np.mean(sen[e])*100:10.2f}{ps:8.2f}{np.mean(spe[e])*100:10.2f}{pp:8.2f}")
    print()
