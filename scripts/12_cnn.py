"""Small CNN trained from scratch on the ROI image + corrected masks.

No pretrained weights (the weight host is unreachable in this environment), so
this is a from-scratch baseline. Three input configurations are compared:
  image      - the grey ROI only
  masks      - the two corrected anatomy masks only (pure geometry)
  image+masks- all three channels

Evaluated on the dataset's official held-out test split.
"""
import sys, time, json
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score, confusion_matrix, roc_curve
torch.set_num_threads(2); torch.manual_seed(0); np.random.seed(0)

d = np.load("/home/claude/ian/derived/arr_Train.npz"); Xtr, ytr = d["X"], d["y"]
d = np.load("/home/claude/ian/derived/arr_Test.npz");  Xte, yte = d["X"], d["y"]

# hold out 15% of train for early stopping, stratified
rng = np.random.RandomState(0); idx = rng.permutation(len(ytr))
n_val = int(0.15*len(ytr)); val_i, tr_i = idx[:n_val], idx[n_val:]

class Net(nn.Module):
    def __init__(self, cin):
        super().__init__()
        def blk(i, o): return nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(cin,16), blk(16,32), blk(32,64), blk(64,96))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(0.3), nn.Linear(96, 1))
    def forward(self, x): return self.head(self.f(x)).squeeze(1)

def augment(xb):
    if np.random.rand() < 0.5: xb = torch.flip(xb, [2])
    k = np.random.randint(-12, 13)
    if k:
        xb = torch.roll(xb, shifts=(np.random.randint(-8,9), np.random.randint(-8,9)), dims=(2,3))
    s = 1.0 + 0.12*np.random.randn()
    xb[:, 0] = torch.clamp(xb[:, 0]*s + 0.06*np.random.randn(), 0, 1)
    return xb

def run(name, chans, epochs=60):
    cin = len(chans)
    Xa = torch.tensor(Xtr[:, chans]); ya = torch.tensor(ytr, dtype=torch.float32)
    Xb = torch.tensor(Xte[:, chans]); yb = yte
    net = Net(cin)
    pos_w = torch.tensor([(ya[tr_i]==0).sum()/max((ya[tr_i]==1).sum(),1)])
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    best, best_state, bad = -1, None, 0
    t0 = time.time()
    for ep in range(epochs):
        net.train(); perm = np.random.permutation(tr_i)
        for i in range(0, len(perm), 32):
            b = perm[i:i+32]
            xb = augment(Xa[b].clone()); yy = ya[b]
            opt.zero_grad(); loss = lossf(net(xb), yy); loss.backward(); opt.step()
        sch.step()
        net.eval()
        with torch.no_grad():
            pv = torch.sigmoid(net(Xa[val_i])).numpy()
        a = roc_auc_score(ya[val_i].numpy(), pv)
        if a > best: best, best_state, bad = a, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else: bad += 1
        if ep % 10 == 0 or ep == epochs-1:
            print(f"    ep{ep:3d} val AUC {a:.4f} (best {best:.4f}) {time.time()-t0:.0f}s")
        if bad > 20: print(f"    early stop at ep{ep}"); break
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad():
        p = torch.sigmoid(net(Xb)).numpy()
    pr = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(yb, pr, labels=[0,1]).ravel()
    fpr, tpr, _ = roc_curve(yb, p)
    s90 = 1-fpr[np.argmax(tpr>=0.90)] if (tpr>=0.90).any() else 0
    s95 = 1-fpr[np.argmax(tpr>=0.95)] if (tpr>=0.95).any() else 0
    r = dict(featset=name, model="smallCNN", auc=roc_auc_score(yb,p),
             acc=(tp+tn)/len(yb), sens=tp/max(tp+fn,1), spec=tn/max(tn+fp,1),
             f1=2*tp/max(2*tp+fp+fn,1), spec_at_90sens=float(s90), spec_at_95sens=float(s95),
             val_auc=float(best))
    print(f"  -> {name}: test AUC {r['auc']:.4f} acc {r['acc']:.4f} "
          f"sens {r['sens']:.4f} spec {r['spec']:.4f} spec@90 {s90:.4f}")
    np.save(f"/home/claude/ian/results/cnn_probs_{name}.npy", p)
    return r

print("="*96); print("SMALL CNN FROM SCRATCH — official held-out test split"); print("="*96)
out = []
for nm, ch in [("image_only", [0]), ("masks_only", [1,2]), ("image+masks", [0,1,2])]:
    print(f"\n[{nm}]")
    out.append(run(nm, ch))
import pandas as pd
pd.DataFrame(out).to_csv("/home/claude/ian/results/cnn_results.csv", index=False)
print("\nsaved -> results/cnn_results.csv")
