"""How much does the CNN result move with the random seed?"""
import numpy as np, torch, torch.nn as nn, time, json
from sklearn.metrics import roc_auc_score, confusion_matrix
torch.set_num_threads(2)
d=np.load("/home/claude/ian/derived/arr_Train.npz"); Xtr,ytr=d["X"],d["y"]
d=np.load("/home/claude/ian/derived/arr_Test.npz");  Xte,yte=d["X"],d["y"]
class Net(nn.Module):
    def __init__(s,cin):
        super().__init__()
        def blk(i,o): return nn.Sequential(nn.Conv2d(i,o,3,padding=1,bias=False),nn.BatchNorm2d(o),
            nn.ReLU(True),nn.Conv2d(o,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.ReLU(True),nn.MaxPool2d(2))
        s.f=nn.Sequential(blk(cin,16),blk(16,32),blk(32,64),blk(64,96))
        s.h=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(0.3),nn.Linear(96,1))
    def forward(s,x): return s.h(s.f(x)).squeeze(1)
res=[]
for seed in [1,2,3,4]:
    torch.manual_seed(seed); np.random.seed(seed)
    rng=np.random.RandomState(seed); idx=rng.permutation(len(ytr)); nv=int(.15*len(ytr))
    vi,ti=idx[:nv],idx[nv:]
    Xa=torch.tensor(Xtr); ya=torch.tensor(ytr,dtype=torch.float32); Xb=torch.tensor(Xte)
    net=Net(3); opt=torch.optim.AdamW(net.parameters(),lr=2e-3,weight_decay=1e-4)
    E=45; sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,E)
    lf=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(ya[ti]==0).sum()/max((ya[ti]==1).sum(),1)]))
    best,bs,bad=-1,None,0; t0=time.time()
    for ep in range(E):
        net.train(); perm=np.random.permutation(ti)
        for i in range(0,len(perm),32):
            b=perm[i:i+32]; xb=Xa[b].clone()
            if np.random.rand()<.5: xb=torch.flip(xb,[2])
            xb=torch.roll(xb,shifts=(np.random.randint(-8,9),np.random.randint(-8,9)),dims=(2,3))
            xb[:,0]=torch.clamp(xb[:,0]*(1+.12*np.random.randn())+.06*np.random.randn(),0,1)
            opt.zero_grad(); lf(net(xb),ya[b]).backward(); opt.step()
        sch.step(); net.eval()
        with torch.no_grad(): a=roc_auc_score(ya[vi].numpy(),torch.sigmoid(net(Xa[vi])).numpy())
        if a>best: best,bs,bad=a,{k:v.clone() for k,v in net.state_dict().items()},0
        else: bad+=1
        if bad>15: break
    net.load_state_dict(bs); net.eval()
    with torch.no_grad(): p=torch.sigmoid(net(Xb)).numpy()
    pr=(p>=.5).astype(int); tn,fp,fn,tp=confusion_matrix(yte,pr,labels=[0,1]).ravel()
    r=dict(seed=seed,auc=float(roc_auc_score(yte,p)),acc=float((tp+tn)/len(yte)),
           sens=float(tp/max(tp+fn,1)),spec=float(tn/max(tn+fp,1)),secs=int(time.time()-t0))
    print(f"seed {seed}: test AUC {r['auc']:.4f} acc {r['acc']:.4f} sens {r['sens']:.4f} spec {r['spec']:.4f} ({r['secs']}s)",flush=True)
    np.save(f"/home/claude/ian/results/cnn_seed{seed}.npy",p); res.append(r)
a=np.array([r["auc"] for r in res])
print(f"\nAUC across {len(a)} seeds: mean {a.mean():.4f} sd {a.std():.4f} min {a.min():.4f} max {a.max():.4f}",flush=True)
json.dump(res,open("/home/claude/ian/results/cnn_seeds.json","w"),indent=2)
