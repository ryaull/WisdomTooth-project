"""Check whether 'structure A' (lower grey) means the same anatomy in every
encoding group.  The third molar is a compact blob, usually higher in the ROI;
the mandibular canal is an elongated tube, usually lower.  If the rank order is
semantically consistent, A and B should have stable shape/position statistics
across the different encoding groups."""
import sys, os, glob, collections
import numpy as np, cv2, pandas as pd

raw_root, clean_root = sys.argv[1], sys.argv[2]

def detect_levels(m, min_frac=0.01, merge=12):
    h = np.bincount(m.ravel(), minlength=256).astype(float)
    h = cv2.GaussianBlur(h.reshape(-1,1), (1,9), 0).ravel()
    picked = []
    for v in np.argsort(h)[::-1]:
        if h[v] < min_frac*m.size: break
        if all(abs(int(v)-p) > merge for p in picked): picked.append(int(v))
    return sorted(picked)

def descr(mask):
    ys, xs = np.nonzero(mask)
    if ys.size < 20: return None
    cy, cx = ys.mean()/mask.shape[0], xs.mean()/mask.shape[1]
    cnts,_ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c); per = cv2.arcLength(c, True)
    circ = 4*np.pi*area/(per**2) if per > 0 else 0
    if len(c) >= 5:
        (_,_), (MA, ma), _ = cv2.fitEllipse(c)
        elong = max(MA, ma)/max(min(MA, ma), 1e-6)
    else:
        elong = 1.0
    return dict(cy=cy, cx=cx, area=mask.sum()/mask.size, circ=circ, elong=elong)

rows = []
for split in ["Train", "Test"]:
    for p in sorted(glob.glob(os.path.join(raw_root, split, f"{split} Labels v2", "*.jpg"))):
        num = int(os.path.splitext(os.path.basename(p))[0])
        lv = tuple(detect_levels(cv2.imread(p, cv2.IMREAD_GRAYSCALE)))
        lab = cv2.imread(os.path.join(clean_root, split, f"{num}.png"), cv2.IMREAD_GRAYSCALE)
        for k, nm in [(1, "A"), (2, "B")]:
            d = descr(lab == k)
            if d: rows.append(dict(num=num, split=split, enc=str(lv), struct=nm, **d))
df = pd.DataFrame(rows)
df.to_csv("/home/claude/ian/derived/label_semantics.csv", index=False)

print("="*78); print("SHAPE / POSITION OF STRUCTURE A vs B, BY ENCODING GROUP")
print("  cy = vertical centre (0=top, 1=bottom) | elong = elongation | circ = circularity\n")
big = df.enc.value_counts()
for enc in big[big >= 80].index:
    sub = df[df.enc == enc]
    g = sub.groupby("struct")[["cy","cx","area","circ","elong"]].median()
    print(f"  encoding {enc}  (n={len(sub)//2} masks)")
    print("   ", g.round(3).to_dict("index"))
print()
print("="*78); print("VERDICT")
piv = df[df.enc.isin(big[big>=80].index)].groupby(["enc","struct"])["cy"].median().unstack()
print(piv.round(3).to_string())
print()
higher = (piv["A"] < piv["B"])
print("  Is structure A always ABOVE structure B?  ", dict(higher))
if higher.all() or (~higher).all():
    print("  -> ordering is CONSISTENT across encodings. Rank-based labelling is safe.")
else:
    print("  -> ordering FLIPS between encodings. Must assign anatomy by geometry, not rank.")
piv2 = df[df.enc.isin(big[big>=80].index)].groupby(["enc","struct"])["elong"].median().unstack()
print("\n  elongation (canal should be the more elongated structure):")
print(piv2.round(2).to_string())
