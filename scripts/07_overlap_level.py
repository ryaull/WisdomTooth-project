"""Some shipped masks appear to encode the molar/canal OVERLAP as a separate,
brighter level. Detect it with a much lower area threshold than before."""
import sys, os, glob, collections
import numpy as np, cv2, pandas as pd
root = sys.argv[1]

def levels(m, min_frac, merge=12):
    h = np.bincount(m.ravel(), minlength=256).astype(float)
    h = cv2.GaussianBlur(h.reshape(-1,1), (1,9), 0).ravel()
    picked = []
    for v in np.argsort(h)[::-1]:
        if h[v] < min_frac*m.size: break
        if all(abs(int(v)-p) > merge for p in picked): picked.append(int(v))
    return sorted(picked)

cnt = collections.Counter(); rows = []
for split in ["Train","Test"]:
    for p in sorted(glob.glob(os.path.join(root, split, f"{split} Labels v2", "*.jpg"))):
        num = int(os.path.splitext(os.path.basename(p))[0])
        m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        lv = levels(m, 0.002)          # 0.2% of pixels = ~103 px, not 1%
        cnt[len(lv)] += 1
        rows.append(dict(num=num, split=split, n_levels=len(lv), levels=str(tuple(lv))))
df = pd.DataFrame(rows)
print("="*78); print("LEVELS PER MASK AT A 0.2% AREA THRESHOLD")
print("  n_levels -> masks:", dict(sorted(cnt.items())))
print()
print("  most common level sets:")
for s, n in df.levels.value_counts().head(14).items(): print(f"    {s}: {n}")
print()
four = df[df.n_levels >= 4]
print(f"  masks with >=4 levels: {len(four)} ({len(four)/len(df)*100:.1f}%)")
print("\n  -> a 4th level is the molar/canal intersection, which a single-channel")
print("     mask can only represent by giving the overlap its own value.")
df.to_csv("/home/claude/ian/derived/level_detection_fine.csv", index=False)

# quick check: does the 4th level co-occur with Class==1 (contact)?
tr = pd.read_excel(f"{root}/trainImageFeatures.xlsx")[["ImageNum","Class"]].rename(columns={"ImageNum":"num"})
te = pd.read_excel(f"{root}/testImageFeatures.xlsx")[["ImageNum","Class"]].rename(columns={"ImageNum":"num"})
lab = pd.concat([tr,te])
mg = df.merge(lab, on="num")
print("\n" + "="*78); print("DOES THE 4th LEVEL PREDICT THE CONTACT LABEL?")
ct = pd.crosstab(mg.n_levels >= 4, mg.Class)
ct.index = ["<4 levels", ">=4 levels"]; ct.columns = ["Class 0 (no contact)", "Class 1 (contact)"]
print(ct.to_string())
r = ct.values
print(f"\n  P(contact | >=4 levels) = {r[1,1]/r[1].sum():.3f}")
print(f"  P(contact | <4 levels)  = {r[0,1]/r[0].sum():.3f}")
