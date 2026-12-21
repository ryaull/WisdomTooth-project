"""Cache images + corrected masks as numpy arrays, mirror-normalised."""
import os, glob
import numpy as np, cv2, pandas as pd
raw = "/home/claude/contact_raw/data"; mk = "/home/claude/ian/derived/masks_v2"
meta = pd.read_csv("/home/claude/ian/derived/mask_meta_v2.csv").set_index("num")
SZ = 112
for split in ["Train","Test"]:
    lab_df = pd.read_excel(f"{raw}/{'train' if split=='Train' else 'test'}ImageFeatures.xlsx").set_index("ImageNum")
    nums = sorted(int(os.path.splitext(os.path.basename(p))[0]) for p in glob.glob(f"{mk}/{split}/*.png"))
    X = np.zeros((len(nums), 3, SZ, SZ), np.float32); y = np.zeros(len(nums), np.int64)
    for i, n in enumerate(nums):
        img = cv2.imread(f"{raw}/{split}/{split} Images v2/{n}.jpg", cv2.IMREAD_GRAYSCALE)
        lab = cv2.imread(f"{mk}/{split}/{n}.png", cv2.IMREAD_GRAYSCALE)
        if bool(meta.loc[n,"flipped"]): img = img[:, ::-1].copy()
        img = cv2.resize(img, (SZ,SZ), interpolation=cv2.INTER_AREA).astype(np.float32)/255.
        lab = cv2.resize(lab, (SZ,SZ), interpolation=cv2.INTER_NEAREST)
        X[i,0] = img
        X[i,1] = ((lab==1)|(lab==3)).astype(np.float32)   # molar
        X[i,2] = ((lab==2)|(lab==3)).astype(np.float32)   # canal
        y[i] = int(lab_df.loc[n,"Class"])
    np.savez_compressed(f"/home/claude/ian/derived/arr_{split}.npz", X=X, y=y, nums=np.array(nums))
    print(f"{split}: X{X.shape} y mean {y.mean():.3f} -> arr_{split}.npz")
