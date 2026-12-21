"""Geometry features v2 — using the overlap-aware masks.

Labels: 0 bg, 1 molar-only, 2 canal-only, 3 overlap.
Full molar = 1|3 ; full canal = 2|3.
Every feature here is something you can point at on the image.
"""
import sys, os, glob
import numpy as np, cv2, pandas as pd
from scipy import ndimage

mask_root, raw_root, out_csv = sys.argv[1], sys.argv[2], sys.argv[3]
K3 = np.ones((3, 3), np.uint8)
meta = pd.read_csv("/home/claude/ian/derived/mask_meta_v2.csv").set_index("num")

def F(lab, img):
    molar = (lab == 1) | (lab == 3)
    canal = (lab == 2) | (lab == 3)
    ov    = (lab == 3)
    H, W = lab.shape; N = lab.size
    f = {}
    am, ac, ao = molar.sum(), canal.sum(), ov.sum()
    f["molar_area"], f["canal_area"] = am/N, ac/N
    f["overlap_area"] = ao/N
    f["has_overlap"] = float(ao > 0)
    f["overlap_frac_of_molar"] = ao/max(am, 1)
    f["overlap_frac_of_canal"] = ao/max(ac, 1)
    f["area_ratio"] = am/max(ac, 1)
    f["iou"] = ao/max((molar | canal).sum(), 1)

    mo, co = (lab == 1), (lab == 2)          # exclusive parts
    dt_c = ndimage.distance_transform_edt(~canal)
    dt_m = ndimage.distance_transform_edt(~molar)
    f["min_dist"] = 0.0 if ao else (float(dt_c[molar].min()) if am else np.nan)
    f["mean_dist"] = float(dt_c[mo].mean()) if mo.sum() else 0.0
    for r in (2, 4, 8):
        f[f"frac_molar_within{r}"] = float((dt_c[molar] <= r).mean()) if am else np.nan

    md = cv2.dilate(molar.astype(np.uint8), K3).astype(bool)
    cd = cv2.dilate(canal.astype(np.uint8), K3).astype(bool)
    contact = md & cd
    f["contact_px"] = contact.sum()/N
    cnts = cv2.findContours(molar.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    per_m = cv2.arcLength(max(cnts, key=cv2.contourArea), True) if cnts else 1
    cnts = cv2.findContours(canal.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    per_c = cv2.arcLength(max(cnts, key=cv2.contourArea), True) if cnts else 1
    f["contact_per_molar_perim"] = contact.sum()/max(per_m, 1)
    f["contact_per_canal_perim"] = contact.sum()/max(per_c, 1)

    ys_m, xs_m = np.nonzero(molar); ys_c, xs_c = np.nonzero(canal)
    if am and ac:
        f["molar_cy"], f["canal_cy"] = ys_m.mean()/H, ys_c.mean()/H
        f["dy_centroids"] = (ys_c.mean()-ys_m.mean())/H
        f["dx_centroids"] = (xs_c.mean()-xs_m.mean())/W
        f["centroid_dist"] = np.hypot(ys_c.mean()-ys_m.mean(), xs_c.mean()-xs_m.mean())/H
        rm = np.zeros(H, bool); rm[np.unique(ys_m)] = True
        rc = np.zeros(H, bool); rc[np.unique(ys_c)] = True
        f["row_overlap_frac"] = (rm & rc).sum()/max(rm.sum(), 1)
        y0, y1 = ys_m.min(), ys_m.max()
        f["molar_height"] = (y1-y0)/H
        apex = molar.copy(); apex[: int(y0+0.66*(y1-y0)), :] = False
        if apex.sum():
            f["apex_min_dist"] = 0.0 if (apex & ov).sum() else float(dt_c[apex].min())
            f["apex_overlap_frac"] = (apex & ov).sum()/apex.sum()
            f["apex_within4"] = float((dt_c[apex] <= 4).mean())
        if ao:
            ys_o = np.nonzero(ov)[0]
            f["overlap_cy_rel_molar"] = (ys_o.mean()-y0)/max(y1-y0, 1)
            f["overlap_height"] = (ys_o.max()-ys_o.min())/H
    if ac:
        cols = np.unique(xs_c)
        w = np.array([canal[:, c].sum() for c in cols], float)
        f["canal_width_mean"] = w.mean()/H
        f["canal_width_min"] = w.min()/H
        f["canal_width_cv"] = w.std()/max(w.mean(), 1e-6)
        f["canal_width_ratio"] = w.min()/max(w.mean(), 1e-6)
        ctr = np.array([np.nonzero(canal[:, c])[0].mean() for c in cols])
        if len(ctr) > 4:
            t = np.arange(len(ctr)); pf = np.polyfit(t, ctr, 1)
            f["canal_slope"] = float(pf[0])
            f["canal_nonlinearity"] = float(np.abs(ctr-np.polyval(pf, t)).mean()/H)
            f["canal_path_range"] = float((ctr.max()-ctr.min())/H)
    if img is not None:
        g = img.astype(np.float32)
        if am: f["molar_mean_grey"], f["molar_std_grey"] = float(g[molar].mean()), float(g[molar].std())
        if ac: f["canal_mean_grey"] = float(g[canal].mean())
        if ao: f["overlap_mean_grey"] = float(g[ov].mean())
        if am:
            y0, y1 = ys_m.min(), ys_m.max()
            ap = molar.copy(); ap[: int(y0+0.66*(y1-y0)), :] = False
            cr = molar.copy(); cr[int(y0+0.5*(y1-y0)) :, :] = False
            if ap.sum() > 10 and cr.sum() > 10:
                f["apical_minus_coronal_grey"] = float(g[ap].mean()-g[cr].mean())
        if contact.sum() > 10:
            f["contact_mean_grey"] = float(g[contact].mean())
    return f

rows = []
for split in ["Train", "Test"]:
    for p in sorted(glob.glob(os.path.join(mask_root, split, "*.png"))):
        num = int(os.path.splitext(os.path.basename(p))[0])
        lab = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        img = cv2.imread(os.path.join(raw_root, split, f"{split} Images v2", f"{num}.jpg"),
                         cv2.IMREAD_GRAYSCALE)
        if img is not None and bool(meta.loc[num, "flipped"]): img = img[:, ::-1].copy()
        rows.append(dict(num=num, split=split, **F(lab, img)))
df = pd.DataFrame(rows); df.to_csv(out_csv, index=False)
print(f"wrote {df.shape[0]} x {df.shape[1]} -> {out_csv}")
print(f"features ({df.shape[1]-2}):", [c for c in df.columns if c not in ("num","split")])
print("\nNaN counts:", {k:int(v) for k,v in df.isna().sum().items() if v})
