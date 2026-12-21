"""Derive interpretable geometric features from the anatomy-corrected masks.

Everything here is measurable and explainable to a clinician: how much of the
root sits over the canal, how long the shared boundary is, how far apart the
structures are, where the contact sits along the root.
"""
import sys, os, glob
import numpy as np, cv2, pandas as pd
from scipy import ndimage

anat_root, raw_root, out_csv = sys.argv[1], sys.argv[2], sys.argv[3]
K3 = np.ones((3, 3), np.uint8)

def feats(lab, img):
    molar = (lab == 1); canal = (lab == 2)
    H, W = lab.shape
    f = {}
    am, ac = molar.sum(), canal.sum()
    f["molar_area"] = am / lab.size
    f["canal_area"] = ac / lab.size
    f["area_ratio"] = am / max(ac, 1)

    # --- distance between the two structures -------------------------------
    dt_canal = ndimage.distance_transform_edt(~canal)
    dt_molar = ndimage.distance_transform_edt(~molar)
    f["min_dist"] = float(dt_canal[molar].min()) if am else np.nan
    f["mean_dist_molar_to_canal"] = float(dt_canal[molar].mean()) if am else np.nan
    # how much of the molar lies within 3 / 6 px of the canal
    f["frac_molar_within3"] = float((dt_canal[molar] <= 3).mean()) if am else np.nan
    f["frac_molar_within6"] = float((dt_canal[molar] <= 6).mean()) if am else np.nan

    # --- shared boundary ----------------------------------------------------
    md = cv2.dilate(molar.astype(np.uint8), K3).astype(bool)
    cd = cv2.dilate(canal.astype(np.uint8), K3).astype(bool)
    contact = md & cd
    f["contact_px"] = int(contact.sum())
    per_m = cv2.arcLength(max(cv2.findContours(molar.astype(np.uint8), cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea), True) if am else 1
    per_c = cv2.arcLength(max(cv2.findContours(canal.astype(np.uint8), cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea), True) if ac else 1
    f["contact_frac_of_molar_perim"] = contact.sum() / max(per_m, 1)
    f["contact_frac_of_canal_perim"] = contact.sum() / max(per_c, 1)

    # --- vertical relationship (apical overlap) -----------------------------
    ys_m, xs_m = np.nonzero(molar); ys_c, xs_c = np.nonzero(canal)
    if am and ac:
        f["molar_cy"] = ys_m.mean()/H; f["canal_cy"] = ys_c.mean()/H
        f["molar_cx"] = xs_m.mean()/W; f["canal_cx"] = xs_c.mean()/W
        f["dy_centroids"] = (ys_c.mean() - ys_m.mean())/H
        f["dx_centroids"] = (xs_c.mean() - xs_m.mean())/W
        f["centroid_dist"] = np.hypot(ys_c.mean()-ys_m.mean(), xs_c.mean()-xs_m.mean())/H
        # vertical band overlap: rows where both exist
        rm = np.zeros(H, bool); rm[np.unique(ys_m)] = True
        rc = np.zeros(H, bool); rc[np.unique(ys_c)] = True
        f["row_overlap_frac"] = (rm & rc).sum() / max(rm.sum(), 1)
        cm = np.zeros(W, bool); cm[np.unique(xs_m)] = True
        cc = np.zeros(W, bool); cc[np.unique(xs_c)] = True
        f["col_overlap_frac"] = (cm & cc).sum() / max(cm.sum(), 1)
        # apical third of the molar = lowest third of its rows
        y0, y1 = ys_m.min(), ys_m.max()
        apex = molar.copy(); apex[: int(y0 + 0.66*(y1-y0)), :] = False
        f["apex_min_dist"] = float(dt_canal[apex].min()) if apex.sum() else np.nan
        f["apex_frac_within3"] = float((dt_canal[apex] <= 3).mean()) if apex.sum() else np.nan
        f["apex_area_frac"] = apex.sum()/max(am, 1)
    # --- canal shape near the molar (narrowing / deviation proxies) ---------
    if ac:
        cols = np.unique(xs_c)
        widths = np.array([canal[:, c].sum() for c in cols], float)
        f["canal_width_mean"] = widths.mean()
        f["canal_width_min"] = widths.min()
        f["canal_width_cv"] = widths.std()/max(widths.mean(), 1e-6)
        f["canal_width_ratio"] = widths.min()/max(widths.mean(), 1e-6)
        # vertical path of the canal -> curvature / deviation
        centres = np.array([np.nonzero(canal[:, c])[0].mean() for c in cols])
        if len(centres) > 4:
            f["canal_path_std"] = float(centres.std()/H)
            f["canal_path_range"] = float((centres.max()-centres.min())/H)
            slope = np.polyfit(np.arange(len(centres)), centres, 1)[0]
            resid = centres - np.polyval(np.polyfit(np.arange(len(centres)), centres, 1), np.arange(len(centres)))
            f["canal_slope"] = float(slope)
            f["canal_nonlinearity"] = float(np.abs(resid).mean()/H)
    # --- image intensity inside the structures (darkening of the root) ------
    if img is not None:
        g = img.astype(np.float32)
        if am:
            f["molar_mean_grey"] = float(g[molar].mean())
            f["molar_std_grey"] = float(g[molar].std())
        if ac:
            f["canal_mean_grey"] = float(g[canal].mean())
        if contact.sum() > 10:
            f["contact_mean_grey"] = float(g[contact].mean())
            f["contact_grey_vs_molar"] = f.get("contact_mean_grey", 0) - f.get("molar_mean_grey", 0)
        # darkening: apical molar grey vs coronal molar grey
        if am:
            y0, y1 = ys_m.min(), ys_m.max()
            ap = molar.copy(); ap[: int(y0 + 0.66*(y1-y0)), :] = False
            co = molar.copy(); co[int(y0 + 0.5*(y1-y0)) :, :] = False
            if ap.sum() > 10 and co.sum() > 10:
                f["apical_vs_coronal_grey"] = float(g[ap].mean() - g[co].mean())
    return f

rows = []
for split in ["Train", "Test"]:
    for p in sorted(glob.glob(os.path.join(anat_root, split, "*.png"))):
        num = int(os.path.splitext(os.path.basename(p))[0])
        lab = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        img = cv2.imread(os.path.join(raw_root, split, f"{split} Images v2", f"{num}.jpg"),
                         cv2.IMREAD_GRAYSCALE)
        # the mask was mirrored during anatomy assignment; mirror the image the same way
        anat = pd.read_csv("/home/claude/ian/derived/anatomy_assignment.csv")
        rows.append(dict(num=num, split=split, **feats(lab, img)))
df = pd.DataFrame(rows)
# re-apply the mirror flag to the image-derived values by recomputing with flipped img
anat = pd.read_csv("/home/claude/ian/derived/anatomy_assignment.csv").set_index("num")
fix = []
for split in ["Train", "Test"]:
    for p in sorted(glob.glob(os.path.join(anat_root, split, "*.png"))):
        num = int(os.path.splitext(os.path.basename(p))[0])
        lab = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        img = cv2.imread(os.path.join(raw_root, split, f"{split} Images v2", f"{num}.jpg"),
                         cv2.IMREAD_GRAYSCALE)
        if bool(anat.loc[num, "flipped"]):
            img = img[:, ::-1].copy()
        fix.append(dict(num=num, split=split, **feats(lab, img)))
df = pd.DataFrame(fix)
df.to_csv(out_csv, index=False)
print(f"wrote {df.shape[0]} rows x {df.shape[1]} cols -> {out_csv}")
print(f"features: {[c for c in df.columns if c not in ('num','split')]}")
print(f"\nNaNs per column (top): {df.isna().sum().sort_values(ascending=False).head(6).to_dict()}")
