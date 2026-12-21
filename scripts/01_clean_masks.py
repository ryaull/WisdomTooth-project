"""Step 1: convert the shipped JPEG masks into consistent 3-class label maps.

The shipped masks are JPEG-compressed and use INCONSISTENT grey-level encodings
across files (observed sets include (0,85,170), (0,42,213), (0,51,255),
(0,102,204), (0,128,255)).  A fixed threshold therefore mislabels a large part
of the dataset.  This script detects each mask's own levels and maps them to
0 = background, 1 = structure A, 2 = structure B (A = the lower-grey label,
B = the higher-grey label, consistently by rank within each file).

Usage: python3 -I 01_clean_masks.py <data_root> <out_root>
"""
import sys, os, glob, json, collections
import numpy as np, cv2

def detect_levels(m, min_frac=0.01, merge=12):
    h = np.bincount(m.ravel(), minlength=256).astype(float)
    h = cv2.GaussianBlur(h.reshape(-1, 1), (1, 9), 0).ravel()
    picked = []
    for v in np.argsort(h)[::-1]:
        if h[v] < min_frac * m.size:
            break
        if all(abs(int(v) - p) > merge for p in picked):
            picked.append(int(v))
    return sorted(picked)

def clean_one(path):
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    lv = detect_levels(m)
    note = None
    if len(lv) < 3:
        # fall back: background + whatever single structure was found, then
        # split the non-background pixels by Otsu
        nz = m[m > 20]
        if nz.size == 0:
            return np.zeros_like(m), [0], "empty"
        t, _ = cv2.threshold(nz, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        lab = np.zeros_like(m, dtype=np.uint8)
        lab[(m > 20) & (m <= t)] = 1
        lab[m > t] = 2
        return lab, lv, "fallback_otsu"
    if len(lv) > 3:
        lv = [lv[0], lv[1], lv[-1]]
        note = "extra_levels_collapsed"
    c = np.array(lv, dtype=np.int16)
    lab = np.argmin(np.abs(m[:, :, None].astype(np.int16) - c[None, None, :]), axis=2).astype(np.uint8)
    return lab, lv, note

def main(root, out):
    report = {}
    levelsets = collections.Counter()
    notes = collections.Counter()
    for split in ["Train", "Test"]:
        od = os.path.join(out, split)
        os.makedirs(od, exist_ok=True)
        files = sorted(glob.glob(os.path.join(root, split, f"{split} Labels v2", "*.jpg")))
        areas = []
        for p in files:
            num = int(os.path.splitext(os.path.basename(p))[0])
            lab, lv, note = clean_one(p)
            cv2.imwrite(os.path.join(od, f"{num}.png"), lab)
            levelsets[tuple(lv)] += 1
            notes[note or "ok"] += 1
            areas.append((num, int((lab == 1).sum()), int((lab == 2).sum())))
        report[split] = {"n": len(files),
                         "median_areaA": float(np.median([a[1] for a in areas])),
                         "median_areaB": float(np.median([a[2] for a in areas]))}
        print(f"{split}: wrote {len(files)} cleaned masks -> {od}")
    print("\nGrey-level encodings found in the shipped masks:")
    for k, v in levelsets.most_common():
        print(f"  {k}: {v} files")
    print("\nHandling:", dict(notes))
    report["levelsets"] = {str(k): v for k, v in levelsets.items()}
    report["notes"] = dict(notes)
    with open(os.path.join(out, "mask_cleaning_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("\nreport ->", os.path.join(out, "mask_cleaning_report.json"))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
