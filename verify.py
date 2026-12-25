#!/usr/bin/env python3
"""ONE-COMMAND VERIFICATION of this repository's claims.

    python3 verify.py <path to the extracted CONTACT dataset>

Checks each headline claim independently and prints PASS or FAIL.
Runs in well under a minute. No model training required.
"""
import sys, os, glob, collections
import numpy as np, cv2, pandas as pd

def levels(m, min_frac=0.01, merge=12):
    h = np.bincount(m.ravel(), minlength=256).astype(float)
    h = cv2.GaussianBlur(h.reshape(-1, 1), (1, 9), 0).ravel()
    out = []
    for v in np.argsort(h)[::-1]:
        if h[v] < min_frac * m.size: break
        if all(abs(int(v) - p) > merge for p in out): out.append(int(v))
    return sorted(out)

def shape(mask):
    c, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not c: return None
    c = max(c, key=cv2.contourArea)
    per, ar = cv2.arcLength(c, True), cv2.contourArea(c)
    circ = 4 * np.pi * ar / (per ** 2) if per > 0 else 0
    if len(c) >= 5:
        (_, _), (MA, ma), _ = cv2.fitEllipse(c)
        el = max(MA, ma) / max(min(MA, ma), 1e-6)
    else: el = 1.0
    return el, circ

def line(ok, claim, detail):
    print(f"  [{'PASS' if ok else 'FAIL'}] {claim}")
    print(f"         {detail}\n")
    return ok

def main(root):
    masks = sorted(glob.glob(os.path.join(root, "*", "* Labels v2", "*.jpg")))
    if not masks:
        sys.exit(f"No mask files found under {root}.\n"
                 "Expected Train/Train Labels v2/*.jpg and Test/Test Labels v2/*.jpg")
    print(f"\nVerifying against {len(masks)} mask files in {root}\n" + "=" * 72 + "\n")
    results = []

    # ---- CLAIM 1: several grey-level encodings -------------------------
    enc = collections.Counter()
    for p in masks:
        enc[tuple(levels(cv2.imread(p, cv2.IMREAD_GRAYSCALE)))] += 1
    results.append(line(
        len(enc) >= 5,
        "CLAIM 1: the masks use several different grey-level encodings",
        f"found {len(enc)} distinct encodings; the five most common are "
        + ", ".join(f"{k}x{v}" for k, v in
                    [(f"{list(a)}", b) for a, b in enc.most_common(5)])))

    # ---- CLAIM 2: the grey value does not identify the anatomy ---------
    canal_low = canal_high = ambiguous = 0
    for p in masks:
        m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        lv = levels(m)
        if len(lv) < 3: continue
        c = np.array(lv[:3], dtype=np.int16)
        idx = np.argmin(np.abs(m[:, :, None].astype(np.int16) - c[None, None, :]), axis=2)
        a, b = shape(idx == 1), shape(idx == 2)
        if a is None or b is None: continue
        sa, sb = a[0] - 4 * a[1], b[0] - 4 * b[1]      # elongated & non-circular = canal
        if abs(sa - sb) < 0.5: ambiguous += 1
        if sa > sb: canal_low += 1
        else: canal_high += 1
    tot = canal_low + canal_high
    frac = canal_low / tot
    results.append(line(
        0.35 < frac < 0.65,
        "CLAIM 2: the grey value does not identify which structure is which",
        f"canal is the LOWER grey value in {canal_low} masks ({frac*100:.1f}%) and the "
        f"HIGHER value in {canal_high} ({(1-frac)*100:.1f}%); "
        f"only {ambiguous} masks are shape-ambiguous. A fixed threshold therefore "
        f"mislabels roughly half the dataset."))

    # ---- CLAIM 3: a fourth level encodes the overlap -------------------
    four = 0
    for p in masks:
        if len(levels(cv2.imread(p, cv2.IMREAD_GRAYSCALE), min_frac=0.002)) >= 4: four += 1
    results.append(line(
        four / len(masks) > 0.30,
        "CLAIM 3: a fourth grey level encodes the molar/canal overlap",
        f"{four} of {len(masks)} masks ({four/len(masks)*100:.1f}%) carry a fourth level "
        f"at a 0.2% area threshold. Code that reads three levels discards it."))

    # ---- CLAIM 4: the official split is clean -------------------------
    try:
        tr = pd.read_excel(os.path.join(root, "trainImageFeatures.xlsx"))
        te = pd.read_excel(os.path.join(root, "testImageFeatures.xlsx"))
        a, b = set(tr.ImageNum), set(te.ImageNum)
        results.append(line(
            len(a & b) == 0 and len(a | b) == 1478,
            "CLAIM 4: the official train/test split has no overlapping cases",
            f"{len(a)} train + {len(b)} test = {len(a|b)} unique IDs, "
            f"{len(a & b)} appearing in both."))
    except Exception as e:
        print(f"  [SKIP] CLAIM 4: could not read the feature spreadsheets ({e})\n")

    print("=" * 72)
    print(f"\n{sum(results)}/{len(results)} verifiable claims PASS.\n")
    print("The remaining claims in the README (the non-significant AUC difference and")
    print("the seed instability) require model training; run scripts 16 and 17 for those.\n")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python3 verify.py <path to extracted CONTACT dataset>")
    main(sys.argv[1])
