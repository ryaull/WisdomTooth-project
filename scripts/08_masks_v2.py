"""Mask pipeline v2 — handles the overlap level.

The shipped masks are label images scaled to 0-255 with a varying number of
levels, so neither the grey value nor its rank identifies anatomy.  Observed
level-sets include (0,85,170), (0,42,213), (0,51,255), (0,102,204),
(0,85,170,255), (0,42,128,213), (0,51,153,255).

Where four levels are present, one of them is the molar/canal INTERSECTION —
a single-channel mask can only represent an overlap by giving it its own value.

Output label map: 0 = background, 1 = third molar, 2 = mandibular canal,
3 = overlap.  Anatomy is assigned by shape (the canal is an elongated tube,
the molar a compact blob), not by grey value.  Masks are mirrored so the molar
always sits on the left.
"""
import sys, os, glob, json, collections
import numpy as np, cv2, pandas as pd

raw_root, out_root = sys.argv[1], sys.argv[2]
K3 = np.ones((3, 3), np.uint8)

def levels(m, min_frac=0.002, merge=12):
    h = np.bincount(m.ravel(), minlength=256).astype(float)
    h = cv2.GaussianBlur(h.reshape(-1, 1), (1, 9), 0).ravel()
    picked = []
    for v in np.argsort(h)[::-1]:
        if h[v] < min_frac * m.size: break
        if all(abs(int(v) - p) > merge for p in picked): picked.append(int(v))
    return sorted(picked)

def shape_of(mask):
    if mask.sum() < 15: return None
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts: return None
    c = max(cnts, key=cv2.contourArea)
    per = cv2.arcLength(c, True); ar = cv2.contourArea(c)
    circ = 4*np.pi*ar/(per**2) if per > 0 else 0.0
    if len(c) >= 5:
        (_, _), (MA, ma), _ = cv2.fitEllipse(c)
        elong = max(MA, ma)/max(min(MA, ma), 1e-6)
    else: elong = 1.0
    ys, xs = np.nonzero(mask)
    return dict(elong=float(elong), circ=float(circ), area=int(mask.sum()),
                cx=float(xs.mean()/mask.shape[1]))

def build(path):
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    lv = levels(m)
    if len(lv) < 3:
        return None, dict(note="too_few_levels", levels=str(tuple(lv)))
    c = np.array(lv, dtype=np.int16)
    idx = np.argmin(np.abs(m[:, :, None].astype(np.int16) - c[None, None, :]), axis=2)
    regions = {k: (idx == k) for k in range(1, len(lv))}   # 0 is background

    overlap = None
    if len(lv) >= 4:
        # the overlap region touches BOTH other regions and is usually smallest
        cand, best = None, -1
        keys = list(regions)
        for k in keys:
            others = [j for j in keys if j != k]
            if len(others) < 2: continue
            dk = cv2.dilate(regions[k].astype(np.uint8), K3, iterations=2).astype(bool)
            touch = sum(1 for j in others if (dk & regions[j]).sum() > 5)
            size_rank = -regions[k].sum()
            score = touch*1e6 + size_rank
            if touch >= 2 and score > best: best, cand = score, k
        if cand is not None: overlap = cand
    struct = [k for k in regions if k != overlap]
    if len(struct) != 2:
        struct = sorted(regions, key=lambda k: -regions[k].sum())[:2]
        overlap = next((k for k in regions if k not in struct), None)

    sA, sB = shape_of(regions[struct[0]]), shape_of(regions[struct[1]])
    if sA is None or sB is None:
        return None, dict(note="degenerate_region", levels=str(tuple(lv)))
    score = lambda s: s["elong"] - 4*s["circ"]
    canal_k = struct[0] if score(sA) > score(sB) else struct[1]
    molar_k = struct[1] if canal_k == struct[0] else struct[0]

    out = np.zeros(m.shape, np.uint8)
    out[regions[molar_k]] = 1
    out[regions[canal_k]] = 2
    if overlap is not None: out[regions[overlap]] = 3
    sm = sA if molar_k == struct[0] else sB
    sc = sB if molar_k == struct[0] else sA
    flipped = sm["cx"] > sc["cx"]
    if flipped: out = out[:, ::-1].copy()
    meta = dict(note="ok", levels=str(tuple(lv)), n_levels=len(lv),
                has_overlap=overlap is not None,
                overlap_px=int(regions[overlap].sum()) if overlap is not None else 0,
                molar_px=int(regions[molar_k].sum()), canal_px=int(regions[canal_k].sum()),
                molar_elong=sm["elong"], canal_elong=sc["elong"],
                decision_margin=float(abs(score(sA)-score(sB))), flipped=bool(flipped))
    return out, meta

rows = []; notes = collections.Counter()
for split in ["Train", "Test"]:
    od = os.path.join(out_root, split); os.makedirs(od, exist_ok=True)
    for p in sorted(glob.glob(os.path.join(raw_root, split, f"{split} Labels v2", "*.jpg"))):
        num = int(os.path.splitext(os.path.basename(p))[0])
        out, meta = build(p)
        notes[meta["note"]] += 1
        if out is not None: cv2.imwrite(os.path.join(od, f"{num}.png"), out)
        rows.append(dict(num=num, split=split, **meta))
df = pd.DataFrame(rows)
df.to_csv("/home/claude/ian/derived/mask_meta_v2.csv", index=False)
ok = df[df.note == "ok"]
print("="*78); print("MASK PIPELINE v2")
print(f"  processed {len(df)} | ok {len(ok)} | issues {dict(notes)}")
print(f"  masks with a separate overlap level: {int(ok.has_overlap.sum())} "
      f"({ok.has_overlap.mean()*100:.1f}%)")
print(f"  mirrored to put the molar on the left: {int(ok.flipped.sum())} ({ok.flipped.mean()*100:.1f}%)")
print(f"  ambiguous anatomy (margin < 0.5): {int((ok.decision_margin < 0.5).sum())}")
print(f"\n  median molar elongation {ok.molar_elong.median():.2f} vs canal {ok.canal_elong.median():.2f}")
print(f"  overlap size when present: median {ok[ok.has_overlap].overlap_px.median():.0f} px")
