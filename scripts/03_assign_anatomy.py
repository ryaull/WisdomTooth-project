"""The grey value in the shipped masks does NOT identify anatomy consistently.
Assign anatomy per mask from shape instead: the mandibular canal is a long
tube (high elongation, low circularity); the third molar is a compact blob.
Then mirror-normalise so the molar always sits on the same side.

Writes derived/masks_anat/<split>/<num>.png with 0=bg, 1=molar, 2=canal,
and derived/anatomy_assignment.csv.
"""
import sys, os, glob
import numpy as np, cv2, pandas as pd

clean_root, out_root = sys.argv[1], sys.argv[2]

def shape_stats(mask):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts: return None
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c); per = cv2.arcLength(c, True)
    circ = 4*np.pi*area/(per**2) if per > 0 else 0.0
    if len(c) >= 5:
        (_, _), (MA, ma), _ = cv2.fitEllipse(c)
        elong = max(MA, ma)/max(min(MA, ma), 1e-6)
    else:
        elong = 1.0
    ys, xs = np.nonzero(mask)
    return dict(elong=float(elong), circ=float(circ), area=int(mask.sum()),
                cx=float(xs.mean()/mask.shape[1]), cy=float(ys.mean()/mask.shape[0]))

rows = []
for split in ["Train", "Test"]:
    od = os.path.join(out_root, split); os.makedirs(od, exist_ok=True)
    for p in sorted(glob.glob(os.path.join(clean_root, split, "*.png"))):
        num = int(os.path.splitext(os.path.basename(p))[0])
        lab = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        sA, sB = shape_stats(lab == 1), shape_stats(lab == 2)
        if sA is None or sB is None:
            rows.append(dict(num=num, split=split, ok=False)); continue
        # canal = the more elongated / less circular structure
        score_A = sA["elong"] - 4*sA["circ"]
        score_B = sB["elong"] - 4*sB["circ"]
        canal_is_A = score_A > score_B
        molar = (lab == (1 if not canal_is_A else 2))
        canal = (lab == (1 if canal_is_A else 2))
        out = np.zeros_like(lab); out[molar] = 1; out[canal] = 2
        sm = sA if not canal_is_A else sB
        sc = sB if not canal_is_A else sA
        # mirror so the molar is always on the LEFT
        flipped = False
        if sm["cx"] > sc["cx"]:
            out = out[:, ::-1].copy(); flipped = True
        cv2.imwrite(os.path.join(od, f"{num}.png"), out)
        rows.append(dict(num=num, split=split, ok=True, canal_was_label_A=bool(canal_is_A),
                         flipped=flipped, margin=float(abs(score_A-score_B)),
                         molar_elong=sm["elong"], canal_elong=sc["elong"],
                         molar_circ=sm["circ"], canal_circ=sc["circ"],
                         molar_cx=sm["cx"], canal_cx=sc["cx"],
                         molar_area=sm["area"], canal_area=sc["area"]))
df = pd.DataFrame(rows)
df.to_csv("/home/claude/ian/derived/anatomy_assignment.csv", index=False)
ok = df[df.ok]
print("="*78); print("ANATOMY ASSIGNMENT")
print(f"  masks processed: {len(df)} | usable: {len(ok)} | failed: {(~df.ok).sum()}")
print(f"\n  canal stored as the LOWER grey value : {ok.canal_was_label_A.sum()} masks "
      f"({ok.canal_was_label_A.mean()*100:.1f}%)")
print(f"  canal stored as the HIGHER grey value: {(~ok.canal_was_label_A).sum()} masks "
      f"({(~ok.canal_was_label_A).mean()*100:.1f}%)")
print("  -> the grey value does not identify the anatomy. Roughly half the dataset")
print("     is label-swapped relative to the other half.")
print(f"\n  needed mirroring to put the molar on the left: {ok.flipped.sum()} ({ok.flipped.mean()*100:.1f}%)")
print("\n  separation check (how cleanly shape tells canal from molar):")
print(f"    molar elongation  median {ok.molar_elong.median():.2f}   canal elongation  median {ok.canal_elong.median():.2f}")
print(f"    molar circularity median {ok.molar_circ.median():.3f}  canal circularity median {ok.canal_circ.median():.3f}")
amb = (ok.margin < 0.5).sum()
print(f"    ambiguous cases (decision margin < 0.5): {amb} ({amb/len(ok)*100:.1f}%)")
print(f"    overlap: molars more elongated than the median canal: "
      f"{(ok.molar_elong > ok.canal_elong.median()).sum()}")
