import os, glob, json
import numpy as np, pandas as pd, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

S1, S2, S3 = "#257de0", "#f47230", "#00b894"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": GRID, "axes.labelcolor": TXT, "text.color": TXT,
    "xtick.color": TXT2, "ytick.color": TXT2, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})
FIG = "/home/claude/ian/figures"; os.makedirs(FIG, exist_ok=True)

# ---------------------------------------------------------------- figure 1
rep = json.load(open("/home/claude/ian/derived/masks_clean/mask_cleaning_report.json"))
enc = {k: v for k, v in rep["levelsets"].items()}
enc = dict(sorted(enc.items(), key=lambda x: -x[1]))
anat = pd.read_csv("/home/claude/ian/derived/anatomy_assignment.csv")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
names = [k.replace("(", "").replace(")", "").replace(", ", "/") for k in enc][:6]
vals = list(enc.values())[:6]
b = ax[0].barh(range(len(vals))[::-1], vals, color=S1, height=0.62)
ax[0].set_yticks(range(len(vals))[::-1]); ax[0].set_yticklabels(names)
ax[0].set_xlabel("number of mask files"); ax[0].set_xlim(0, max(vals)*1.18)
ax[0].set_title("Grey-level encodings used by the shipped masks", loc="left", fontsize=11, weight="bold")
for r, v in zip(b, vals):
    ax[0].text(v + max(vals)*0.015, r.get_y()+r.get_height()/2, f"{v}", va="center", fontsize=9, color=TXT)
ax[0].grid(axis="y", visible=False)

cnt = [int(anat.canal_was_label_A.sum()), int((~anat.canal_was_label_A).sum())]
b2 = ax[1].bar(["canal = lower grey", "canal = higher grey"], cnt, color=[S2, S3], width=0.5)
ax[1].set_ylabel("number of masks"); ax[1].set_ylim(0, max(cnt)*1.25)
ax[1].set_title("Which anatomy the grey value actually encodes", loc="left", fontsize=11, weight="bold")
for r, v in zip(b2, cnt):
    ax[1].text(r.get_x()+r.get_width()/2, v + max(cnt)*0.03,
               f"{v}\n({v/sum(cnt)*100:.1f}%)", ha="center", fontsize=9.5, color=TXT)
ax[1].grid(axis="x", visible=False)
fig.suptitle("The CONTACT masks are not consistently encoded", x=0.02, ha="left",
             fontsize=13, weight="bold")
fig.text(0.02, 0.005, "A fixed-threshold pipeline mislabels roughly half of the dataset.",
         fontsize=9.5, color=TXT2)
fig.tight_layout(rect=[0, 0.03, 1, 0.94])
fig.savefig(f"{FIG}/fig1_mask_encoding.png", dpi=170); plt.close(fig)
print("fig1 ok")

# ---------------------------------------------------------------- figure 2
off = pd.read_csv("/home/claude/ian/results/official_split.csv")
best = off.sort_values("auc", ascending=False).groupby("featset").head(1).set_index("featset")
order = ["shipped(6)", "geometry(36)", "shipped+geometry"]
best = best.loc[order]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
labels = ["shipped\nfeatures (6)", "geometry\nfeatures (36)", "both\n(42)"]
b = ax[0].bar(labels, best.auc, color=S1, width=0.55)
ax[0].axhline(0.5, color=TXT2, lw=1, ls=":"); ax[0].text(2.42, 0.505, "chance", fontsize=8, color=TXT2, ha="right")
ax[0].set_ylim(0.4, 1.0); ax[0].set_ylabel("AUC on official test set")
ax[0].set_title("Discrimination", loc="left", fontsize=11, weight="bold")
for r, v, m in zip(b, best.auc, best.model):
    ax[0].text(r.get_x()+r.get_width()/2, v+0.012, f"{v:.3f}", ha="center", fontsize=10, color=TXT)
    ax[0].text(r.get_x()+r.get_width()/2, 0.425, m, ha="center", fontsize=8, color=TXT2)
ax[0].grid(axis="x", visible=False)

x = np.arange(3); w = 0.34
b1 = ax[1].bar(x-w/2, best.sens, w, color=S2, label="sensitivity")
b2 = ax[1].bar(x+w/2, best.spec, w, color=S3, label="specificity")
ax[1].set_xticks(x); ax[1].set_xticklabels(labels); ax[1].set_ylim(0, 1.15)
ax[1].set_ylabel("rate at threshold 0.5")
ax[1].set_title("The specificity problem", loc="left", fontsize=11, weight="bold")
for rs, vs in [(b1, best.sens), (b2, best.spec)]:
    for r, v in zip(rs, vs):
        ax[1].text(r.get_x()+r.get_width()/2, v+0.025, f"{v:.2f}", ha="center", fontsize=9, color=TXT)
ax[1].legend(frameon=False, loc="upper right", ncol=2, fontsize=9)
ax[1].grid(axis="x", visible=False)
fig.suptitle("Every model finds contact easily and non-contact hardly at all",
             x=0.02, ha="left", fontsize=13, weight="bold")
fig.text(0.02, 0.005,
         "Official held-out test split (n=444). Always predicting 'contact' scores 0.743 accuracy.",
         fontsize=9.5, color=TXT2)
fig.tight_layout(rect=[0, 0.03, 1, 0.94])
fig.savefig(f"{FIG}/fig2_model_comparison.png", dpi=170); plt.close(fig)
print("fig2 ok")

# ---------------------------------------------------------------- figure 3 (ROC)
import warnings; warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_curve, roc_auc_score
root = "/home/claude/contact_raw/data"
tr = pd.read_excel(f"{root}/trainImageFeatures.xlsx"); tr["split"]="Train"
te = pd.read_excel(f"{root}/testImageFeatures.xlsx"); te["split"]="Test"
SHIP = ["Obscuration","Deflection","NarrowingRoots","NarrowingCanal","DiscontinuityCanal","CanalDeviation"]
lab = pd.concat([tr,te])[["ImageNum","Class","split"]].rename(columns={"ImageNum":"num"})
ship = pd.concat([tr,te])[["ImageNum"]+SHIP].rename(columns={"ImageNum":"num"})
geo = pd.read_csv("/home/claude/ian/derived/geometry_features.csv").drop(columns=["split"])
GEO = [c for c in geo.columns if c!="num"]
df = lab.merge(ship,on="num").merge(geo,on="num")
trn, tst = df[df.split=="Train"], df[df.split=="Test"]
fig, ax = plt.subplots(figsize=(6.2, 5.6))
for cols, col, nm in [(SHIP, S1, "shipped features (6)"),
                      (GEO, S2, "geometry features (36)"),
                      (SHIP+GEO, S3, "both (42)")]:
    m = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=4000)).fit(trn[cols], trn.Class)
    p = m.predict_proba(tst[cols])[:,1]
    fpr, tpr, _ = roc_curve(tst.Class, p)
    ax.plot(fpr, tpr, color=col, lw=2, label=f"{nm} — AUC {roc_auc_score(tst.Class,p):.3f}")
ax.plot([0,1],[0,1], color=TXT2, lw=1, ls=":")
ax.scatter([1-0.8192],[0.8636], s=70, color="#ec4647", zorder=5, edgecolor="white", linewidth=1.5)
ax.annotate("reported in the paper\n(acc .855 / sens .864 / spec .819)",
            xy=(1-0.8192, 0.8636), xytext=(0.30, 0.62), fontsize=9, color="#ec4647",
            arrowprops=dict(arrowstyle="-", color="#ec4647", lw=1))
ax.set_xlabel("false positive rate  (1 − specificity)"); ax.set_ylabel("sensitivity")
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
ax.set_title("No model we trained reaches the published operating point",
             loc="left", fontsize=12, weight="bold")
ax.legend(frameon=False, loc="lower right", fontsize=9)
fig.text(0.02, 0.005, "Official held-out test split (n=444), logistic regression.", fontsize=9, color=TXT2)
fig.tight_layout(rect=[0, 0.03, 1, 1])
fig.savefig(f"{FIG}/fig3_roc.png", dpi=170); plt.close(fig)
print("fig3 ok")

# ---------------------------------------------------------------- figure 4 (qualitative)
anat_i = anat.set_index("num")
tr_lab = pd.read_excel(f"{root}/trainImageFeatures.xlsx").set_index("ImageNum")
pick = list(tr_lab[tr_lab.Class==0].index[:3]) + list(tr_lab[tr_lab.Class==1].index[:3])
fig, axes = plt.subplots(2, 6, figsize=(13.5, 4.8))
for j, num in enumerate(pick):
    img = cv2.imread(f"{root}/Train/Train Images v2/{num}.jpg", cv2.IMREAD_GRAYSCALE)
    raw = cv2.imread(f"{root}/Train/Train Labels v2/{num}.jpg", cv2.IMREAD_GRAYSCALE)
    fin = cv2.imread(f"/home/claude/ian/derived/masks_anat/Train/{num}.png", cv2.IMREAD_GRAYSCALE)
    if bool(anat_i.loc[num,"flipped"]): img = img[:, ::-1]
    ov = np.dstack([img]*3).astype(float)
    ov[fin==1] = 0.45*ov[fin==1] + 0.55*np.array([244,114,48])
    ov[fin==2] = 0.45*ov[fin==2] + 0.55*np.array([0,184,148])
    axes[0,j].imshow(raw, cmap="gray", vmin=0, vmax=255)
    axes[1,j].imshow(ov.astype(np.uint8))
    cls = int(tr_lab.loc[num,"Class"])
    axes[0,j].set_title(f"#{num} · {'contact' if cls else 'no contact'}", fontsize=9.5,
                        color=TXT, pad=4)
    for a in (axes[0,j], axes[1,j]): a.set_xticks([]); a.set_yticks([]); a.grid(False)
axes[0,0].set_ylabel("as shipped\n(JPEG mask)", fontsize=9.5, color=TXT2)
axes[1,0].set_ylabel("after cleaning\n+ anatomy fix", fontsize=9.5, color=TXT2)
fig.legend(handles=[Patch(color=S2, label="third molar"), Patch(color=S3, label="mandibular canal")],
           frameon=False, loc="lower center", ncol=2, fontsize=10, bbox_to_anchor=(0.5, -0.01))
fig.suptitle("Mask cleaning and anatomy correction", x=0.02, ha="left", fontsize=13, weight="bold")
fig.tight_layout(rect=[0, 0.05, 1, 0.94])
fig.savefig(f"{FIG}/fig4_mask_correction.png", dpi=170); plt.close(fig)
print("fig4 ok")
