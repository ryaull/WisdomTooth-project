# Wisdom tooth / nerve proximity on panoramic X-rays

Re-analysis of the public **CONTACT** dataset: detecting whether a mandibular third
molar root touches the inferior alveolar canal on a panoramic radiograph.

This repository documents two data-quality defects in the published dataset, corrects
them, and reports what performance is actually achievable on the dataset's own
held-out test split.

---

## What this repository shows

Two defects in the released dataset, a corrected pipeline, and an honest measurement
of what performance is achievable once the defects are fixed.

**The headline is a negative result, stated plainly:** correcting the data and adding
image-based models raises AUC from 0.774 to 0.808 on the official held-out test split,
but that difference is **not statistically significant** (95% CI [−0.004, +0.074],
p ≈ 0.08). With 444 test cases a gap this size is within sampling noise. We do not
claim to have beaten the benchmark.

| | AUC | 95% CI |
|---|---|---|
| Always predict "contact" | 0.500 | — |
| Baseline: released features | 0.774 | [0.720, 0.822] |
| Corrected pipeline + CNN ensemble | 0.808 | [0.761, 0.852] |
| **Difference** | **+0.035** | **[−0.004, +0.074]** |

The geometry features we derive from the corrected masks add essentially nothing on
their own (+0.008, p = 0.69; 33 wins in 50 repeated splits). What does hold up is the
data-quality work, which does not depend on any model result.

![robustness](figures/fig8_robustness.png)

![model comparison](figures/fig5_final_models.png)

---

## Finding 1 — the shipped masks are not consistently encoded

The segmentation masks are distributed as **JPEG** files (lossy compression applied to
label data) and, more seriously, different files use **different grey values for the
same anatomy**. Seven distinct encodings appear across the 1,478 masks:

| encoding | files |
|---|---|
| `0 / 85 / 170` | 681 |
| `0 / 42 / 213` | 553 |
| `0 / 51 / 255` | 190 |
| `0 / 102 / 204` | 41 |
| `0 / 128 / 255` | 7 |
| `0 / 85 / 255` | 4 |
| other | 2 |

Worse, the *rank* of the grey value does not identify the anatomy either. Assigning
structures by shape — the mandibular canal is an elongated tube (median elongation
4.89), the third molar a compact blob (median 1.63) — shows the canal is the lower
grey value in **49.3%** of masks and the higher grey value in **50.7%**.

**Consequence:** any pipeline that thresholds at a fixed grey value, or that assumes
"class 1 = tooth, class 2 = canal", trains on silently swapped labels for about half
the dataset.

![mask encoding](figures/fig1_mask_encoding.png)
![mask correction](figures/fig4_mask_correction.png)

## Finding 2 — 38.5% of masks encode the overlap as a fourth level

A single-channel mask cannot represent two overlapping regions, so where the molar and
canal cross, 569 of the masks give the intersection its own grey value. Detecting it
requires a much lower area threshold than the structures themselves. It carries real
signal: P(contact | overlap level present) = 0.88, versus 0.66 when it is absent.

Pipelines that detect only three levels discard this region entirely.

## Finding 3 — partial replication of the published results

The source paper evaluates with **Monte Carlo cross-validation**: "Thirty experiments
were conducted for each configuration. In each experiment, random subsampling ...
was employed by randomly splitting the data into subsets." Configuration ANN3 is an
80/20 split of the whole dataset; ANN4, ANN5 and ANN6 are the same model read out at
decision thresholds of 0.75, 0.70 and 0.65.

Replicating that protocol exactly — an MLP on the six released features, 30 random
80/20 splits over all 1,478 cases, mean metrics — gives:

| threshold | config | reported SE | ours | reported SP | ours |
|---|---|---|---|---|---|
| 0.50 | ANN3 | 97.39 | 93.62 | 44.91 | **44.20** |
| 0.65 | ANN6 | 86.36 | **86.03** | 81.92 | 58.16 |
| 0.70 | ANN5 | 87.07 | 82.51 | 66.59 | 64.14 |
| 0.75 | ANN4 | 79.14 | 77.34 | 84.29 | 69.69 |

Sensitivity replicates closely across all four thresholds. Specificity replicates at
0.50 and 0.70 but not at 0.65 and 0.75. Mean AUC over the 30 splits is 0.809.

Two observations about the published table that we cannot resolve from the paper
alone, and which may explain the gap:

1. **The threshold ordering is not monotonic.** Raising a decision threshold must
   lower sensitivity and raise specificity. The reported values go 97.39 → 86.36 →
   87.07 → 79.14 for sensitivity and 44.91 → 81.92 → 66.59 → 84.29 for specificity as
   the threshold rises. Exchanging the ANN5 and ANN6 rows makes both sequences
   monotonic, which is consistent with a row transposition in the table.
2. **ANN3's accuracy is not consistent with its own sensitivity and specificity.** At
   a contact prevalence of 0.744, SE 97.39 and SP 44.91 imply an accuracy near 83.9%,
   not the 88.10% reported. The ANN4 and ANN6 rows are internally consistent.

We are not claiming an error. These are discrepancies we could not resolve from the
published description, and we have written to the authors for clarification. This
section will be updated with their response.

## Finding 4 — the fixed-threshold operating point is unstable

Training the same CNN with four different random seeds gives a stable AUC
(0.798 ± 0.020, range 0.765–0.814) but a wildly unstable operating point at a fixed
0.5 threshold: sensitivity ranges from 0.38 to 0.91 and specificity from 0.43 to 0.95
across those four runs. Accuracy ranges from 0.53 to 0.78.

Reporting accuracy, sensitivity and specificity at a fixed threshold from a single
training run — which is what most papers in this area do — is therefore not meaningful
for this dataset. Threshold-free measures, or a threshold chosen on a validation set
and reported with its variance, are the only defensible options.

![seed stability](figures/fig9_seed_stability.png)

## Finding 5 — the honest clinical payoff is small

The point of this task is to decide who needs a CBCT scan. Expressed that way, with
the best model, on 444 molars of which 330 are true contacts:

| target sensitivity | specificity | CBCT scans avoided | true contacts missed |
|---|---|---|---|
| 99% | 0.202 | 23 of 444 (5.2%) | 3 |
| 95% | 0.368 | 42 of 444 (9.5%) | 16 |
| 90% | 0.456 | 52 of 444 (11.7%) | 32 |
| 85% | 0.553 | 63 of 444 (14.2%) | 49 |

At a sensitivity a clinic would plausibly accept, the model avoids about one scan in
ten. That is a real but modest benefit, and it should be reported this way rather than
as a headline accuracy figure.

![clinical utility](figures/fig7_clinical_utility.png)

---

## What is in the data

- 1,478 third molar / canal pairs from 1,010 patients, four panoramic devices
- Official split: 1,034 train / 444 test, **no ID overlap** (verified)
- Labels are CBCT-confirmed contact / no-contact; 1,100 contact, 378 non-contact
- 227x227 greyscale ROI crops, not full panoramic radiographs
- Six precomputed radiographic features ship with the data

Limitations worth stating in any write-up: the images are downscaled crops, so no
physical distance can be recovered; there are no CBCT images, so nothing can be
calibrated to millimetres; inter-rater agreement on the original annotation was
Cohen's kappa 0.43 (moderate); and the molar's position within the crop alone predicts
the label at AUC 0.66, which suggests a cropping artefact a model can exploit.

## Run it yourself in the browser

No installation needed — open the notebook in Google Colab and press Run All:

**[demo.ipynb — open in Colab](https://colab.research.google.com/github/ryaull/WisdomTooth-project/blob/main/demo.ipynb)**

It downloads the data, demonstrates both defects live, shows the before/after masks,
trains the models and runs the significance test. About three minutes.

## Verifying the claims

If you only want to check whether the data-quality findings are real, one command
does it in under a minute, with no model training:

```bash
python3 scripts/00_download_data.py          # Kaggle, ~17 MB
python3 verify.py data/raw
```

It checks each claim independently and prints PASS or FAIL. Expected output:

```
  [PASS] CLAIM 1: the masks use several different grey-level encodings
         found 9 distinct encodings; the five most common are
         [0, 85, 170]x681, [0, 42, 213]x551, [0, 51, 255]x189, [0, 102, 204]x41, [0, 128, 255]x7

  [PASS] CLAIM 2: the grey value does not identify which structure is which
         canal is the LOWER grey value in 731 masks (49.5%) and the HIGHER value in
         745 (50.5%); only 12 masks are shape-ambiguous.

  [PASS] CLAIM 3: a fourth grey level encodes the molar/canal overlap
         569 of 1478 masks (38.5%) carry a fourth level at a 0.2% area threshold.

  [PASS] CLAIM 4: the official train/test split has no overlapping cases
         1034 train + 444 test = 1478 unique IDs, 0 appearing in both.

4/4 verifiable claims PASS.
```

The performance claims (the non-significant AUC difference, the seed instability)
need model training — see the full pipeline below.

## Reproducing

```bash
pip install -r requirements.txt
python3 scripts/00_download_data.py                       # Kaggle, ~17 MB
python3 scripts/08_masks_v2.py  data/raw derived/masks_v2 # corrected masks
python3 scripts/09_geometry_v2.py derived/masks_v2 data/raw derived/geometry_v2.csv
python3 scripts/10_models_v2.py                           # tabular models
python3 scripts/11_make_arrays.py && python3 scripts/12_cnn.py
python3 scripts/13_final.py                               # final table + utility
python3 scripts/15_replicate_protocol.py                  # replicate the paper's protocol
python3 scripts/16_robustness.py                          # bootstrap CIs, significance
python3 scripts/17_cnn_seeds.py                           # seed stability
```

Scripts `01`–`07` are the exploratory audit and are kept for provenance; `08` onward
is the corrected pipeline. The CNNs are trained from scratch (no pretrained weights),
about 10 minutes each on 2 CPU cores.

## Data and attribution

The dataset is **not redistributed here**. It is CC BY-NC 4.0, from:

> Ulusoy AC, Toprak T, Selver MA, Güneri P, İlhan B. *Panoramic radiographic features
> for machine learning based detection of mandibular third molar root and inferior
> alveolar canal contact.* Scientific Reports 15, 2025.
> https://doi.org/10.1038/s41598-024-82915-5

Dataset: https://www.kaggle.com/datasets/tugcetoprak92/contact-dataset

A full plain-English account of the project — the clinical problem, every finding,
the limitations and what can and cannot be claimed — is in
[`docs/PROJECT_EXPLAINED.md`](docs/PROJECT_EXPLAINED.md).

A review of the surrounding literature is in [`docs/literature-review.md`](docs/literature-review.md).

## Summary for a reader in a hurry

1. The released masks use seven grey-level encodings and the value does not identify
   the anatomy — about half the dataset is effectively label-swapped. **Verified.**
2. 38.5% of masks hide the molar/canal intersection in a fourth grey level that a
   three-level reader discards. **Verified.**
3. Replicating the published protocol reproduces sensitivity closely but not
   specificity, and the published threshold series is non-monotonic. **Open, authors
   contacted.**
4. The fixed-threshold operating point swings enormously with the random seed.
   **Verified.**
5. Correcting the data improves AUC by 0.035, which is **not significant** at this
   sample size. **Negative result.**

## Status

Exploratory. Everything above is reproducible from this repository. The clinical
interpretation has not been reviewed by a dental clinician, and the replication
question in Finding 3 is unresolved pending a reply from the original authors.
