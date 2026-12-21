# Wisdom tooth / nerve proximity on panoramic X-rays

Re-analysis of the public **CONTACT** dataset: detecting whether a mandibular third
molar root touches the inferior alveolar canal on a panoramic radiograph.

This repository documents two data-quality defects in the published dataset, corrects
them, and reports what performance is actually achievable on the dataset's own
held-out test split.

---

## Headline results

| | AUC | accuracy | sensitivity | specificity |
|---|---|---|---|---|
| Always predict "contact" | — | 0.743 | 1.000 | 0.000 |
| Published features, best standard model | 0.774 | 0.770 | 0.912 | 0.360 |
| **This work — ensemble (tabular + 2 CNNs)** | **0.816** | 0.687 | 0.639 | 0.825 |
| Reported in the source paper | — | 0.855 | 0.864 | 0.819 |

All numbers are on the dataset's **official held-out test split** (n = 444), which
ships with the data. We did not re-split.

Two things to take from this table. Correcting the masks and using the image lifts AUC
from 0.774 to 0.816. And the operating point reported in the source paper is not
reachable from the released features by any model or threshold we tried — it would
require an AUC of roughly 0.92, and we measure 0.816.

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

## Finding 3 — the published operating point is not reproducible

Using the released features and the official split, no model or decision threshold we
tried reaches the reported combination of 86.4% sensitivity with 81.9% specificity.

We also ran the source paper's stated protocol — 30 repeated random 80/20 splits —
in case the published figures came from resampling rather than the held-out set. That
raises mean accuracy to about 0.806 and specificity to about 0.43, still well short.

![roc](figures/fig6_roc_final.png)

## Finding 4 — the honest clinical payoff is small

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

## Reproducing

```bash
pip install -r requirements.txt
python3 scripts/00_download_data.py                       # Kaggle, ~17 MB
python3 scripts/08_masks_v2.py  data/raw derived/masks_v2 # corrected masks
python3 scripts/09_geometry_v2.py derived/masks_v2 data/raw derived/geometry_v2.csv
python3 scripts/10_models_v2.py                           # tabular models
python3 scripts/11_make_arrays.py && python3 scripts/12_cnn.py
python3 scripts/13_final.py                               # final table + utility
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

A review of the surrounding literature is in [`docs/literature-review.md`](docs/literature-review.md).

## Status

Exploratory. The findings above are reproducible from this repository; the clinical
interpretation has not been reviewed by a dental clinician.
