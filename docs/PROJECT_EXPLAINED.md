# The project, explained from scratch

A plain-English account of what this project is, what was done, what was found,
and what can and cannot honestly be claimed. Written for someone who has never
seen the work before.

---

## 1. The clinical problem

Wisdom teeth in the lower jaw sit close to a nerve called the **inferior alveolar
nerve**, which runs through a tunnel in the jawbone called the **mandibular
canal**. That nerve supplies feeling to the lower lip and chin.

When a dentist extracts a lower wisdom tooth, if the tooth's roots are touching or
wrapped around that canal, the nerve can be bruised, stretched or cut. The result
is numbness in the lip and chin. It usually recovers. Sometimes it is permanent.
It is one of the best-known serious complications in routine dentistry.

So before an extraction, the surgeon wants to know one thing: **is this tooth
actually touching the nerve, or only appearing to?**

## 2. Why that question is hard

Every patient gets a **panoramic radiograph** (also called an OPG) — a single flat
image of the whole jaw, cheap and low-dose. But it is two-dimensional. The tooth
and the canal can overlap on the image while sitting several millimetres apart in
depth, exactly the way two aeroplanes can appear to cross in the sky without being
anywhere near each other.

The reliable answer comes from a **CBCT** scan, which is three-dimensional. But
CBCT costs more, delivers more radiation, and is not needed for most patients.

That makes this a **triage problem**, not a diagnosis problem. The useful question
is not "can a computer read an X-ray" but: *looking at the cheap flat image, which
patients genuinely need the expensive 3D scan?*

## 3. What this project originally set out to do

The original plan was the obvious one: take a public dataset of dental X-rays,
train a model to find the tooth and the canal, measure the distance between them,
and output a risk flag.

A literature search killed that plan. A systematic review published in 2026 found
**29 studies** already doing this, on panoramic radiographs, CBCT, or both. Both
technical approaches the plan proposed as alternatives — segmentation and object
detection — were already covered. Even the intended selling point, using an
explainable geometric distance instead of a black-box classifier, had been
published in 2023 on 863 radiographs.

The project would have reproduced work that already existed.

## 4. The dataset this project actually uses

The literature search turned up something better: the **CONTACT dataset**,
released in February 2025 by a group at Ege University in İzmir alongside a paper
in *Scientific Reports*.

| | |
|---|---|
| Cases | 1,478 third molars from 1,010 patients |
| Imaging devices | Four different panoramic machines |
| Ground truth | CBCT-confirmed contact / no contact |
| Split | 1,034 train / 444 test, supplied with the data |
| Class balance | 1,100 contact, 378 non-contact (74.4% contact) |
| Images | 227 × 227 greyscale crops, JPEG |
| Annotations | Pixel-level outlines of the tooth and the canal |
| Extras | Six precomputed radiographic features per case |
| Licence | CC BY-NC 4.0 |

Two things make it unusually good. First, the ground truth comes from CBCT, not
from someone's opinion about the flat image. Second, it deliberately keeps **277
hard cases** where the tooth and canal overlap on the panoramic image but do *not*
touch in the CBCT. Most datasets quietly drop those. They are exactly the cases
that matter, because they are the patients who get sent for an unnecessary scan.

The original paper reports a best model at 85.45% accuracy, 86.36% sensitivity and
81.92% specificity.

## 5. What was found in the data

### Finding 1 — the masks use inconsistent encodings

The annotation files mark where the tooth and the canal are. They are distributed
as **JPEG** files, which is already a poor choice: JPEG is lossy, so it smears
label values that are supposed to be exact.

Worse, different files use **different grey values for the same thing**. Across the
1,478 masks, nine distinct encodings appear:

| encoding | files |
|---|---|
| 0 / 85 / 170 | 681 |
| 0 / 42 / 213 | 551 |
| 0 / 51 / 255 | 189 |
| 0 / 102 / 204 | 41 |
| 0 / 128 / 255 | 7 |
| others | 9 |

Any pipeline that thresholds at a fixed grey value therefore reads a large part of
the dataset wrongly.

### Finding 2 — the grey value does not identify the anatomy

This is the serious one. It is not only that the *values* differ — the **meaning**
of the ordering flips between files.

Structures were identified by shape instead, which is unambiguous: the mandibular
canal is a long thin tube (median elongation 4.89) and the third molar is a compact
blob (median elongation 1.63). On that basis:

- the canal is the **lower** grey value in **731 masks (49.5%)**
- the canal is the **higher** grey value in **745 masks (50.5%)**
- only **12 masks** are genuinely ambiguous by shape

So a pipeline that assumes "label 1 = tooth, label 2 = canal" has the two
structures **swapped in roughly half the dataset**, silently, with no error raised.

### Finding 3 — a fourth grey level hides the overlap

A single-channel mask cannot represent two overlapping regions: one pixel holds one
value. Where the tooth and canal cross, **569 masks (38.5%)** give the intersection
its own fourth grey value.

Detecting it needs a much lower area threshold than the structures themselves,
which is why it is easy to miss. Code expecting three levels discards it. And it
matters: when that level is present, 88% of cases are true contact, against 66%
when it is absent.

### Finding 4 — results swing wildly with the random seed

The same CNN was trained four times. Same data, same settings, same architecture.
The only difference was the random number the training started from.

| seed | AUC | accuracy | sensitivity | specificity |
|---|---|---|---|---|
| 1 | 0.803 | 0.784 | 0.906 | 0.430 |
| 2 | 0.811 | 0.784 | 0.879 | 0.509 |
| 3 | 0.814 | 0.527 | **0.382** | 0.947 |
| 4 | 0.765 | 0.707 | 0.727 | 0.649 |

AUC is stable — 0.798 ± 0.020. But at a fixed 0.5 decision threshold, sensitivity
ranges from **0.38 to 0.91** and accuracy from **0.53 to 0.78**.

This has a direct consequence. Most published work on this task reports accuracy,
sensitivity and specificity at a fixed threshold from a single training run. On
this dataset such a number carries almost no information: the same model could
have produced a very different one by chance. Threshold-free measures, or a
threshold chosen on a validation set and reported with its variance, are the only
defensible options.

### Finding 5 — partial replication of the published results

The source paper does **not** evaluate on the official train/test folders it
distributes. Its Methods describe Monte Carlo cross-validation: *"Thirty
experiments were conducted for each configuration. In each experiment, random
subsampling ... was employed by randomly splitting the data into subsets."*
Configuration ANN3 is an 80/20 split of the whole dataset; ANN4, ANN5 and ANN6 are
the same model read out at thresholds of 0.75, 0.70 and 0.65.

Replicating that protocol exactly — an MLP on the six released features, 30 random
80/20 splits, mean metrics:

| threshold | config | reported SE | ours | reported SP | ours |
|---|---|---|---|---|---|
| 0.50 | ANN3 | 97.39 | 93.62 | 44.91 | **44.20** |
| 0.65 | ANN6 | 86.36 | **86.03** | 81.92 | 58.16 |
| 0.70 | ANN5 | 87.07 | 82.51 | 66.59 | 64.14 |
| 0.75 | ANN4 | 79.14 | 77.34 | 84.29 | 69.69 |

Sensitivity replicates closely at all four thresholds. Specificity replicates at
two of four.

Two things about the published table could not be resolved from the paper alone:

1. **The threshold series is not monotonic.** Raising a decision threshold must
   lower sensitivity and raise specificity. The reported sensitivities go 97.39 →
   86.36 → 87.07 → 79.14 and the specificities 44.91 → 81.92 → 66.59 → 84.29 as
   the threshold rises. Exchanging the ANN5 and ANN6 rows makes both monotonic,
   which is what a row transposition would look like.
2. **ANN3's accuracy does not match its own sensitivity and specificity.** At 74.4%
   contact prevalence, SE 97.39 with SP 44.91 implies about 83.9% accuracy, not the
   88.10% reported. The ANN4 and ANN6 rows are internally consistent.

This is **not** an accusation of error. It is two discrepancies that the published
description does not resolve. The corresponding author was contacted on
22 December 2026 and this section will be updated with any reply.

## 6. What was built

1. **Mask correction.** Detect each mask's own grey levels rather than assuming a
   fixed set. Identify the canal and the molar by shape, not by value. Recover the
   fourth overlap level where present. Mirror every case so the molar always sits
   on the same side, since left-jaw and right-jaw cases arrive in opposite
   orientations.
2. **Geometry features.** 41 interpretable measurements from the corrected masks:
   overlap area, minimum distance, contact-boundary length, how far up the root the
   contact sits, canal width variation along its path, canal curvature, and
   greyscale differences between the apical and coronal parts of the root.
3. **Models.** Logistic regression, random forest, extra trees and gradient
   boosting on the tabular features. Three small CNNs trained from scratch — on the
   image alone, the masks alone, and both — plus rank-average ensembles.
4. **Honest evaluation.** Bootstrap confidence intervals, paired significance
   tests, repeated random splits, and a seed-stability study.

Pretrained CNN weights could not be downloaded in the build environment, so the
CNNs are trained from scratch. That is a limitation, and probably costs some
performance.

## 7. Results

On the official held-out test split (444 cases):

| model | AUC | accuracy | sensitivity | specificity |
|---|---|---|---|---|
| Always predict "contact" | 0.500 | 0.743 | 1.000 | 0.000 |
| Released features, best standard model | 0.774 | 0.770 | 0.912 | 0.360 |
| Tabular: released + geometry | 0.782 | 0.770 | 0.915 | 0.351 |
| CNN, image + masks | 0.793 | 0.660 | 0.627 | 0.754 |
| **Ensemble, tabular + 2 CNNs** | **0.816** | 0.687 | 0.639 | 0.825 |

That looks like a clear improvement. It is not.

**Bootstrap, 5,000 resamples on the test set:**

- baseline AUC 0.774, 95% CI [0.720, 0.822]
- ours AUC 0.808, 95% CI [0.761, 0.852]
- difference **+0.035, 95% CI [−0.004, +0.074], p ≈ 0.08**

The interval crosses zero. With 444 test cases, a gap this size is inside sampling
noise. The geometry features alone add +0.008 (p = 0.69) and win only 33 of 50
repeated splits.

**So the honest statement is: the corrected pipeline does not significantly beat
the baseline on this test set.** That is a negative result and it is reported as
one.

## 8. The clinical picture

Expressed as the decision actually being made, with the best model, on 444 molars
of which 330 are true contacts:

| target sensitivity | specificity | CBCT scans avoided | true contacts missed |
|---|---|---|---|
| 99% | 0.202 | 23 of 444 (5.2%) | 3 |
| 95% | 0.368 | 42 of 444 (9.5%) | 16 |
| 90% | 0.456 | 52 of 444 (11.7%) | 32 |
| 85% | 0.553 | 63 of 444 (14.2%) | 49 |

At a sensitivity a clinic would plausibly accept, roughly one scan in ten is
avoided. Real, but modest — and worth reporting this way rather than as a headline
accuracy figure, because this is the number a surgeon would weigh.

## 9. What can and cannot be claimed

**Can be claimed, and independently verified:**

- The released masks use nine grey-level encodings.
- The grey value does not identify the anatomy; about half the dataset is
  effectively label-swapped for any fixed-threshold reader.
- 38.5% of masks hide the overlap region in a fourth level.
- The official train/test split is clean: no case appears in both.
- At a fixed threshold, results on this dataset swing enormously with the random
  seed.

**Cannot be claimed:**

- That this work beats the published benchmark. It does not, significantly.
- That the geometry features help. They do not, measurably.
- That the published results are wrong. Two discrepancies are documented; the
  question is open.

**Not built here:** no dataset was collected, no X-rays were taken, no patients
were involved. The data is Ege University's. This work reads it correctly and
measures what happens.

## 10. Limitations

- **Resolution.** 227 × 227 crops with detail already lost. No fine geometry is
  recoverable.
- **No physical scale.** No pixel spacing and no CBCT images ship with the data, so
  distances cannot be expressed in millimetres. Any such claim would be invented.
- **Label quality.** Inter-rater agreement between the two radiologists who read
  the panoramic images was Cohen's kappa 0.43 — moderate. No model can be reliably
  better than its ground truth.
- **A cropping artefact.** The molar's vertical position inside the crop alone
  predicts the label at AUC 0.658. That is not anatomy; it is how the crops were
  cut, and a model can partly exploit it.
- **Possible patient-level leakage.** 1,478 molars come from 1,010 patients, so
  roughly 468 patients contributed both left and right. If the same patient appears
  in training and testing, results are inflated. Patient IDs are not released, so
  this could not be checked.
- **From-scratch CNNs.** No pretrained weights were available in the build
  environment.
- **No clinical review.** No dental clinician has reviewed the interpretation.

## 11. How to verify any of this

```bash
python3 scripts/00_download_data.py     # Kaggle, ~17 MB
python3 verify.py data/raw              # under a minute
```

`verify.py` checks the four data-quality claims independently — it reads the raw
downloaded files directly and does not use the rest of the pipeline, so a bug
upstream cannot fake a pass. It prints the actual counts, not just PASS.

The performance claims need model training: scripts 16 (bootstrap) and 17 (seeds).

## 12. Where this goes

The contribution is a data-quality and methodology finding, not a performance one.
Stated in one sentence: *this public dataset has packaging defects that mislabel
about half of it, and the standard way results are reported on it is unreliable —
here is the evidence, and here is working code.*

The intended venue is a **Matters Arising** submission to *Scientific Reports*,
where the original paper appeared. The format fits: under 1,200 words, one or two
figures, measured in tone, and no article processing charge. Such pieces are
permanently linked to the paper they discuss.

Open items: a reply from the original authors about the Table 2 discrepancies, and
a request for patient IDs so the leakage question can be settled.

---

## Glossary

| Term | Meaning |
|---|---|
| **Panoramic radiograph / OPG** | Single flat X-ray of the whole jaw. Cheap, low dose, 2D. |
| **CBCT** | Cone-beam CT. A 3D scan. More expensive, more radiation, definitive here. |
| **Third molar (M3M)** | Wisdom tooth. |
| **Inferior alveolar canal (IAC)** | The tunnel carrying the nerve that supplies the lower lip and chin. |
| **Sensitivity** | Of the patients who truly have contact, the fraction the model catches. |
| **Specificity** | Of the patients who truly do not, the fraction the model correctly clears. |
| **AUC** | Pick one true-contact and one true-non-contact case at random; AUC is the chance the model scores the first higher. 0.5 = chance, 1.0 = perfect. |
| **Confidence interval** | The range the true value probably lies in, given that the test set is only a sample. If two intervals overlap heavily, the difference may be noise. |
| **Decision threshold** | The cut-off score above which a case is called "contact". Moving it trades sensitivity against specificity. |
| **Cohen's kappa** | Agreement between two raters, corrected for chance. 0.41–0.60 is "moderate". |
| **Monte Carlo cross-validation** | Repeatedly splitting the data at random and averaging, instead of using one fixed split. |
