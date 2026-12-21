# IAN proximity from panoramic radiographs: what is already published

## The core finding

The MVP described in the brief has been built and published repeatedly since 2019, in both of the forms the brief proposes as alternatives. A PRISMA systematic review searching through February 2026 found 29 studies on AI assessment of the mandibular canal–third molar relationship, 15 of them on panoramic radiographs alone and 5 on both panoramic and CBCT, reporting accuracy of roughly 80–97% and AUC 0.84–0.98 ([Araujo 2026](https://doi.org/10.1186/s12903-026-08872-9)). A second meta-analysis restricted to deep learning classification of contact status on panoramic images appeared the same year ([Al Salieti 2025](https://doi.org/10.3389/fdmed.2025.1534406)) (not read in full). Neither the segmentation path nor the detection path is new, so the project needs a different claim to be worth a professor's attention.

## What each proposed path already is

### The U-Net segmentation path

Separate U-Net segmentation of the canal and the third molar on panoramic images dates to the first paper in the area ([Vinayahalingam 2019](https://doi.org/10.1038/s41598-019-45487-3)) (not read in full), was extended with transfer learning on small datasets ([Ariji 2022](https://doi.org/10.1016/j.oooo.2022.05.014)) (not read in full), and has since been pushed to multi-device training across imaging units, reaching a mean Dice of 85.7% for the canal ([Aung 2024](https://doi.org/10.5624/isd.20230245)) (not read in full). A 2025 paper reports U-Net annotation accuracy of 0.97 followed by transfer-learning classification into four relationship classes ([Klaib 2025](https://doi.org/10.1038/s41598-025-17753-0)) (not read in full).

### The YOLO detection path

Detector-based localization of both structures with downstream contact classification is equally well covered: MM3-IANnet built on this design ([Zhu 2021](https://doi.org/10.3390/diagnostics11091664)) (not read in full), a YOLO-driven model was framed explicitly as a decision aid for whether to order CBCT ([Takebe 2023](https://doi.org/10.1016/j.jds.2022.12.008)) (not read in full), and a four-institution study compared RetinaNet, YOLOv3 and EfficientDet-D4 on 901 molars from 518 patients with CBCT as the reference standard ([Jeon 2023](https://doi.org/10.1038/s41598-023-49512-4)). Plain classification backbones have been compared repeatedly as well ([Fukuda 2020](https://doi.org/10.1016/j.oooo.2020.04.005); [Sukegawa 2022](https://doi.org/10.1038/s41598-022-21408-9); [Lo Casto 2023](https://doi.org/10.3390/life13071441)) (none read in full).

### The explainable distance score

The specific selling point of the brief — a transparent geometric distance rather than a black-box classifier — is the part that is most clearly taken. A study on 863 panoramic radiographs segmented canal and molar with a MobileNetV2-backed U-Net, thinned the canal to its midline with the Zhang–Suen algorithm, computed signed distances from the molar to the canal midline and lower contour by fast marching, and classified the relationship by explicit sign rules, reaching weighted accuracy 0.951 and F1 0.938 on a 130-image hold-out set ([Kempers 2023](https://doi.org/10.1016/j.jdent.2023.104519)). That is the proposed architecture, already validated, three years ago.

## Where the gaps actually are

### Distance is still never reported in millimetres

Kempers and colleagues compute signed distance but keep it in pixel space and never convert to millimetres or state a threshold in physical units, and they explicitly note that their pipeline omits the radiographic risk signs ([Kempers 2023](https://doi.org/10.1016/j.jdent.2023.104519)). Millimetre-resolved proximity has been achieved only on CBCT, by reconstructing both structures in 3D and applying a KD-tree nearest-point search ([Lyu 2025](https://doi.org/10.1186/s12903-025-06539-5)) (not read in full). On panoramic radiographs, with their variable and anisotropic magnification, no published work calibrates predicted distance to millimetres against a CBCT-measured ground truth. A project that regressed a calibrated millimetre distance with honest error bars, rather than classifying into contact and non-contact, would be making a claim the field has not made.

### Generalization across devices remains poor

The reported 80–97% range comes mostly from single-centre retrospective data. Most included studies had moderate-to-high QUADAS-2 risk of bias in the Index Test or Flow and Timing domains, patient selection was often unclear, dataset splits were incompletely reported and data leakage was possible, and external validation was limited or absent ([Araujo 2026](https://doi.org/10.1186/s12903-026-08872-9)). A simulated multi-centre experiment makes the cost concrete: locally trained ResNet-34 models reached AUC 0.619–0.734 across clients against 0.831 for centralized training ([Rubak 2026](https://doi.org/10.3390/app16126154)) (not read in full). Honest cross-device evaluation, not another in-domain accuracy number, is the open problem.

### Panoramic signs cap what any model can do

A meta-analysis of the Rood and Shehab signs found that only three of seven had a diagnostic odds ratio excluding 1 — darkening of the root 3.92 (1.97–7.80), interruption of the white line 3.96 (1.09–14.39), and diversion of the canal 8.18 (3.31–20.20) — with sensitivities of 0.54, 0.37 and 0.27 respectively, negative predictive values adding only 0.2–2.5 percentage points over pre-test probability, and heterogeneity for specificity of I² 91–98% ([Othman 2026](https://doi.org/10.3390/jcm15218315)). The authors conclude the signs are informative when present rather than when absent. Any panoramic-only risk score inherits this ceiling, which is why the best multi-device panoramic result against a CBCT reference was 78.65% accuracy with 82.02% sensitivity ([Jeon 2023](https://doi.org/10.1038/s41598-023-49512-4)) rather than the 95% figures from single-centre work. Stating that ceiling up front is itself a contribution, since much of the literature does not.

### The decision, not the classification, is unmodelled

Several papers frame the task as triage — deciding which patients need CBCT ([Takebe 2023](https://doi.org/10.1016/j.jds.2022.12.008); [Rubak 2026](https://doi.org/10.3390/app16126154)) (neither read in full) — but none reports calibration or selective prediction for that decision. Calibrated deferral is established elsewhere in dental imaging, including evidential uncertainty with clinician deferral for periapical grading and an explicit, ultimately negative, test of uncertainty-based triage for radiographic bone loss. Whether a calibrated referral policy on panoramic images saves CBCT scans at a fixed miss rate is an unanswered question with a clean evaluation.

### Outcomes are a proxy

Almost every study validates against CBCT-confirmed contact rather than postoperative nerve injury, which is the thing clinicians care about. Work linking prediction to actual injury is rare and comparatively weak: a contrastive-learning model with Bayesian hyperparameter tuning on 902 panoramic radiographs and 1,500 CBCT images underperformed on the panoramic arm ([Yoon 2025](https://doi.org/10.1093/dmfr/twaf069)) (not read in full).

## The dataset problem

The Kaggle dataset in the brief is almost certainly the wrong starting point, because a purpose-built public alternative now exists. A 2025 paper introduces what it describes as the first publicly accessible panoramic dataset with semantic annotations for 1,478 inferior alveolar canals and third molars from 1,010 patients, deliberately including false-positive contacts, with CBCT as the gold standard, and its stated future work is precisely automated segmentation of both structures on panoramic images ([Ulusoy 2025](https://doi.org/10.1038/s41598-024-82915-5)) (not read in full). Two further public resources exist for narrower tasks: a 1,317-image mandibular third molar presence dataset derived from the UESB radiographs ([Kayadibi 2025](https://doi.org/10.1016/j.ijmedinf.2024.105724)) (not read in full), and Molar48-OPG, a Zenodo release of pixel-level masks for tooth 48 with orientation labels, published November 2026. For CBCT, the ToothFairy dataset remains the reference public release ([Cipriano 2022](https://doi.org/10.1109/ACCESS.2022.3144840)) (not read in full). Starting from annotated canal and molar masks with a CBCT-verified label removes the three to four hours of hand labelling the brief budgets for, and more importantly gives a reference standard that hand-drawn boxes on raw Kaggle images cannot.

## What to build instead

The most defensible reframing keeps the brief's engineering and changes its claim. Train the segmentation stage on the public annotated panoramic dataset, regress a millimetre-calibrated minimum root-to-canal distance against the CBCT-derived ground truth rather than classifying contact, report the error distribution honestly, add a calibrated confidence with a deferral threshold, and evaluate on images from a device or centre held out entirely — the Kaggle dataset becoming the external test set rather than the training set. That yields three claims the literature does not currently support: a physical-unit distance on 2D panoramic images, a referral policy evaluated at a fixed miss rate, and cross-device generalization measured rather than assumed. It is also still buildable in the original one-to-two week window, because the segmentation component is the part that already has public labels.
