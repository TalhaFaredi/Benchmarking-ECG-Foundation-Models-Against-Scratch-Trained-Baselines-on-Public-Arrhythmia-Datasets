# Five ECG classifiers on six PhysioNet datasets, each on its native leads: full report

Publication repository note. This report records the completed experiments and the original lightweight supplementary ZIP. The Git repository additionally contains all 142 weight files via Git LFS. For checkpoint downloads, artifact checks, and updated reproduction steps, see [checkpoint guide](docs/WEIGHTS.md), [reproduction guide](docs/REPRODUCIBILITY.md), and [study notes](docs/STUDY_NOTES.md).

This report documents the data, preprocessing, models, training, evaluation and results of the study,
and the code that produced them. The tables are copied by `build_package.py` from the files written
during training and evaluation.

**Contents:** [1 Summary](#1-summary) · [2 Data](#2-data) · [3 Preprocessing](#3-preprocessing) ·
[4 Models](#4-models) · [5 Training and validation](#5-training-and-validation) ·
[6 Evaluation and statistics](#6-evaluation-and-statistics) · [7 Results](#7-results) ·
[8 Shared models](#8-shared-models-one-model-for-all-six-datasets) · [9 Limitations](#9-limitations) ·
[10 Code guide](#10-code-guide) · [11 Reproducing the study](#11-reproducing-the-study) ·
[Appendix A: settings](#appendix-a-all-settings) · [Appendix B: code hashes](#appendix-b-hashes-of-the-locked-code)

## 1. Summary

**Question.** How do three ECG classifiers trained from random weights (ResNet, ResNet + Transformer,
CNN + BiGRU) compare with two fine-tuned foundation models (ECGFounder, CLEF) when each dataset is used
with the leads it was recorded with?

**Design.** 5 models × 6 datasets × 3 seeds = 90 separately trained classifiers. MITDB, SVDB, AFDB and
LTAFDB have two leads, so their models have two input channels. Icentia11k and CinC 2017 have one lead,
so their models have one. None of the datasets has 12 leads. All models of a dataset share the same
windows, labels, split, loss, batch size, stopping rule and test procedure.

**Test macro-F1** (mean ± SD over 3 seeds; bold = highest mean, which does not by itself mean a
significant difference):

| Dataset | ResNet | ResNet + Transformer | CNN + BiGRU | ECGFounder | CLEF |
|---|---|---|---|---|---|
| MITDB | 0.604 ± 0.052 | 0.630 ± 0.017 | **0.645 ± 0.046** | 0.631 ± 0.010 | 0.516 ± 0.004 |
| SVDB | **0.716 ± 0.022** | 0.711 ± 0.020 | 0.674 ± 0.051 | 0.674 ± 0.000 | 0.547 ± 0.004 |
| AFDB | 0.717 ± 0.034 | 0.824 ± 0.030 | 0.779 ± 0.106 | **0.985 ± 0.001** | 0.618 ± 0.019 |
| LTAFDB | 0.895 ± 0.028 | 0.886 ± 0.020 | 0.854 ± 0.042 | **0.944 ± 0.002** | 0.853 ± 0.010 |
| Icentia11k | 0.889 ± 0.031 | 0.857 ± 0.051 | 0.945 ± 0.006 | **0.996 ± 0.001** | 0.850 ± 0.008 |
| CinC 2017 | 0.719 ± 0.028 | 0.753 ± 0.006 | **0.755 ± 0.013** | 0.714 ± 0.041 | 0.718 ± 0.008 |

**Test accuracy** (mean ± SD over 3 seeds):

| Dataset | ResNet | ResNet + Transformer | CNN + BiGRU | ECGFounder | CLEF |
|---|---|---|---|---|---|
| MITDB | 0.920 ± 0.017 | 0.934 ± 0.010 | 0.933 ± 0.015 | **0.936 ± 0.004** | 0.889 ± 0.004 |
| SVDB | **0.887 ± 0.009** | 0.866 ± 0.028 | 0.864 ± 0.010 | 0.886 ± 0.001 | 0.815 ± 0.008 |
| AFDB | 0.718 ± 0.035 | 0.829 ± 0.031 | 0.782 ± 0.110 | **0.986 ± 0.001** | 0.636 ± 0.021 |
| LTAFDB | 0.898 ± 0.027 | 0.888 ± 0.021 | 0.855 ± 0.042 | **0.945 ± 0.002** | 0.861 ± 0.009 |
| Icentia11k | 0.960 ± 0.009 | 0.952 ± 0.016 | 0.980 ± 0.002 | **0.998 ± 0.000** | 0.941 ± 0.002 |
| CinC 2017 | 0.785 ± 0.019 | 0.813 ± 0.002 | **0.816 ± 0.005** | 0.758 ± 0.055 | 0.785 ± 0.005 |

**Main findings.** "Significant" means a Holm-adjusted p below 0.05 in the paired, subject-level
bootstrap (section 7.6).

* **AF detection.** ECGFounder has the highest macro-F1 on all three AF datasets. On Icentia11k it is
  significantly better than each of the other four models. On LTAFDB it is significantly better than
  ResNet + Transformer and CNN + BiGRU, but not than ResNet (p = 0.175) or CLEF (p = 0.168). AFDB has
  only 3 test patients, so no interval or test is given.
* **Beat classification.** On MITDB and SVDB no model is significantly best by macro-F1. The significant
  macro-F1 differences all involve CLEF scoring lower: against CNN + BiGRU on MITDB, and against ResNet
  and ResNet + Transformer on SVDB. By macro AUROC on MITDB, ECGFounder (0.961) is significantly better
  than ResNet, CNN + BiGRU and CLEF.
* **CinC 2017.** CNN + BiGRU (0.755) and ResNet + Transformer (0.753) are level. CNN + BiGRU is
  significantly better than ECGFounder by macro-F1 (p = 0.020), but not by macro AUROC (p = 0.285).
* **Supraventricular beats on MITDB are detected poorly by every model:** the highest mean F1 for class S
  is 0.160 (ECGFounder), although the accuracy of four of the five models is between 0.92 and 0.94.
  Accuracy alone hides this.
* **Pre-training alone does not explain the ranking.** ECGFounder and CLEF have the same architecture and
  the same fine-tuning settings, yet CLEF has the lowest mean macro-F1 on every dataset except CinC 2017.

**Shared models (section 8).** In a second experiment, one model per architecture and seed was trained on
all six datasets together (15 fits) and tested on the same test windows. Mean test macro-F1 over the six
datasets and three seeds:

| Model | Separate models | Shared model | Difference |
|---|---|---|---|
| ResNet | 0.757 | 0.788 | +0.032 |
| ResNet + Transformer | 0.777 | 0.815 | +0.038 |
| CNN + BiGRU | 0.775 | 0.831 | +0.055 |
| ECGFounder | 0.824 | 0.863 | +0.039 |
| CLEF | 0.684 | 0.769 | +0.085 |

* Every architecture has a higher mean with shared training, and ECGFounder remains the best model.
* In the per-dataset comparison (section 8.4; AFDB not tested), 9 of the 25 macro-F1 differences are
  significantly in favour of the shared model and 1 (ResNet on SVDB, −0.031) is significantly in favour of
  the separate models; the other 15 are not significant.
* The F1 of the shared ECGFounder for supraventricular beats on MITDB is 0.444 (separate: 0.160).
* Shared and separate training differ in more than the sharing (batch composition, number of steps,
  one selected epoch for all datasets), so the difference is the effect of the whole shared setup.

## 2. Data

### 2.1 Datasets, windows and class counts

| Dataset | Task | Classes | Leads | Native Hz | Subjects train / val / test | Windows train / val / test | Test units | Excluded windows |
|---|---|---|---|---|---|---|---|---|
| MITDB | beat | N / S / V | 2 | 360 | 17 / 4 / 22 | 37,216 / 11,154 / 49,039 | 49,039 | none |
| SVDB | beat | N / S / V | 2 | 128 | 54 / 12 / 12 | 127,446 / 26,275 / 29,746 | 29,746 | none |
| AFDB | af | non-AF / AF | 2 | 250 | 17 / 3 / 3 | 62,242 / 11,046 / 11,046 | 11,046 | none |
| LTAFDB | af | non-AF / AF | 2 | 128 | 58 / 13 / 13 | 116,000 / 105,062 / 107,645 | 107,645 | rhythm not annotated: 9,243; no usable channel: 22 |
| Icentia11k | af | non-AF / AF | 1 | 250 | 353 / 74 / 76 | 112,678 / 21,366 / 26,327 | 26,327 | rhythm not annotated: 60,861 |
| CinC 2017 | cinc | N / A / O / ~ | 1 | 300 | 5,968 / 1,280 / 1,280 | 20,059 / 4,353 / 4,268 | 1,280 | none |

| Dataset | Class | Train windows (subjects) | Validation windows (subjects) | Test windows (subjects) |
|---|---|---|---|---|
| MITDB | N (normal) | 33,932 (17) | 10,056 (4) | 44,005 (22) |
|  | S (SVEB) | 346 (12) | 459 (3) | 1,831 (16) |
|  | V (VEB) | 2,938 (12) | 639 (4) | 3,203 (16) |
|  | all | 37,216 (17) | 11,154 (4) | 49,039 (22) |
| SVDB | N (normal) | 110,012 (54) | 24,423 (12) | 27,005 (12) |
|  | S (SVEB) | 10,001 (51) | 653 (10) | 1,486 (12) |
|  | V (VEB) | 7,433 (49) | 1,199 (9) | 1,255 (9) |
|  | all | 127,446 (54) | 26,275 (12) | 29,746 (12) |
| AFDB | Non-AF | 41,246 (15) | 5,693 (3) | 3,771 (3) |
|  | AF | 20,996 (17) | 5,353 (3) | 7,275 (3) |
|  | all | 62,242 (17) | 11,046 (3) | 11,046 (3) |
| LTAFDB | Non-AF | 48,605 (41) | 36,053 (8) | 62,068 (12) |
|  | AF | 67,395 (57) | 69,009 (13) | 45,577 (13) |
|  | all | 116,000 (58) | 105,062 (13) | 107,645 (13) |
| Icentia11k | Non-AF | 101,750 (326) | 18,774 (66) | 23,587 (70) |
|  | AF | 10,928 (42) | 2,592 (9) | 2,740 (9) |
|  | all | 112,678 (353) | 21,366 (74) | 26,327 (76) |
| CinC 2017 | Normal | 11,781 (3553) | 2,533 (764) | 2,531 (759) |
|  | AF | 1,788 (532) | 380 (108) | 384 (118) |
|  | Other rhythm | 5,971 (1690) | 1,313 (364) | 1,234 (361) |
|  | Noisy | 519 (193) | 127 (44) | 119 (42) |
|  | all | 20,059 (5968) | 4,353 (1280) | 4,268 (1280) |

Notes:

* **MITDB** (MIT-BIH Arrhythmia Database, PhysioNet `mitdb/1.0.0`): MLII + one chest lead (of the 43 records used: V1 in 37, V5 in 3, V2 in 2, V4 in 1); subject = patient (one record each, except records 201 and 202 which are the same patient); split: Inter-patient de Chazal split: DS1 -> train/validation (validation = 209, 215, 223, 230), DS2 -> test. Paced records 102, 104, 107 and 217 are not used (AAMI EC57 practice). Record 201 is excluded from training: it is the same patient as test record 202. Record 114 stores its leads as (V5, MLII); they are swapped so that channel 0 is MLII in every record. Class weights in the loss: 0.605 / 5.000 / 2.055.
* **SVDB** (MIT-BIH Supraventricular Arrhythmia Database, PhysioNet `svdb/1.0.0`): two Holter leads (ECG1, ECG2; lead positions not documented); subject = patient (one record each); split: Random 70/15/15 by record, seed 42. Class weights in the loss: 0.621 / 2.061 / 2.391.
* **AFDB** (MIT-BIH Atrial Fibrillation Database, PhysioNet `afdb/1.0.0`): two Holter leads (ECG1, ECG2); subject = patient (one record each); split: Random 70/15/15 by record, seed 42. Records 00735 and 03665 have no signal files on PhysioNet and are not used. Class weights in the loss: 0.869 / 1.217.
* **LTAFDB** (Long Term AF Database, PhysioNet `ltafdb/1.0.0`): two Holter leads (both named ECG); subject = patient (one record each); split: Random 70/15/15 by record, seed 42. Training windows capped at 2,000 per patient (class-stratified, fixed seed); validation and test use every window. Training windows before / after the cap: 483,844 / 116,000. 15 windows had one flat or missing lead, which was set to zero. Class weights in the loss: 1.092 / 0.928.
* **Icentia11k** (Icentia11k (510-patient subset: 60 AF, 450 non-AF), PhysioNet `icentia11k-continuous-ecg/1.0`): one single-lead patch ECG; subject = patient; split: 70/15/15 by patient, stratified by patient AF status, seed 42. Segment s00 (about 70 min) of every patient. For an AF patient whose s00 has no AF window, the first later segment with at least one AF window is added (same rule in every split). Rhythm episodes are bracketed by '(X' and ')' tokens; unbracketed time has no rhythm label. Subjects of the split without any usable window (all windows excluded): train: p00069, p00209, p00348; val: p00152, p00332, p00485; test: p00094. Class weights in the loss: 0.744 / 2.271.
* **CinC 2017** (PhysioNet/CinC Challenge 2017 (training set), PhysioNet `challenge-2017/1.0.0`): one single-lead AliveCor ECG; subject = recording (no patient identifiers are distributed); split: 70/15/15 by recording, stratified by label, seed 42. Labels from REFERENCE-v3.csv, the final relabelled reference of the challenge. Class weights in the loss: 0.652 / 1.675 / 0.916 / 3.108.
* Beat datasets: one window per annotated beat, centred on it (AAMI N/S/V; F and Q beats are not used). AF datasets: non-overlapping 10 s windows, AF if at least half of the window lies inside an annotated AF episode; windows with less than half of their duration inside any annotated rhythm are excluded. CinC 2017: each recording is cut into ceil(duration / 10 s) evenly spaced crops; the scored unit is the recording (mean of its crops' probabilities).

### 2.2 Subject-level splits

Subject = patient, except CinC 2017, which distributes no patient identifiers (subject =
recording). The splits are the frozen seed-42 splits in `splits.json`:

* **MITDB:** inter-patient split of de Chazal et al.: DS1 for training and validation
  (validation records 209, 215, 223, 230), DS2 (22 records) for testing. The paced records
  102, 104, 107 and 217 are not used (AAMI EC57). Records 201 and 202 come from the same
  patient; 202 is a DS2 test record, so 201 is removed from training (17 training records).
  Record 114 stores MLII second; its channels are swapped so that channel 0 is MLII everywhere.
* **SVDB, AFDB, LTAFDB:** random 70/15/15 split of records (one record per patient). AFDB
  records 00735 and 03665 have no signal files and are not used.
* **Icentia11k:** 510 patients (60 with AF, 450 without), split 70/15/15 by patient,
  stratified by AF status (356 / 77 / 77). Segment s00 (about 70 min) of every patient is
  used; for an AF patient whose s00 contains no AF window, the first later segment with an AF
  window is added (same rule in every split). Seven patients (3 training, 3 validation,
  1 test) have no rhythm annotation in their s00, so all their windows are excluded (rule in
  section 2.3), leaving 353 / 74 / 76 patients with windows.
* **CinC 2017:** 8,528 recordings split 70/15/15, stratified by label. Labels are from
  `REFERENCE-v3.csv`, the final relabelled reference of the challenge.

No subject appears in more than one partition (checked when the splits are loaded, when the
cache is built, and in the tests).

### 2.3 Windows and labels

* **Beat datasets (MITDB, SVDB):** one 10 s window centred on every annotated beat of AAMI
  class N (N, L, R, e, j), S (A, a, J, S) or V (V, E). Fusion (F) and unclassifiable or
  paced (Q) beats are not used. Beats closer than 5 s to either end of a record are dropped.
* **AF datasets (AFDB, LTAFDB, Icentia11k):** consecutive non-overlapping 10 s windows from
  the start of each record. A window is AF if at least 50% of it lies inside an annotated
  `(AFIB` episode; every other rhythm (including atrial flutter) is non-AF. A window of which
  less than 50% lies inside any annotated rhythm episode has no known rhythm and is excluded
  (Icentia11k: 60,861 windows, mostly the unannotated gaps between its bracketed episodes;
  LTAFDB: 9,243).
* **CinC 2017:** each recording (9-61 s) is cut into k = ceil(duration / 10 s) evenly spaced
  10 s crops covering the whole recording; crop starts are multiples of 6 native samples so
  that every crop starts on an exact sample at 250 and 500 Hz. Recordings shorter than 10 s
  give one crop, zero-padded at the end. Crops inherit the recording label. The scored unit
  is the recording: the mean of its crops' softmax probabilities.
* **LTAFDB training cap:** LTAFDB records last about 24 h, so the training split is limited
  to 2,000 windows per patient (class-stratified random sample with a fixed seed per patient:
  483,844 candidate windows -> 116,000). Validation and test windows are never capped.
* A window in which no lead is usable is excluded (LTAFDB: 22 windows).

### 2.4 Lead check

The number of leads was read from the raw header of every record used and compared with the stored
arrays and with the first convolution of the trained models.

| Dataset | Records checked | Leads in every header | Lead names | Input channels of all five models |
|---|---|---|---|---|
| MITDB | 43 | 2 | MLII with V1 (37), V5 (3), V2 (2) or V4 (1) | 2 |
| SVDB | 78 | 2 | ECG1, ECG2 | 2 |
| AFDB | 23 | 2 | ECG1, ECG2 | 2 |
| LTAFDB | 84 | 2 | ECG, ECG | 2 |
| Icentia11k | 520 | 1 | ecg | 1 |
| CinC 2017 | 8,528 | 1 | ECG | 1 |

## 3. Preprocessing

1. All stored channels are read in physical units (mV) with `wfdb`.
2. Zero-phase 4th-order Butterworth band-pass 0.67-40 Hz (`scipy.signal.sosfiltfilt`) over the
   whole record at its native rate.
3. For each window, the filtered samples plus a 2 s guard on both sides are resampled with a
   polyphase filter (`scipy.signal.resample_poly`) to 250 Hz (ResNet, ResNet + Transformer,
   CNN + BiGRU) and to 500 Hz (ECGFounder, CLEF: their pre-training rate); the guard is then
   removed. Both rates therefore show exactly the same 10 s (2,500 or 5,000 samples per lead).
4. Each lead of each window is z-scored. A lead with SD below 0.001 mV (flat) or a missing
   sample is set to zero; this decision is made once per window and applied at both rates
   (LTAFDB: 15 windows with one zeroed lead).
5. Windows are stored as float16 (`cache/<dataset>/x250.npy`, `x500.npy`).

**Why these steps.** The high-pass edge removes baseline wander and the low-pass edge removes mains
interference and most muscle noise. Zero-phase filtering does not shift the waves in time. Filtering
the whole record and cutting windows with a guard keeps filter edge effects out of the windows.
Z-scoring removes differences in gain between recorders; absolute amplitude is lost as a consequence.
No step uses statistics of the training, validation or test split, so preprocessing cannot leak
information between them.

## 4. Models

| Model | Backbone | Initial weights | Input | Parameters |
|---|---|---|---|---|
| ResNet | Net1D residual CNN, 7 stages | random | 250 Hz | 1.64 M |
| ResNet + Transformer | 3-stage Net1D + 4-layer Transformer encoder | random | 250 Hz | 0.98 M |
| CNN + BiGRU | 3 convolution blocks + 2-layer bidirectional GRU | random | 250 Hz | 0.53 M |
| ECGFounder | Net1D, 7 stages, 1,024 features | released 1-lead checkpoint (`PKUDigitalHealth/ECGFounder`, `1_lead_ECGFounder.pth`) | 500 Hz | 30.66 M |
| CLEF | same Net1D layout | released CLEF-Medium checkpoint (`Nokia-Bell-Labs/ecg-foundation-model`, Zenodo 17572734) | 500 Hz | 30.66 M |

Exact parameter counts per dataset (they differ slightly with the number of leads and
classes) are in `results/tables/table2_models.csv`. The backbone code is the original
architecture code (`study/vendor/`, sources and SHA-256 in `vendor/SOURCES.json`).

* **Native leads:** every model's first layer takes the dataset's number of leads. Both
  foundation models were released as one-lead networks; for two leads the released first
  kernel is repeated for each lead and divided by the number of leads, which reproduces the
  released one-lead response exactly for identical leads (verified in the tests). Every other
  pre-trained tensor is loaded unchanged with a strict match, after the SHA-256 of the
  released file is verified. The pre-training classification layers are discarded.
* **Shared readout:** AF and CinC tasks: mean over time of the backbone's last feature
  sequence, then one linear layer. Beat task (the classified beat is at the window centre):
  the linear layer also receives the mean of a 31.25 frames/s feature sequence over the
  central ±0.2 s (ResNet after stage 2; ECGFounder and CLEF after stage 3; the output
  sequences of the Transformer and the BiGRU), so that every model can tell which of the
  ~12 beats in the window is to be classified.

### 4.1 Layer details

| Model | Layers |
|---|---|
| ResNet | Convolution (32 filters, kernel 16, stride 2), then 7 residual stages of 2 blocks with 32, 64, 64, 160, 160, 256 and 256 channels. Each stage halves the time axis. Blocks use batch normalization, Swish, grouped convolutions and squeeze-and-excitation. Last sequence: 256 features × 10 frames. |
| ResNet + Transformer | Convolution (64 filters, kernel 16, stride 2) and 3 residual stages (64, 128, 128 channels; 8× downsampling in total), giving 313 frames of 128 features. A learned position embedding and 4 pre-norm Transformer encoder layers follow (4 heads, feed-forward width 256, GELU, dropout 0.1), then layer normalization. |
| CNN + BiGRU | 3 blocks of convolution, batch normalization, ReLU and max-pooling by 2 (32, 64, 128 filters; kernels 7, 5, 3), giving 312 frames. Then a 2-layer bidirectional GRU with 128 units per direction and dropout 0.1 between its layers. |
| ECGFounder, CLEF | Convolution (64 filters, kernel 16, stride 2), then 7 residual stages with 64, 160, 160, 400, 400, 1,024 and 1,024 channels and 2, 2, 2, 3, 3, 4 and 4 blocks, without batch normalization. Last sequence: 1,024 features × 20 frames. |

Every model ends in one linear layer with one output per class.

## 5. Training and validation

**Seeds.** A seed fixes the random choices of one training run: initial weights, order of the training
windows, dropout and augmentation. Each model is trained with seeds 42, 43 and 44, and the results are
reported as mean ± SD. The subject split does not change with the seed.

**Validation.** Each dataset has a validation split whose subjects appear in neither training nor test.
It is used after every epoch for three decisions: the learning-rate schedule, early stopping and the
choice of the epoch to keep. The test split plays no part in them.

* AdamW (β = 0.9, 0.999; weight decay 1e-4), batch size 256, last incomplete batch dropped.
  Learning rate 3e-4 for randomly initialized weights (whole scratch models; the new head of
  the foundation models) and 1e-5 for pre-trained weights. The pre-trained backbone is frozen
  for the first 2 epochs (head only); the learning-rate schedule starts after that.
* ReduceLROnPlateau on validation macro-F1 (factor 0.5, patience 2 epochs, minimum 1e-7).
* Class-weighted cross-entropy, w_c = clip(sqrt(N / (K · n_c)), 0.5, 5) with n_c the training
  windows of class c (values per dataset in section 2.1).
* Augmentation: per-window random gain U(0.9, 1.1), the same for all leads, plus Gaussian
  noise with SD 0.01 (z units).
* bfloat16 autocast with float32 weights; gradient norm clipped at 1.0.
* In every epoch all models see the training windows in the same random order (the
  permutation depends only on seed, dataset and epoch).
* Epoch cap: max(30, ceil(6,000 / training steps per epoch)) = 42 for MITDB, 77 for CinC 2017
  and 30 for the other datasets, so that small training sets can take as many optimizer
  steps as they need. Early stopping after 6 epochs without improvement of validation
  macro-F1 (at least 5 epochs).
* Each fit trains on one GPU process. Two fits share the GPU at a time; this changes only
  speed, not results (deterministic kernels).

* After every epoch the whole validation split is evaluated. The selected weights are those of
  the epoch with the highest validation macro-F1 (argmax decisions; recording level for CinC
  2017). No decision threshold is tuned.
* The test split is never loaded during training or selection. After selection, every fit is
  evaluated on its test split exactly once. All models of a dataset are evaluated on the
  identical test windows (checked by a SHA-256 of the test window list).

## 6. Evaluation and statistics

* Scored unit: one window (one annotated beat for MITDB and SVDB, one 10 s window for the AF
  datasets), and one recording for CinC 2017.
* Accuracy; macro-F1 (unweighted mean of the per-class F1 over all classes of the task);
  balanced accuracy (mean per-class recall); macro AUROC and macro AUPRC (one-vs-rest,
  scikit-learn); per class precision, recall (sensitivity), specificity, F1, AUROC; for
  CinC 2017 also the official challenge score, the mean F1 of Normal, AF and Other.
* Each number is the mean over the three seeds; ± is the SD over seeds (training randomness).
* 95% confidence intervals: percentile intervals of the seed-mean metric over 2,000 bootstrap
  replicates that resample test subjects with replacement (seed 20261218). The same
  replicates are used for every model and seed (paired), and replicates in which a class has
  no test unit are left out. No interval is reported for a dataset with fewer than 10 test
  subjects (AFDB: 3 test patients).
* Model comparisons: difference of seed-mean metrics with a 95% CI and a two-sided p-value
  from the same paired replicates, Holm-adjusted over the 10 model pairs of each dataset and
  metric.

## 7. Results

### 7.1 Test results, mean ± SD over seeds

| Dataset | Metric | ResNet | ResNet + Transformer | CNN + BiGRU | ECGFounder | CLEF |
|---|---|---|---|---|---|---|
| MITDB | Accuracy | 0.920 ± 0.017 | 0.934 ± 0.010 | 0.933 ± 0.015 | **0.936 ± 0.004** | 0.889 ± 0.004 |
|  | Macro-F1 | 0.604 ± 0.052 | 0.630 ± 0.017 | **0.645 ± 0.046** | 0.631 ± 0.010 | 0.516 ± 0.004 |
|  | Balanced accuracy | 0.641 ± 0.022 | 0.651 ± 0.011 | 0.663 ± 0.016 | **0.677 ± 0.003** | 0.568 ± 0.002 |
|  | Macro AUROC | 0.918 ± 0.036 | 0.899 ± 0.074 | 0.838 ± 0.015 | **0.961 ± 0.004** | 0.850 ± 0.007 |
|  | Macro AUPRC | 0.691 ± 0.036 | 0.687 ± 0.016 | 0.676 ± 0.008 | **0.719 ± 0.009** | 0.573 ± 0.003 |
| SVDB | Accuracy | **0.887 ± 0.009** | 0.866 ± 0.028 | 0.864 ± 0.010 | 0.886 ± 0.001 | 0.815 ± 0.008 |
|  | Macro-F1 | **0.716 ± 0.022** | 0.711 ± 0.020 | 0.674 ± 0.051 | 0.674 ± 0.000 | 0.547 ± 0.004 |
|  | Balanced accuracy | 0.817 ± 0.008 | **0.823 ± 0.014** | 0.805 ± 0.020 | 0.715 ± 0.003 | 0.690 ± 0.012 |
|  | Macro AUROC | 0.955 ± 0.007 | 0.953 ± 0.016 | **0.956 ± 0.002** | 0.923 ± 0.002 | 0.896 ± 0.002 |
|  | Macro AUPRC | 0.748 ± 0.023 | **0.755 ± 0.064** | 0.737 ± 0.018 | 0.680 ± 0.004 | 0.617 ± 0.003 |
| AFDB | Accuracy | 0.718 ± 0.035 | 0.829 ± 0.031 | 0.782 ± 0.110 | **0.986 ± 0.001** | 0.636 ± 0.021 |
|  | Macro-F1 | 0.717 ± 0.034 | 0.824 ± 0.030 | 0.779 ± 0.106 | **0.985 ± 0.001** | 0.618 ± 0.019 |
|  | Balanced accuracy | 0.780 ± 0.028 | 0.865 ± 0.025 | 0.824 ± 0.075 | **0.987 ± 0.001** | 0.632 ± 0.019 |
|  | Macro AUROC | 0.908 ± 0.061 | 0.970 ± 0.017 | 0.958 ± 0.011 | **0.995 ± 0.001** | 0.679 ± 0.023 |
|  | Macro AUPRC | 0.887 ± 0.079 | 0.964 ± 0.025 | 0.957 ± 0.011 | **0.993 ± 0.001** | 0.681 ± 0.022 |
| LTAFDB | Accuracy | 0.898 ± 0.027 | 0.888 ± 0.021 | 0.855 ± 0.042 | **0.945 ± 0.002** | 0.861 ± 0.009 |
|  | Macro-F1 | 0.895 ± 0.028 | 0.886 ± 0.020 | 0.854 ± 0.042 | **0.944 ± 0.002** | 0.853 ± 0.010 |
|  | Balanced accuracy | 0.894 ± 0.031 | 0.890 ± 0.017 | 0.861 ± 0.040 | **0.943 ± 0.002** | 0.845 ± 0.010 |
|  | Macro AUROC | 0.940 ± 0.019 | 0.947 ± 0.007 | 0.939 ± 0.025 | **0.966 ± 0.004** | 0.918 ± 0.003 |
|  | Macro AUPRC | 0.936 ± 0.019 | 0.935 ± 0.011 | 0.934 ± 0.031 | **0.963 ± 0.008** | 0.922 ± 0.002 |
| Icentia11k | Accuracy | 0.960 ± 0.009 | 0.952 ± 0.016 | 0.980 ± 0.002 | **0.998 ± 0.000** | 0.941 ± 0.002 |
|  | Macro-F1 | 0.889 ± 0.031 | 0.857 ± 0.051 | 0.945 ± 0.006 | **0.996 ± 0.001** | 0.850 ± 0.008 |
|  | Balanced accuracy | 0.878 ± 0.047 | 0.825 ± 0.058 | 0.932 ± 0.015 | **0.995 ± 0.001** | 0.874 ± 0.018 |
|  | Macro AUROC | 0.984 ± 0.004 | 0.981 ± 0.005 | 0.993 ± 0.000 | **0.996 ± 0.000** | 0.962 ± 0.001 |
|  | Macro AUPRC | 0.914 ± 0.038 | 0.919 ± 0.037 | 0.980 ± 0.001 | **0.997 ± 0.000** | 0.813 ± 0.005 |
| CinC 2017 | Accuracy | 0.785 ± 0.019 | 0.813 ± 0.002 | **0.816 ± 0.005** | 0.758 ± 0.055 | 0.785 ± 0.005 |
|  | Macro-F1 | 0.719 ± 0.028 | 0.753 ± 0.006 | **0.755 ± 0.013** | 0.714 ± 0.041 | 0.718 ± 0.008 |
|  | Balanced accuracy | 0.720 ± 0.004 | 0.748 ± 0.009 | **0.779 ± 0.009** | 0.766 ± 0.038 | 0.756 ± 0.006 |
|  | Macro AUROC | 0.915 ± 0.001 | 0.932 ± 0.008 | **0.944 ± 0.000** | 0.939 ± 0.014 | 0.918 ± 0.005 |
|  | Macro AUPRC | 0.782 ± 0.006 | 0.820 ± 0.015 | 0.841 ± 0.006 | **0.858 ± 0.020** | 0.770 ± 0.015 |
|  | CinC F1 (N, A, O) | 0.737 ± 0.028 | 0.772 ± 0.007 | **0.789 ± 0.008** | 0.757 ± 0.055 | 0.727 ± 0.008 |

Mean ± SD over 3 seed(s) per cell. Bold = best mean in the row (ties at 3 decimals all bold). Macro metrics average all classes of the task with equal weight; decisions are the argmax class (no threshold tuning).

![Test macro-F1](results/figures/figure_macro_f1.png)

![Test macro AUROC](results/figures/figure_macro_auroc.png)

### 7.2 95% confidence intervals

| Dataset | Metric | ResNet | ResNet + Transformer | CNN + BiGRU | ECGFounder | CLEF |
|---|---|---|---|---|---|---|
| MITDB (22 test subjects) | Accuracy | 0.920 [0.848, 0.967] | 0.934 [0.863, 0.979] | 0.933 [0.867, 0.975] | 0.936 [0.861, 0.981] | 0.889 [0.811, 0.949] |
|  | Macro-F1 | 0.604 [0.519, 0.708] | 0.630 [0.545, 0.751] | 0.645 [0.588, 0.745] | 0.631 [0.507, 0.749] | 0.516 [0.426, 0.572] |
|  | Balanced accuracy | 0.641 [0.604, 0.752] | 0.651 [0.618, 0.771] | 0.663 [0.625, 0.787] | 0.677 [0.637, 0.811] | 0.568 [0.473, 0.626] |
|  | Macro AUROC | 0.918 [0.881, 0.959] | 0.899 [0.855, 0.972] | 0.838 [0.763, 0.958] | 0.961 [0.933, 0.986] | 0.850 [0.768, 0.921] |
| SVDB (12 test subjects) | Accuracy | 0.887 [0.791, 0.954] | 0.866 [0.754, 0.959] | 0.864 [0.755, 0.957] | 0.886 [0.791, 0.958] | 0.815 [0.707, 0.910] |
|  | Macro-F1 | 0.716 [0.600, 0.807] | 0.711 [0.577, 0.821] | 0.674 [0.543, 0.790] | 0.674 [0.450, 0.805] | 0.547 [0.378, 0.718] |
|  | Balanced accuracy | 0.817 [0.685, 0.859] | 0.823 [0.702, 0.876] | 0.805 [0.667, 0.855] | 0.715 [0.460, 0.817] | 0.690 [0.485, 0.793] |
|  | Macro AUROC | 0.955 [0.922, 0.979] | 0.953 [0.913, 0.982] | 0.956 [0.918, 0.980] | 0.923 [0.842, 0.974] | 0.896 [0.799, 0.949] |
| AFDB (3 test subjects) | Accuracy | 0.718 | 0.829 | 0.782 | 0.986 | 0.636 |
|  | Macro-F1 | 0.717 | 0.824 | 0.779 | 0.985 | 0.618 |
|  | Balanced accuracy | 0.780 | 0.865 | 0.824 | 0.987 | 0.632 |
|  | Macro AUROC | 0.908 | 0.970 | 0.958 | 0.995 | 0.679 |
| LTAFDB (13 test subjects) | Accuracy | 0.898 [0.821, 0.960] | 0.888 [0.800, 0.960] | 0.855 [0.749, 0.939] | 0.945 [0.898, 0.985] | 0.861 [0.736, 0.952] |
|  | Macro-F1 | 0.895 [0.804, 0.957] | 0.886 [0.784, 0.959] | 0.854 [0.735, 0.937] | 0.944 [0.886, 0.985] | 0.853 [0.723, 0.944] |
|  | Balanced accuracy | 0.894 [0.811, 0.961] | 0.890 [0.804, 0.961] | 0.861 [0.765, 0.942] | 0.943 [0.883, 0.986] | 0.845 [0.732, 0.947] |
|  | Macro AUROC | 0.940 [0.866, 0.994] | 0.947 [0.872, 0.996] | 0.939 [0.868, 0.993] | 0.966 [0.903, 0.999] | 0.918 [0.834, 0.988] |
| Icentia11k (76 test subjects) | Accuracy | 0.960 [0.921, 0.989] | 0.952 [0.911, 0.984] | 0.980 [0.962, 0.993] | 0.998 [0.997, 1.000] | 0.941 [0.892, 0.979] |
|  | Macro-F1 | 0.889 [0.780, 0.958] | 0.857 [0.737, 0.939] | 0.945 [0.885, 0.977] | 0.996 [0.989, 0.999] | 0.850 [0.720, 0.932] |
|  | Balanced accuracy | 0.878 [0.783, 0.953] | 0.825 [0.710, 0.943] | 0.932 [0.863, 0.983] | 0.995 [0.988, 1.000] | 0.874 [0.787, 0.951] |
|  | Macro AUROC | 0.984 [0.960, 0.998] | 0.981 [0.958, 0.995] | 0.993 [0.982, 0.999] | 0.996 [0.986, 1.000] | 0.962 [0.921, 0.991] |
| CinC 2017 (1,280 test subjects) | Accuracy | 0.785 [0.767, 0.803] | 0.813 [0.794, 0.830] | 0.816 [0.796, 0.836] | 0.758 [0.738, 0.778] | 0.785 [0.764, 0.807] |
|  | Macro-F1 | 0.719 [0.685, 0.748] | 0.753 [0.720, 0.784] | 0.755 [0.722, 0.786] | 0.714 [0.681, 0.743] | 0.718 [0.682, 0.751] |
|  | Balanced accuracy | 0.720 [0.686, 0.754] | 0.748 [0.708, 0.785] | 0.779 [0.742, 0.812] | 0.766 [0.731, 0.798] | 0.756 [0.723, 0.790] |
|  | Macro AUROC | 0.915 [0.904, 0.927] | 0.932 [0.921, 0.943] | 0.944 [0.935, 0.953] | 0.939 [0.929, 0.948] | 0.918 [0.907, 0.930] |
|  | CinC F1 (N, A, O) | 0.737 [0.711, 0.760] | 0.772 [0.746, 0.795] | 0.789 [0.764, 0.812] | 0.757 [0.731, 0.782] | 0.727 [0.696, 0.756] |

95% percentile intervals of the seed-mean metric, 2000 bootstrap replicates resampling test subjects (patients; recordings for CinC 2017), identical replicates for all models. No interval for datasets with fewer than 10 test subjects.

### 7.3 Mean over the six datasets

| Model | Datasets | Accuracy | Macro-F1 | Balanced accuracy | Macro AUROC |
|---|---|---|---|---|---|
| ResNet | 6 of 6 | 0.861 | 0.757 | 0.789 | 0.937 |
| ResNet + Transformer | 6 of 6 | 0.880 | 0.777 | 0.800 | 0.947 |
| CNN + BiGRU | 6 of 6 | 0.872 | 0.775 | 0.811 | 0.938 |
| ECGFounder | 6 of 6 | 0.918 | 0.824 | 0.847 | 0.963 |
| CLEF | 6 of 6 | 0.821 | 0.684 | 0.728 | 0.871 |

Unweighted mean over datasets with different tasks and difficulty; a descriptive summary only.

### 7.4 Per-class results of every model

| Dataset | Model | Class | Test units | Precision | Recall | Specificity | F1 | AUROC |
|---|---|---|---|---|---|---|---|---|
| MITDB | ResNet | N (normal) | 44,005 | 0.960 ± 0.005 | 0.957 ± 0.018 | 0.650 ± 0.044 | 0.958 ± 0.009 | 0.927 ± 0.026 |
|  |  | S (SVEB) | 1,831 | 0.278 ± 0.089 | 0.075 ± 0.034 | 0.992 ± 0.006 | 0.113 ± 0.036 | 0.844 ± 0.083 |
|  |  | V (VEB) | 3,203 | 0.645 ± 0.178 | 0.893 ± 0.041 | 0.961 ± 0.024 | 0.740 ± 0.112 | 0.983 ± 0.006 |
| MITDB | ResNet + Transformer | N (normal) | 44,005 | 0.964 ± 0.012 | 0.972 ± 0.011 | 0.680 ± 0.109 | 0.968 ± 0.005 | 0.925 ± 0.064 |
|  |  | S (SVEB) | 1,831 | 0.244 ± 0.045 | 0.083 ± 0.037 | 0.990 ± 0.003 | 0.122 ± 0.047 | 0.783 ± 0.164 |
|  |  | V (VEB) | 3,203 | 0.727 ± 0.136 | 0.898 ± 0.048 | 0.975 ± 0.017 | 0.800 ± 0.095 | 0.989 ± 0.005 |
| MITDB | CNN + BiGRU | N (normal) | 44,005 | 0.960 ± 0.003 | 0.968 ± 0.018 | 0.649 ± 0.028 | 0.964 ± 0.009 | 0.870 ± 0.007 |
|  |  | S (SVEB) | 1,831 | 0.205 ± 0.045 | 0.084 ± 0.035 | 0.986 ± 0.009 | 0.114 ± 0.034 | 0.652 ± 0.035 |
|  |  | V (VEB) | 3,203 | 0.802 ± 0.170 | 0.938 ± 0.031 | 0.981 ± 0.020 | 0.856 ± 0.097 | 0.993 ± 0.003 |
| MITDB | ECGFounder | N (normal) | 44,005 | 0.980 ± 0.001 | 0.969 ± 0.005 | 0.831 ± 0.009 | 0.975 ± 0.002 | 0.979 ± 0.001 |
|  |  | S (SVEB) | 1,831 | 0.293 ± 0.035 | 0.110 ± 0.007 | 0.990 ± 0.001 | 0.160 ± 0.012 | 0.910 ± 0.010 |
|  |  | V (VEB) | 3,203 | 0.631 ± 0.025 | 0.952 ± 0.002 | 0.961 ± 0.004 | 0.759 ± 0.017 | 0.993 ± 0.001 |
| MITDB | CLEF | N (normal) | 44,005 | 0.945 ± 0.001 | 0.935 ± 0.004 | 0.521 ± 0.005 | 0.940 ± 0.002 | 0.832 ± 0.003 |
|  |  | S (SVEB) | 1,831 | 0.030 ± 0.005 | 0.009 ± 0.003 | 0.989 ± 0.005 | 0.013 ± 0.004 | 0.797 ± 0.018 |
|  |  | V (VEB) | 3,203 | 0.490 ± 0.016 | 0.759 ± 0.008 | 0.945 ± 0.004 | 0.596 ± 0.010 | 0.921 ± 0.000 |
| SVDB | ResNet | N (normal) | 27,005 | 0.988 ± 0.001 | 0.898 ± 0.009 | 0.891 ± 0.012 | 0.941 ± 0.006 | 0.957 ± 0.004 |
|  |  | S (SVEB) | 1,486 | 0.299 ± 0.010 | 0.814 ± 0.043 | 0.900 ± 0.005 | 0.437 ± 0.015 | 0.935 ± 0.008 |
|  |  | V (VEB) | 1,255 | 0.812 ± 0.116 | 0.739 ± 0.023 | 0.992 ± 0.006 | 0.771 ± 0.047 | 0.974 ± 0.010 |
| SVDB | ResNet + Transformer | N (normal) | 27,005 | 0.990 ± 0.003 | 0.873 ± 0.034 | 0.911 ± 0.029 | 0.928 ± 0.018 | 0.959 ± 0.020 |
|  |  | S (SVEB) | 1,486 | 0.258 ± 0.037 | 0.809 ± 0.066 | 0.874 ± 0.032 | 0.389 ± 0.035 | 0.927 ± 0.028 |
|  |  | V (VEB) | 1,255 | 0.852 ± 0.004 | 0.786 ± 0.071 | 0.994 ± 0.000 | 0.816 ± 0.040 | 0.974 ± 0.002 |
| SVDB | CNN + BiGRU | N (normal) | 27,005 | 0.992 ± 0.001 | 0.873 ± 0.011 | 0.932 ± 0.006 | 0.929 ± 0.006 | 0.962 ± 0.007 |
|  |  | S (SVEB) | 1,486 | 0.280 ± 0.018 | 0.834 ± 0.111 | 0.886 ± 0.024 | 0.417 ± 0.013 | 0.938 ± 0.010 |
|  |  | V (VEB) | 1,255 | 0.718 ± 0.300 | 0.708 ± 0.090 | 0.978 ± 0.032 | 0.677 ± 0.153 | 0.967 ± 0.014 |
| SVDB | ECGFounder | N (normal) | 27,005 | 0.966 ± 0.001 | 0.914 ± 0.001 | 0.687 ± 0.005 | 0.940 ± 0.001 | 0.920 ± 0.002 |
|  |  | S (SVEB) | 1,486 | 0.241 ± 0.006 | 0.484 ± 0.003 | 0.920 ± 0.002 | 0.322 ± 0.006 | 0.874 ± 0.001 |
|  |  | V (VEB) | 1,255 | 0.771 ± 0.017 | 0.748 ± 0.008 | 0.990 ± 0.001 | 0.759 ± 0.006 | 0.974 ± 0.002 |
| SVDB | CLEF | N (normal) | 27,005 | 0.973 ± 0.002 | 0.836 ± 0.011 | 0.771 ± 0.023 | 0.899 ± 0.006 | 0.900 ± 0.002 |
|  |  | S (SVEB) | 1,486 | 0.218 ± 0.007 | 0.571 ± 0.018 | 0.892 ± 0.007 | 0.315 ± 0.006 | 0.856 ± 0.004 |
|  |  | V (VEB) | 1,255 | 0.316 ± 0.015 | 0.664 ± 0.033 | 0.937 ± 0.007 | 0.428 ± 0.007 | 0.933 ± 0.002 |
| AFDB | ResNet | Non-AF | 3,771 | 0.549 ± 0.032 | 0.978 ± 0.005 | 0.582 ± 0.051 | 0.703 ± 0.027 | 0.908 ± 0.060 |
|  |  | AF | 7,275 | 0.981 ± 0.006 | 0.582 ± 0.051 | 0.978 ± 0.005 | 0.730 ± 0.042 | 0.909 ± 0.061 |
| AFDB | ResNet + Transformer | Non-AF | 3,771 | 0.672 ± 0.041 | 0.980 ± 0.007 | 0.751 ± 0.044 | 0.797 ± 0.030 | 0.970 ± 0.017 |
|  |  | AF | 7,275 | 0.986 ± 0.005 | 0.751 ± 0.044 | 0.980 ± 0.007 | 0.852 ± 0.030 | 0.970 ± 0.017 |
| AFDB | CNN + BiGRU | Non-AF | 3,771 | 0.645 ± 0.164 | 0.956 ± 0.040 | 0.692 ± 0.186 | 0.760 ± 0.097 | 0.958 ± 0.011 |
|  |  | AF | 7,275 | 0.971 ± 0.019 | 0.692 ± 0.186 | 0.956 ± 0.040 | 0.798 ± 0.115 | 0.958 ± 0.011 |
| AFDB | ECGFounder | Non-AF | 3,771 | 0.971 ± 0.002 | 0.990 ± 0.001 | 0.985 ± 0.001 | 0.980 ± 0.001 | 0.995 ± 0.001 |
|  |  | AF | 7,275 | 0.995 ± 0.001 | 0.985 ± 0.001 | 0.990 ± 0.001 | 0.990 ± 0.001 | 0.995 ± 0.001 |
| AFDB | CLEF | Non-AF | 3,771 | 0.475 ± 0.022 | 0.620 ± 0.030 | 0.644 ± 0.033 | 0.537 ± 0.020 | 0.679 ± 0.023 |
|  |  | AF | 7,275 | 0.766 ± 0.015 | 0.644 ± 0.033 | 0.620 ± 0.030 | 0.699 ± 0.022 | 0.679 ± 0.023 |
| LTAFDB | ResNet | Non-AF | 62,068 | 0.906 ± 0.040 | 0.920 ± 0.014 | 0.869 ± 0.059 | 0.913 ± 0.022 | 0.941 ± 0.020 |
|  |  | AF | 45,577 | 0.888 ± 0.020 | 0.869 ± 0.059 | 0.920 ± 0.014 | 0.878 ± 0.035 | 0.939 ± 0.019 |
| LTAFDB | ResNet + Transformer | Non-AF | 62,068 | 0.928 ± 0.029 | 0.875 ± 0.061 | 0.906 ± 0.047 | 0.899 ± 0.023 | 0.947 ± 0.007 |
|  |  | AF | 45,577 | 0.846 ± 0.059 | 0.906 ± 0.047 | 0.875 ± 0.061 | 0.873 ± 0.019 | 0.947 ± 0.007 |
| LTAFDB | CNN + BiGRU | Non-AF | 62,068 | 0.921 ± 0.026 | 0.818 ± 0.061 | 0.905 ± 0.031 | 0.866 ± 0.042 | 0.939 ± 0.025 |
|  |  | AF | 45,577 | 0.787 ± 0.057 | 0.905 ± 0.031 | 0.818 ± 0.061 | 0.841 ± 0.042 | 0.939 ± 0.025 |
| LTAFDB | ECGFounder | Non-AF | 62,068 | 0.946 ± 0.001 | 0.960 ± 0.003 | 0.925 ± 0.001 | 0.953 ± 0.002 | 0.966 ± 0.004 |
|  |  | AF | 45,577 | 0.945 ± 0.004 | 0.925 ± 0.001 | 0.960 ± 0.003 | 0.935 ± 0.002 | 0.966 ± 0.004 |
| LTAFDB | CLEF | Non-AF | 62,068 | 0.833 ± 0.010 | 0.950 ± 0.009 | 0.741 ± 0.018 | 0.888 ± 0.007 | 0.918 ± 0.003 |
|  |  | AF | 45,577 | 0.916 ± 0.014 | 0.741 ± 0.018 | 0.950 ± 0.009 | 0.819 ± 0.013 | 0.918 ± 0.003 |
| Icentia11k | ResNet | Non-AF | 23,587 | 0.974 ± 0.011 | 0.982 ± 0.004 | 0.775 ± 0.095 | 0.978 ± 0.005 | 0.984 ± 0.004 |
|  |  | AF | 2,740 | 0.831 ± 0.026 | 0.775 ± 0.095 | 0.982 ± 0.004 | 0.800 ± 0.058 | 0.984 ± 0.004 |
| Icentia11k | ResNet + Transformer | Non-AF | 23,587 | 0.962 ± 0.012 | 0.985 ± 0.007 | 0.665 ± 0.110 | 0.973 ± 0.009 | 0.981 ± 0.005 |
|  |  | AF | 2,740 | 0.837 ± 0.074 | 0.665 ± 0.110 | 0.985 ± 0.007 | 0.740 ± 0.093 | 0.981 ± 0.005 |
| Icentia11k | CNN + BiGRU | Non-AF | 23,587 | 0.985 ± 0.004 | 0.993 ± 0.002 | 0.872 ± 0.031 | 0.989 ± 0.001 | 0.993 ± 0.001 |
|  |  | AF | 2,740 | 0.934 ± 0.013 | 0.872 ± 0.031 | 0.993 ± 0.002 | 0.902 ± 0.011 | 0.992 ± 0.001 |
| Icentia11k | ECGFounder | Non-AF | 23,587 | 0.999 ± 0.000 | 0.999 ± 0.000 | 0.991 ± 0.002 | 0.999 ± 0.000 | 0.997 ± 0.000 |
|  |  | AF | 2,740 | 0.994 ± 0.001 | 0.991 ± 0.002 | 0.999 ± 0.000 | 0.992 ± 0.001 | 0.996 ± 0.000 |
| Icentia11k | CLEF | Non-AF | 23,587 | 0.975 ± 0.004 | 0.958 ± 0.003 | 0.790 ± 0.038 | 0.967 ± 0.001 | 0.960 ± 0.002 |
|  |  | AF | 2,740 | 0.687 ± 0.004 | 0.790 ± 0.038 | 0.958 ± 0.003 | 0.734 ± 0.015 | 0.964 ± 0.001 |
| CinC 2017 | ResNet | Normal | 759 | 0.854 ± 0.020 | 0.879 ± 0.045 | 0.780 ± 0.046 | 0.866 ± 0.012 | 0.904 ± 0.003 |
|  |  | AF | 118 | 0.767 ± 0.042 | 0.644 ± 0.140 | 0.979 ± 0.009 | 0.692 ± 0.069 | 0.952 ± 0.014 |
|  |  | Other rhythm | 361 | 0.670 ± 0.058 | 0.643 ± 0.051 | 0.872 ± 0.045 | 0.653 ± 0.005 | 0.832 ± 0.008 |
|  |  | Noisy | 42 | 0.641 ± 0.119 | 0.714 ± 0.119 | 0.985 ± 0.010 | 0.664 ± 0.059 | 0.974 ± 0.011 |
| CinC 2017 | ResNet + Transformer | Normal | 759 | 0.852 ± 0.018 | 0.920 ± 0.029 | 0.765 ± 0.041 | 0.884 ± 0.004 | 0.919 ± 0.005 |
|  |  | AF | 118 | 0.769 ± 0.016 | 0.740 ± 0.018 | 0.977 ± 0.002 | 0.754 ± 0.003 | 0.965 ± 0.008 |
|  |  | Other rhythm | 361 | 0.747 ± 0.034 | 0.624 ± 0.053 | 0.916 ± 0.022 | 0.678 ± 0.020 | 0.871 ± 0.008 |
|  |  | Noisy | 42 | 0.692 ± 0.080 | 0.706 ± 0.014 | 0.989 ± 0.004 | 0.697 ± 0.039 | 0.973 ± 0.012 |
| CinC 2017 | CNN + BiGRU | Normal | 759 | 0.862 ± 0.018 | 0.907 ± 0.036 | 0.786 ± 0.039 | 0.883 ± 0.008 | 0.929 ± 0.001 |
|  |  | AF | 118 | 0.817 ± 0.026 | 0.766 ± 0.043 | 0.983 ± 0.003 | 0.790 ± 0.022 | 0.979 ± 0.002 |
|  |  | Other rhythm | 361 | 0.759 ± 0.062 | 0.642 ± 0.054 | 0.917 ± 0.036 | 0.692 ± 0.006 | 0.884 ± 0.005 |
|  |  | Noisy | 42 | 0.561 ± 0.086 | 0.802 ± 0.060 | 0.978 ± 0.008 | 0.654 ± 0.037 | 0.985 ± 0.003 |
| CinC 2017 | ECGFounder | Normal | 759 | 0.908 ± 0.020 | 0.748 ± 0.095 | 0.888 ± 0.033 | 0.818 ± 0.053 | 0.906 ± 0.026 |
|  |  | AF | 118 | 0.903 ± 0.021 | 0.678 ± 0.098 | 0.993 ± 0.002 | 0.772 ± 0.061 | 0.985 ± 0.002 |
|  |  | Other rhythm | 361 | 0.605 ± 0.105 | 0.796 ± 0.055 | 0.783 ± 0.091 | 0.682 ± 0.053 | 0.879 ± 0.028 |
|  |  | Noisy | 42 | 0.449 ± 0.028 | 0.841 ± 0.014 | 0.965 ± 0.004 | 0.585 ± 0.022 | 0.986 ± 0.002 |
| CinC 2017 | CLEF | Normal | 759 | 0.845 ± 0.008 | 0.906 ± 0.013 | 0.758 ± 0.017 | 0.874 ± 0.003 | 0.908 ± 0.005 |
|  |  | AF | 118 | 0.691 ± 0.014 | 0.689 ± 0.034 | 0.969 ± 0.002 | 0.690 ± 0.021 | 0.956 ± 0.005 |
|  |  | Other rhythm | 361 | 0.701 ± 0.018 | 0.549 ± 0.021 | 0.908 ± 0.011 | 0.616 ± 0.008 | 0.825 ± 0.012 |
|  |  | Noisy | 42 | 0.570 ± 0.019 | 0.881 ± 0.024 | 0.977 ± 0.002 | 0.692 ± 0.011 | 0.984 ± 0.002 |

Precision = share of units given the class that truly belong to it. Recall (sensitivity) = share of the
class's units that were found. Specificity = share of the other units not given the class.

### 7.5 Confusion matrices

Counts are summed over the three seeds, so every test unit is counted three times. Counts per seed:
`results/tables/confusion_matrices.csv`.

**MITDB**

| Model | True class | Predicted N | Predicted S | Predicted V | Correct |
|---|---|---|---|---|---|
| ResNet | N | 126,296 | 1,186 | 4,533 | 95.7% |
|  | S | 4,272 | 410 | 811 | 7.5% |
|  | V | 1,017 | 10 | 8,582 | 89.3% |
| ResNet + Transformer | N | 128,352 | 1,350 | 2,313 | 97.2% |
|  | S | 3,860 | 455 | 1,178 | 8.3% |
|  | V | 968 | 10 | 8,631 | 89.8% |
| CNN + BiGRU | N | 127,758 | 1,877 | 2,380 | 96.8% |
|  | S | 4,769 | 463 | 261 | 8.4% |
|  | V | 539 | 58 | 9,012 | 93.8% |
| ECGFounder | N | 127,978 | 1,458 | 2,579 | 96.9% |
|  | S | 2,101 | 605 | 2,787 | 11.0% |
|  | V | 455 | 10 | 9,144 | 95.2% |
| CLEF | N | 123,371 | 1,560 | 7,084 | 93.5% |
|  | S | 4,928 | 48 | 517 | 0.9% |
|  | V | 2,301 | 10 | 7,298 | 75.9% |

**SVDB**

| Model | True class | Predicted N | Predicted S | Predicted V | Correct |
|---|---|---|---|---|---|
| ResNet | N | 72,727 | 7,795 | 493 | 89.8% |
|  | S | 626 | 3,630 | 202 | 81.4% |
|  | V | 269 | 712 | 2,784 | 73.9% |
| ResNet + Transformer | N | 70,751 | 10,062 | 202 | 87.3% |
|  | S | 538 | 3,607 | 313 | 80.9% |
|  | V | 196 | 610 | 2,959 | 78.6% |
| CNN + BiGRU | N | 70,747 | 8,770 | 1,498 | 87.3% |
|  | S | 365 | 3,717 | 376 | 83.4% |
|  | V | 194 | 905 | 2,666 | 70.8% |
| ECGFounder | N | 74,063 | 6,345 | 607 | 91.4% |
|  | S | 2,068 | 2,159 | 231 | 48.4% |
|  | V | 504 | 445 | 2,816 | 74.8% |
| CLEF | N | 67,721 | 8,335 | 4,959 | 83.6% |
|  | S | 1,445 | 2,546 | 467 | 57.1% |
|  | V | 435 | 831 | 2,499 | 66.4% |

**AFDB**

| Model | True class | Predicted non-AF | Predicted AF | Correct |
|---|---|---|---|---|
| ResNet | non-AF | 11,068 | 245 | 97.8% |
|  | AF | 9,115 | 12,710 | 58.2% |
| ResNet + Transformer | non-AF | 11,083 | 230 | 98.0% |
|  | AF | 5,440 | 16,385 | 75.1% |
| CNN + BiGRU | non-AF | 10,811 | 502 | 95.6% |
|  | AF | 6,717 | 15,108 | 69.2% |
| ECGFounder | non-AF | 11,200 | 113 | 99.0% |
|  | AF | 336 | 21,489 | 98.5% |
| CLEF | non-AF | 7,013 | 4,300 | 62.0% |
|  | AF | 7,778 | 14,047 | 64.4% |

**LTAFDB**

| Model | True class | Predicted non-AF | Predicted AF | Correct |
|---|---|---|---|---|
| ResNet | non-AF | 171,258 | 14,946 | 92.0% |
|  | AF | 17,929 | 118,802 | 86.9% |
| ResNet + Transformer | non-AF | 162,852 | 23,352 | 87.5% |
|  | AF | 12,902 | 123,829 | 90.6% |
| CNN + BiGRU | non-AF | 152,309 | 33,895 | 81.8% |
|  | AF | 13,019 | 123,712 | 90.5% |
| ECGFounder | non-AF | 178,768 | 7,436 | 96.0% |
|  | AF | 10,201 | 126,530 | 92.5% |
| CLEF | non-AF | 176,872 | 9,332 | 95.0% |
|  | AF | 35,467 | 101,264 | 74.1% |

**Icentia11k**

| Model | True class | Predicted non-AF | Predicted AF | Correct |
|---|---|---|---|---|
| ResNet | non-AF | 69,470 | 1,291 | 98.2% |
|  | AF | 1,851 | 6,369 | 77.5% |
| ResNet + Transformer | non-AF | 69,714 | 1,047 | 98.5% |
|  | AF | 2,754 | 5,466 | 66.5% |
| CNN + BiGRU | non-AF | 70,249 | 512 | 99.3% |
|  | AF | 1,051 | 7,169 | 87.2% |
| ECGFounder | non-AF | 70,710 | 51 | 99.9% |
|  | AF | 77 | 8,143 | 99.1% |
| CLEF | non-AF | 67,795 | 2,966 | 95.8% |
|  | AF | 1,727 | 6,493 | 79.0% |

**CinC 2017**

| Model | True class | Predicted N | Predicted A | Predicted O | Predicted Noisy | Correct |
|---|---|---|---|---|---|---|
| ResNet | N | 2,001 | 8 | 245 | 23 | 87.9% |
|  | A | 22 | 228 | 93 | 11 | 64.4% |
|  | O | 304 | 61 | 696 | 22 | 64.3% |
|  | Noisy | 18 | 3 | 15 | 90 | 71.4% |
| ResNet + Transformer | N | 2,094 | 14 | 154 | 15 | 92.0% |
|  | A | 19 | 262 | 66 | 7 | 74.0% |
|  | O | 330 | 58 | 676 | 19 | 62.4% |
|  | Noisy | 18 | 7 | 12 | 89 | 70.6% |
| CNN + BiGRU | N | 2,066 | 10 | 167 | 34 | 90.7% |
|  | A | 12 | 271 | 55 | 16 | 76.6% |
|  | O | 306 | 49 | 695 | 33 | 64.2% |
|  | Noisy | 16 | 2 | 7 | 101 | 80.2% |
| ECGFounder | N | 1,703 | 6 | 483 | 85 | 74.8% |
|  | A | 0 | 240 | 96 | 18 | 67.8% |
|  | O | 174 | 19 | 862 | 28 | 79.6% |
|  | Noisy | 1 | 1 | 18 | 106 | 84.1% |
| CLEF | N | 2,063 | 11 | 169 | 34 | 90.6% |
|  | A | 20 | 244 | 75 | 15 | 68.9% |
|  | O | 355 | 98 | 595 | 35 | 54.9% |
|  | Noisy | 4 | 0 | 11 | 111 | 88.1% |

### 7.6 Pairwise model comparisons

| Dataset | Comparison | Δ Macro-F1 [95% CI] | p (Holm) | Δ Macro AUROC [95% CI] | p (Holm) |
|---|---|---|---|---|---|
| MITDB | ResNet − ResNet + Transformer | -0.026 [-0.094, 0.026] | 1.000 | +0.019 [-0.034, 0.045] | 1.000 |
|  | ResNet − CNN + BiGRU | -0.041 [-0.100, 0.014] | 0.864 | +0.080 [-0.021, 0.136] | 1.000 |
|  | ResNet − ECGFounder | -0.028 [-0.120, 0.041] | 1.000 | -0.043 [-0.082, -0.013] | 0.048 |
|  | ResNet − CLEF | +0.087 [-0.007, 0.217] | 0.462 | +0.068 [-0.005, 0.152] | 0.355 |
|  | ResNet + Transformer − CNN + BiGRU | -0.015 [-0.076, 0.044] | 1.000 | +0.061 [0.002, 0.104] | 0.180 |
|  | ResNet + Transformer − ECGFounder | -0.001 [-0.087, 0.069] | 1.000 | -0.061 [-0.101, -0.005] | 0.084 |
|  | ResNet + Transformer − CLEF | +0.114 [0.022, 0.253] | 0.090 | +0.049 [-0.015, 0.150] | 0.500 |
|  | CNN + BiGRU − ECGFounder | +0.014 [-0.085, 0.102] | 1.000 | -0.123 [-0.192, -0.019] | < 0.001 |
|  | CNN + BiGRU − CLEF | +0.129 [0.048, 0.248] | < 0.001 | -0.012 [-0.094, 0.127] | 1.000 |
|  | ECGFounder − CLEF | +0.115 [0.002, 0.258] | 0.384 | +0.110 [0.057, 0.181] | < 0.001 |
| SVDB | ResNet − ResNet + Transformer | +0.005 [-0.039, 0.058] | 1.000 | +0.002 [-0.008, 0.021] | 1.000 |
|  | ResNet − CNN + BiGRU | +0.042 [-0.014, 0.100] | 1.000 | -0.001 [-0.009, 0.018] | 1.000 |
|  | ResNet − ECGFounder | +0.043 [-0.024, 0.182] | 1.000 | +0.033 [-0.002, 0.096] | 0.400 |
|  | ResNet − CLEF | +0.169 [0.031, 0.282] | 0.020 | +0.059 [0.013, 0.146] | 0.056 |
|  | ResNet + Transformer − CNN + BiGRU | +0.037 [-0.005, 0.070] | 0.408 | -0.003 [-0.010, 0.007] | 1.000 |
|  | ResNet + Transformer − ECGFounder | +0.037 [-0.032, 0.174] | 1.000 | +0.030 [-0.001, 0.085] | 0.390 |
|  | ResNet + Transformer − CLEF | +0.163 [0.038, 0.287] | 0.027 | +0.057 [0.013, 0.137] | 0.045 |
|  | CNN + BiGRU − ECGFounder | +0.001 [-0.059, 0.131] | 1.000 | +0.033 [-0.000, 0.085] | 0.371 |
|  | CNN + BiGRU − CLEF | +0.127 [0.021, 0.242] | 0.098 | +0.059 [0.018, 0.135] | 0.010 |
|  | ECGFounder − CLEF | +0.126 [0.016, 0.208] | 0.072 | +0.026 [-0.005, 0.081] | 0.412 |
| AFDB | ResNet − ResNet + Transformer | -0.108 | n/a | -0.062 | n/a |
|  | ResNet − CNN + BiGRU | -0.062 | n/a | -0.050 | n/a |
|  | ResNet − ECGFounder | -0.268 | n/a | -0.087 | n/a |
|  | ResNet − CLEF | +0.099 | n/a | +0.230 | n/a |
|  | ResNet + Transformer − CNN + BiGRU | +0.046 | n/a | +0.012 | n/a |
|  | ResNet + Transformer − ECGFounder | -0.161 | n/a | -0.025 | n/a |
|  | ResNet + Transformer − CLEF | +0.206 | n/a | +0.291 | n/a |
|  | CNN + BiGRU − ECGFounder | -0.206 | n/a | -0.037 | n/a |
|  | CNN + BiGRU − CLEF | +0.161 | n/a | +0.280 | n/a |
|  | ECGFounder − CLEF | +0.367 | n/a | +0.316 | n/a |
| LTAFDB | ResNet − ResNet + Transformer | +0.009 [-0.040, 0.066] | 1.000 | -0.007 [-0.034, 0.010] | 1.000 |
|  | ResNet − CNN + BiGRU | +0.042 [-0.010, 0.098] | 0.840 | +0.001 [-0.024, 0.029] | 1.000 |
|  | ResNet − ECGFounder | -0.049 [-0.121, -0.002] | 0.175 | -0.026 [-0.069, -0.003] | 0.020 |
|  | ResNet − CLEF | +0.042 [-0.068, 0.186] | 1.000 | +0.022 [-0.050, 0.116] | 1.000 |
|  | ResNet + Transformer − CNN + BiGRU | +0.032 [-0.008, 0.082] | 0.840 | +0.008 [-0.018, 0.037] | 1.000 |
|  | ResNet + Transformer − ECGFounder | -0.058 [-0.121, -0.011] | 0.009 | -0.019 [-0.040, -0.002] | 0.063 |
|  | ResNet + Transformer − CLEF | +0.033 [-0.090, 0.176] | 1.000 | +0.029 [-0.041, 0.118] | 1.000 |
|  | CNN + BiGRU − ECGFounder | -0.090 [-0.177, -0.026] | < 0.001 | -0.027 [-0.067, -0.002] | 0.224 |
|  | CNN + BiGRU − CLEF | +0.000 [-0.140, 0.148] | 1.000 | +0.021 [-0.043, 0.101] | 1.000 |
|  | ECGFounder − CLEF | +0.091 [0.004, 0.224] | 0.168 | +0.048 [-0.013, 0.130] | 1.000 |
| Icentia11k | ResNet − ResNet + Transformer | +0.032 [-0.021, 0.097] | 0.648 | +0.003 [-0.006, 0.014] | 0.658 |
|  | ResNet − CNN + BiGRU | -0.056 [-0.147, 0.017] | 0.584 | -0.009 [-0.032, 0.004] | 0.658 |
|  | ResNet − ECGFounder | -0.107 [-0.213, -0.040] | < 0.001 | -0.012 [-0.038, 0.001] | 0.428 |
|  | ResNet − CLEF | +0.039 [-0.027, 0.128] | 0.648 | +0.022 [0.002, 0.051] | 0.088 |
|  | ResNet + Transformer − CNN + BiGRU | -0.089 [-0.203, 0.008] | 0.375 | -0.012 [-0.033, 0.000] | 0.255 |
|  | ResNet + Transformer − ECGFounder | -0.139 [-0.253, -0.059] | < 0.001 | -0.016 [-0.039, -0.003] | < 0.001 |
|  | ResNet + Transformer − CLEF | +0.006 [-0.096, 0.124] | 0.893 | +0.018 [-0.003, 0.050] | 0.428 |
|  | CNN + BiGRU − ECGFounder | -0.050 [-0.109, -0.019] | < 0.001 | -0.004 [-0.010, -0.000] | 0.063 |
|  | CNN + BiGRU − CLEF | +0.095 [0.009, 0.203] | 0.216 | +0.030 [0.002, 0.071] | 0.174 |
|  | ECGFounder − CLEF | +0.145 [0.064, 0.271] | < 0.001 | +0.034 [0.004, 0.078] | 0.133 |
| CinC 2017 | ResNet − ResNet + Transformer | -0.035 [-0.058, -0.011] | 0.054 | -0.017 [-0.025, -0.009] | < 0.001 |
|  | ResNet − CNN + BiGRU | -0.036 [-0.061, -0.014] | 0.054 | -0.029 [-0.037, -0.021] | < 0.001 |
|  | ResNet − ECGFounder | +0.005 [-0.025, 0.034] | 1.000 | -0.023 [-0.032, -0.014] | < 0.001 |
|  | ResNet − CLEF | +0.001 [-0.027, 0.031] | 1.000 | -0.003 [-0.012, 0.006] | 0.491 |
|  | ResNet + Transformer − CNN + BiGRU | -0.002 [-0.025, 0.021] | 1.000 | -0.012 [-0.019, -0.005] | < 0.001 |
|  | ResNet + Transformer − ECGFounder | +0.039 [0.009, 0.071] | 0.084 | -0.007 [-0.016, 0.002] | 0.302 |
|  | ResNet + Transformer − CLEF | +0.035 [0.005, 0.068] | 0.120 | +0.014 [0.004, 0.023] | 0.016 |
|  | CNN + BiGRU − ECGFounder | +0.041 [0.015, 0.068] | 0.020 | +0.005 [-0.001, 0.012] | 0.285 |
|  | CNN + BiGRU − CLEF | +0.037 [0.009, 0.067] | 0.063 | +0.026 [0.018, 0.034] | < 0.001 |
|  | ECGFounder − CLEF | -0.004 [-0.033, 0.027] | 1.000 | +0.020 [0.011, 0.029] | < 0.001 |

Difference of seed-mean test metrics (first model minus second) over the seeds both models have; 95% CI and two-sided p-value from the paired subject-level bootstrap, Holm-adjusted over the 10 pairs of a dataset and metric. Unadjusted p-values and accuracy differences: `results/tables/table6_pairwise_comparisons.csv`.

### 7.7 Training summary

| Dataset | Model | Epochs run | Selected epoch | Stopped early | Best val. macro-F1 | Minutes per fit | Training windows/s |
|---|---|---|---|---|---|---|---|
| MITDB | ResNet | 12.3 (12-13) | 6.3 (6-7) | 3/3 | 0.647 | 5.4 | 1,510 |
| MITDB | ResNet + Transformer | 12.7 (8-16) | 6.7 (2-10) | 3/3 | 0.690 | 10.9 | 774 |
| MITDB | CNN + BiGRU | 11.3 (10-12) | 5.3 (4-6) | 3/3 | 0.664 | 2.4 | 3,109 |
| MITDB | ECGFounder | 28.0 (24-32) | 22.0 (18-26) | 3/3 | 0.692 | 38.8 | 473 |
| MITDB | CLEF | 13.0 (13-13) | 7.0 (7-7) | 3/3 | 0.544 | 17.7 | 452 |
| SVDB | ResNet | 9.0 (7-11) | 3.0 (1-5) | 3/3 | 0.714 | 13.1 | 1,515 |
| SVDB | ResNet + Transformer | 10.3 (8-14) | 4.3 (2-8) | 3/3 | 0.776 | 29.7 | 776 |
| SVDB | CNN + BiGRU | 11.0 (8-16) | 5.0 (2-10) | 3/3 | 0.749 | 7.9 | 3,113 |
| SVDB | ECGFounder | 20.7 (18-23) | 14.7 (12-17) | 3/3 | 0.758 | 95.8 | 463 |
| SVDB | CLEF | 23.7 (20-29) | 17.7 (14-23) | 3/3 | 0.687 | 110.7 | 459 |
| AFDB | ResNet | 12.3 (9-18) | 6.3 (3-12) | 3/3 | 0.946 | 8.8 | 1,526 |
| AFDB | ResNet + Transformer | 10.3 (9-12) | 4.3 (3-6) | 3/3 | 0.981 | 14.6 | 770 |
| AFDB | CNN + BiGRU | 16.7 (16-17) | 10.7 (10-11) | 3/3 | 0.984 | 5.8 | 3,144 |
| AFDB | ECGFounder | 11.3 (9-16) | 5.3 (3-10) | 3/3 | 0.989 | 24.3 | 456 |
| AFDB | CLEF | 7.7 (7-8) | 1.7 (1-2) | 3/3 | 0.889 | 15.4 | 462 |
| LTAFDB | ResNet | 17.3 (11-27) | 11.3 (5-21) | 3/3 | 0.957 | 26.4 | 1,510 |
| LTAFDB | ResNet + Transformer | 14.7 (8-24) | 8.7 (2-18) | 3/3 | 0.976 | 45.3 | 774 |
| LTAFDB | CNN + BiGRU | 14.3 (12-16) | 8.3 (6-10) | 3/3 | 0.974 | 10.9 | 3,148 |
| LTAFDB | ECGFounder | 19.3 (12-30) | 15.3 (6-30) | 2/3 | 0.978 | 101.7 | 454 |
| LTAFDB | CLEF | 26.0 (18-30) | 23.7 (12-30) | 1/3 | 0.910 | 135.6 | 463 |
| Icentia11k | ResNet | 22.3 (15-27) | 16.3 (9-21) | 3/3 | 0.980 | 28.9 | 1,510 |
| Icentia11k | ResNet + Transformer | 14.3 (12-18) | 8.3 (6-12) | 3/3 | 0.974 | 36.2 | 782 |
| Icentia11k | CNN + BiGRU | 20.3 (15-26) | 14.3 (9-20) | 3/3 | 0.972 | 12.7 | 3,167 |
| Icentia11k | ECGFounder | 21.3 (17-30) | 15.3 (11-24) | 2/3 | 0.992 | 87.7 | 455 |
| Icentia11k | CLEF | 29.0 (28-30) | 23.0 (22-24) | 2/3 | 0.965 | 115.0 | 508 |
| CinC 2017 | ResNet | 10.7 (9-12) | 4.7 (3-6) | 3/3 | 0.693 | 2.4 | 1,571 |
| CinC 2017 | ResNet + Transformer | 17.3 (12-22) | 11.3 (6-16) | 3/3 | 0.721 | 7.9 | 770 |
| CinC 2017 | CNN + BiGRU | 29.3 (21-38) | 23.3 (15-32) | 3/3 | 0.741 | 3.2 | 3,263 |
| CinC 2017 | ECGFounder | 24.0 (9-37) | 18.0 (3-31) | 3/3 | 0.680 | 18.0 | 470 |
| CinC 2017 | CLEF | 20.3 (14-31) | 14.3 (8-25) | 3/3 | 0.658 | 15.2 | 451 |

Times were measured with two fits sharing the GPU and include validation after every epoch.

### 7.8 Validation compared with test

Mean macro-F1 over seeds, validation (selected epoch) → test:

| Dataset | ResNet | ResNet + Transformer | CNN + BiGRU | ECGFounder | CLEF |
|---|---|---|---|---|---|
| MITDB | 0.647 → 0.604 | 0.690 → 0.630 | 0.664 → 0.645 | 0.692 → 0.631 | 0.544 → 0.516 |
| SVDB | 0.714 → 0.716 | 0.776 → 0.711 | 0.749 → 0.674 | 0.758 → 0.674 | 0.687 → 0.547 |
| AFDB | 0.946 → 0.717 | 0.981 → 0.824 | 0.984 → 0.779 | 0.989 → 0.985 | 0.889 → 0.618 |
| LTAFDB | 0.957 → 0.895 | 0.976 → 0.886 | 0.974 → 0.854 | 0.978 → 0.944 | 0.910 → 0.853 |
| Icentia11k | 0.980 → 0.889 | 0.974 → 0.857 | 0.972 → 0.945 | 0.992 → 0.996 | 0.965 → 0.850 |
| CinC 2017 | 0.693 → 0.719 | 0.721 → 0.753 | 0.741 → 0.755 | 0.680 → 0.714 | 0.658 → 0.718 |

Large drops, above all on AFDB, show how much a score depends on which few patients are in a split.

### 7.9 Every fit

| Dataset | Model | Seed | Selected / run epochs | Val. macro-F1 | Accuracy | Macro-F1 | Balanced acc. | Macro AUROC | Macro AUPRC |
|---|---|---|---|---|---|---|---|---|---|
| MITDB | ResNet | 42 | 7 / 13 | 0.668 | 0.903 | 0.559 | 0.616 | 0.926 | 0.666 |
| MITDB | ResNet | 43 | 6 / 12 | 0.610 | 0.937 | 0.661 | 0.656 | 0.879 | 0.674 |
| MITDB | ResNet | 44 | 6 / 12 | 0.664 | 0.919 | 0.591 | 0.652 | 0.950 | 0.733 |
| MITDB | ResNet + Transformer | 42 | 2 / 8 | 0.668 | 0.946 | 0.647 | 0.657 | 0.814 | 0.671 |
| MITDB | ResNet + Transformer | 43 | 8 / 14 | 0.688 | 0.930 | 0.629 | 0.638 | 0.946 | 0.703 |
| MITDB | ResNet + Transformer | 44 | 10 / 16 | 0.713 | 0.927 | 0.614 | 0.659 | 0.937 | 0.687 |
| MITDB | CNN + BiGRU | 42 | 4 / 10 | 0.629 | 0.917 | 0.592 | 0.649 | 0.828 | 0.669 |
| MITDB | CNN + BiGRU | 43 | 6 / 12 | 0.724 | 0.948 | 0.676 | 0.660 | 0.855 | 0.684 |
| MITDB | CNN + BiGRU | 44 | 6 / 12 | 0.640 | 0.933 | 0.667 | 0.681 | 0.832 | 0.674 |
| MITDB | ECGFounder | 42 | 18 / 24 | 0.689 | 0.940 | 0.642 | 0.680 | 0.965 | 0.729 |
| MITDB | ECGFounder | 43 | 26 / 32 | 0.693 | 0.936 | 0.630 | 0.677 | 0.960 | 0.719 |
| MITDB | ECGFounder | 44 | 22 / 28 | 0.693 | 0.932 | 0.622 | 0.674 | 0.957 | 0.710 |
| MITDB | CLEF | 42 | 7 / 13 | 0.544 | 0.887 | 0.511 | 0.569 | 0.850 | 0.573 |
| MITDB | CLEF | 43 | 7 / 13 | 0.537 | 0.885 | 0.519 | 0.565 | 0.844 | 0.570 |
| MITDB | CLEF | 44 | 7 / 13 | 0.553 | 0.893 | 0.518 | 0.569 | 0.857 | 0.576 |
| SVDB | ResNet | 42 | 3 / 9 | 0.689 | 0.893 | 0.738 | 0.827 | 0.963 | 0.757 |
| SVDB | ResNet | 43 | 1 / 7 | 0.743 | 0.877 | 0.694 | 0.812 | 0.950 | 0.722 |
| SVDB | ResNet | 44 | 5 / 11 | 0.709 | 0.890 | 0.717 | 0.813 | 0.952 | 0.766 |
| SVDB | ResNet + Transformer | 42 | 8 / 14 | 0.778 | 0.840 | 0.702 | 0.839 | 0.935 | 0.692 |
| SVDB | ResNet + Transformer | 43 | 3 / 9 | 0.782 | 0.895 | 0.733 | 0.820 | 0.965 | 0.821 |
| SVDB | ResNet + Transformer | 44 | 2 / 8 | 0.768 | 0.864 | 0.697 | 0.810 | 0.960 | 0.753 |
| SVDB | CNN + BiGRU | 42 | 2 / 8 | 0.747 | 0.875 | 0.694 | 0.801 | 0.958 | 0.757 |
| SVDB | CNN + BiGRU | 43 | 3 / 9 | 0.751 | 0.854 | 0.617 | 0.788 | 0.954 | 0.732 |
| SVDB | CNN + BiGRU | 44 | 10 / 16 | 0.748 | 0.864 | 0.712 | 0.826 | 0.956 | 0.723 |
| SVDB | ECGFounder | 42 | 12 / 18 | 0.754 | 0.884 | 0.673 | 0.713 | 0.925 | 0.682 |
| SVDB | ECGFounder | 43 | 15 / 21 | 0.763 | 0.887 | 0.674 | 0.719 | 0.922 | 0.683 |
| SVDB | ECGFounder | 44 | 17 / 23 | 0.758 | 0.886 | 0.673 | 0.714 | 0.922 | 0.676 |
| SVDB | CLEF | 42 | 23 / 29 | 0.692 | 0.806 | 0.542 | 0.701 | 0.897 | 0.614 |
| SVDB | CLEF | 43 | 14 / 20 | 0.672 | 0.821 | 0.549 | 0.678 | 0.894 | 0.616 |
| SVDB | CLEF | 44 | 16 / 22 | 0.699 | 0.820 | 0.551 | 0.692 | 0.899 | 0.621 |
| AFDB | ResNet | 42 | 12 / 18 | 0.946 | 0.754 | 0.752 | 0.809 | 0.969 | 0.962 |
| AFDB | ResNet | 43 | 4 / 10 | 0.946 | 0.716 | 0.715 | 0.779 | 0.908 | 0.894 |
| AFDB | ResNet | 44 | 3 / 9 | 0.946 | 0.683 | 0.683 | 0.753 | 0.848 | 0.805 |
| AFDB | ResNet + Transformer | 42 | 6 / 12 | 0.989 | 0.820 | 0.816 | 0.859 | 0.952 | 0.936 |
| AFDB | ResNet + Transformer | 43 | 4 / 10 | 0.982 | 0.863 | 0.858 | 0.892 | 0.987 | 0.985 |
| AFDB | ResNet + Transformer | 44 | 3 / 9 | 0.972 | 0.804 | 0.800 | 0.844 | 0.971 | 0.971 |
| AFDB | CNN + BiGRU | 42 | 10 / 16 | 0.985 | 0.740 | 0.739 | 0.800 | 0.960 | 0.957 |
| AFDB | CNN + BiGRU | 43 | 11 / 17 | 0.982 | 0.699 | 0.699 | 0.764 | 0.947 | 0.945 |
| AFDB | CNN + BiGRU | 44 | 11 / 17 | 0.985 | 0.907 | 0.899 | 0.908 | 0.969 | 0.968 |
| AFDB | ECGFounder | 42 | 3 / 9 | 0.990 | 0.986 | 0.985 | 0.987 | 0.996 | 0.994 |
| AFDB | ECGFounder | 43 | 10 / 16 | 0.989 | 0.986 | 0.984 | 0.987 | 0.994 | 0.991 |
| AFDB | ECGFounder | 44 | 3 / 9 | 0.989 | 0.987 | 0.986 | 0.988 | 0.995 | 0.993 |
| AFDB | CLEF | 42 | 1 / 7 | 0.886 | 0.611 | 0.596 | 0.612 | 0.655 | 0.659 |
| AFDB | CLEF | 43 | 2 / 8 | 0.898 | 0.647 | 0.632 | 0.649 | 0.701 | 0.703 |
| AFDB | CLEF | 44 | 2 / 8 | 0.883 | 0.648 | 0.626 | 0.635 | 0.680 | 0.682 |
| LTAFDB | ResNet | 42 | 5 / 11 | 0.945 | 0.889 | 0.885 | 0.882 | 0.941 | 0.935 |
| LTAFDB | ResNet | 43 | 8 / 14 | 0.963 | 0.929 | 0.927 | 0.930 | 0.959 | 0.954 |
| LTAFDB | ResNet | 44 | 21 / 27 | 0.962 | 0.877 | 0.873 | 0.872 | 0.921 | 0.917 |
| LTAFDB | ResNet + Transformer | 42 | 18 / 24 | 0.977 | 0.898 | 0.895 | 0.892 | 0.940 | 0.923 |
| LTAFDB | ResNet + Transformer | 43 | 6 / 12 | 0.977 | 0.863 | 0.863 | 0.873 | 0.949 | 0.942 |
| LTAFDB | ResNet + Transformer | 44 | 2 / 8 | 0.974 | 0.902 | 0.901 | 0.906 | 0.953 | 0.941 |
| LTAFDB | CNN + BiGRU | 42 | 9 / 15 | 0.973 | 0.898 | 0.897 | 0.903 | 0.959 | 0.954 |
| LTAFDB | CNN + BiGRU | 43 | 6 / 12 | 0.974 | 0.852 | 0.850 | 0.855 | 0.947 | 0.951 |
| LTAFDB | CNN + BiGRU | 44 | 10 / 16 | 0.974 | 0.814 | 0.813 | 0.825 | 0.911 | 0.898 |
| LTAFDB | ECGFounder | 42 | 10 / 16 | 0.979 | 0.947 | 0.945 | 0.944 | 0.968 | 0.966 |
| LTAFDB | ECGFounder | 43 | 6 / 12 | 0.978 | 0.943 | 0.942 | 0.941 | 0.969 | 0.968 |
| LTAFDB | ECGFounder | 44 | 30 / 30 | 0.979 | 0.946 | 0.945 | 0.944 | 0.961 | 0.954 |
| LTAFDB | CLEF | 42 | 29 / 30 | 0.929 | 0.867 | 0.860 | 0.852 | 0.918 | 0.921 |
| LTAFDB | CLEF | 43 | 12 / 18 | 0.897 | 0.851 | 0.842 | 0.834 | 0.915 | 0.920 |
| LTAFDB | CLEF | 44 | 30 / 30 | 0.904 | 0.866 | 0.858 | 0.849 | 0.921 | 0.925 |
| Icentia11k | ResNet | 42 | 21 / 27 | 0.979 | 0.963 | 0.901 | 0.906 | 0.980 | 0.870 |
| Icentia11k | ResNet | 43 | 19 / 25 | 0.982 | 0.968 | 0.912 | 0.905 | 0.988 | 0.943 |
| Icentia11k | ResNet | 44 | 9 / 15 | 0.979 | 0.950 | 0.853 | 0.824 | 0.984 | 0.928 |
| Icentia11k | ResNet + Transformer | 42 | 7 / 13 | 0.977 | 0.970 | 0.915 | 0.891 | 0.987 | 0.961 |
| Icentia11k | ResNet + Transformer | 43 | 12 / 18 | 0.980 | 0.940 | 0.823 | 0.795 | 0.976 | 0.898 |
| Icentia11k | ResNet + Transformer | 44 | 6 / 12 | 0.964 | 0.946 | 0.832 | 0.789 | 0.979 | 0.897 |
| Icentia11k | CNN + BiGRU | 42 | 14 / 20 | 0.977 | 0.982 | 0.951 | 0.944 | 0.992 | 0.978 |
| Icentia11k | CNN + BiGRU | 43 | 20 / 26 | 0.970 | 0.980 | 0.947 | 0.938 | 0.993 | 0.980 |
| Icentia11k | CNN + BiGRU | 44 | 9 / 15 | 0.970 | 0.978 | 0.939 | 0.916 | 0.993 | 0.981 |
| Icentia11k | ECGFounder | 42 | 24 / 30 | 0.992 | 0.998 | 0.995 | 0.994 | 0.996 | 0.997 |
| Icentia11k | ECGFounder | 43 | 11 / 17 | 0.991 | 0.999 | 0.996 | 0.996 | 0.996 | 0.997 |
| Icentia11k | ECGFounder | 44 | 11 / 17 | 0.992 | 0.998 | 0.996 | 0.994 | 0.996 | 0.997 |
| Icentia11k | CLEF | 42 | 22 / 28 | 0.966 | 0.942 | 0.859 | 0.894 | 0.964 | 0.818 |
| Icentia11k | CLEF | 43 | 23 / 29 | 0.966 | 0.940 | 0.848 | 0.867 | 0.962 | 0.812 |
| Icentia11k | CLEF | 44 | 24 / 30 | 0.965 | 0.939 | 0.844 | 0.861 | 0.961 | 0.808 |
| CinC 2017 | ResNet | 42 | 5 / 11 | 0.699 | 0.800 | 0.744 | 0.724 | 0.915 | 0.790 |
| CinC 2017 | ResNet | 43 | 3 / 9 | 0.694 | 0.763 | 0.688 | 0.716 | 0.917 | 0.778 |
| CinC 2017 | ResNet | 44 | 6 / 12 | 0.687 | 0.792 | 0.724 | 0.720 | 0.915 | 0.779 |
| CinC 2017 | ResNet + Transformer | 42 | 6 / 12 | 0.708 | 0.813 | 0.754 | 0.738 | 0.937 | 0.829 |
| CinC 2017 | ResNet + Transformer | 43 | 12 / 18 | 0.729 | 0.815 | 0.747 | 0.755 | 0.936 | 0.829 |
| CinC 2017 | ResNet + Transformer | 44 | 16 / 22 | 0.725 | 0.810 | 0.759 | 0.750 | 0.924 | 0.803 |
| CinC 2017 | CNN + BiGRU | 42 | 23 / 29 | 0.730 | 0.816 | 0.742 | 0.769 | 0.944 | 0.834 |
| CinC 2017 | CNN + BiGRU | 43 | 15 / 21 | 0.746 | 0.811 | 0.768 | 0.780 | 0.944 | 0.842 |
| CinC 2017 | CNN + BiGRU | 44 | 32 / 38 | 0.748 | 0.821 | 0.754 | 0.788 | 0.945 | 0.847 |
| CinC 2017 | ECGFounder | 42 | 3 / 9 | 0.662 | 0.720 | 0.678 | 0.734 | 0.923 | 0.836 |
| CinC 2017 | ECGFounder | 43 | 20 / 26 | 0.710 | 0.821 | 0.759 | 0.809 | 0.951 | 0.874 |
| CinC 2017 | ECGFounder | 44 | 31 / 37 | 0.668 | 0.733 | 0.705 | 0.754 | 0.943 | 0.865 |
| CinC 2017 | CLEF | 42 | 10 / 16 | 0.658 | 0.781 | 0.711 | 0.749 | 0.918 | 0.768 |
| CinC 2017 | CLEF | 43 | 25 / 31 | 0.664 | 0.791 | 0.726 | 0.760 | 0.924 | 0.786 |
| CinC 2017 | CLEF | 44 | 8 / 14 | 0.654 | 0.782 | 0.716 | 0.760 | 0.913 | 0.757 |

Full precision: `results/tables/per_fit_results.csv`.

## 8. Shared models: one model for all six datasets

Sections 2 to 7 describe separate models: one classifier per dataset, model and seed. This section
reports a second experiment with the same five architectures: **one shared model per architecture and
seed, trained on all six datasets at once** (5 models × 3 seeds = 15 fits). It answers whether one set of
weights can serve all six datasets, and how its test scores compare with those of the separate models on
exactly the same test windows. The shared run started on 2026-12-21 after its own pilot
(`runs/shared_pilot/PASSED.json`) and was locked in the same way as the separate run.

### 8.1 Design

* **Input:** One first convolution for one-lead datasets and one for two-lead datasets. All later layers are shared by all datasets. Every dataset keeps its native leads (two for MITDB, SVDB, AFDB and LTAFDB;
  one for Icentia11k and CinC 2017). For ECGFounder and CLEF both first convolutions start from the released
  one-lead kernel, as in the separate models.
* **Output:** One linear layer per task: beat (MITDB, SVDB), af (AFDB, LTAFDB, Icentia11k), cinc (CinC 2017).
* **Batches:** Every step uses 64 training windows of each of the six datasets (384 in total), so that a large dataset cannot dominate. The windows of a dataset are used in a random order without replacement; when all have been used, a new random order starts.
* **Loss:** Class-weighted cross-entropy per dataset (same class weights as the separate models), then the unweighted mean over the six datasets.
* **Epoch:** 1,000 steps; at most 30 epochs; early stopping after
  6 epochs without improvement.
* **Selection:** Unweighted mean of the six validation macro-F1 scores. One epoch, and so one set of weights, is selected for all datasets. The test sets are evaluated once, after selection.
* **Unchanged from the separate models:** optimizer, learning rates, head-only warm-up of the pre-trained models,
  class weights, augmentation, precision, seeds and the argmax decision rule (`study/protocol.json`).

**Reading the comparison.** Shared and separate training also differ in batch composition (64 windows of each
dataset against 256 of one), in the number of training steps and in how the epoch is chosen (one epoch for all
datasets against one per dataset). The difference is the effect of the whole shared-training setup. Overlap of
patients between the six databases cannot be checked, because they have no common patient identifiers.

The settings are in `shared/protocol.json` (Appendix A).

### 8.2 Test results of the shared models, mean ± SD over seeds

| Dataset | Metric | ResNet | ResNet + Transformer | CNN + BiGRU | ECGFounder | CLEF |
|---|---|---|---|---|---|---|
| MITDB | Accuracy | 0.939 ± 0.003 | 0.936 ± 0.005 | 0.937 ± 0.007 | **0.950 ± 0.001** | 0.907 ± 0.003 |
|  | Macro-F1 | 0.694 ± 0.015 | 0.699 ± 0.021 | 0.709 ± 0.018 | **0.776 ± 0.002** | 0.635 ± 0.009 |
|  | Balanced accuracy | 0.697 ± 0.013 | 0.704 ± 0.026 | 0.723 ± 0.008 | **0.768 ± 0.002** | 0.665 ± 0.011 |
|  | Macro AUROC | 0.907 ± 0.029 | 0.938 ± 0.015 | 0.913 ± 0.025 | **0.974 ± 0.002** | 0.920 ± 0.001 |
| SVDB | Accuracy | 0.882 ± 0.009 | 0.873 ± 0.018 | 0.887 ± 0.017 | **0.901 ± 0.004** | 0.823 ± 0.008 |
|  | Macro-F1 | 0.686 ± 0.012 | **0.703 ± 0.015** | 0.698 ± 0.013 | 0.702 ± 0.006 | 0.581 ± 0.007 |
|  | Balanced accuracy | 0.786 ± 0.021 | 0.836 ± 0.006 | **0.845 ± 0.006** | 0.733 ± 0.002 | 0.702 ± 0.009 |
|  | Macro AUROC | 0.949 ± 0.007 | 0.957 ± 0.002 | **0.961 ± 0.006** | 0.928 ± 0.001 | 0.891 ± 0.003 |
| AFDB | Accuracy | 0.795 ± 0.068 | 0.922 ± 0.027 | 0.926 ± 0.054 | **0.986 ± 0.001** | 0.825 ± 0.009 |
|  | Macro-F1 | 0.790 ± 0.067 | 0.917 ± 0.028 | 0.922 ± 0.056 | **0.985 ± 0.001** | 0.819 ± 0.009 |
|  | Balanced accuracy | 0.827 ± 0.060 | 0.936 ± 0.022 | 0.937 ± 0.041 | **0.986 ± 0.001** | 0.856 ± 0.010 |
|  | Macro AUROC | 0.890 ± 0.072 | 0.986 ± 0.005 | 0.986 ± 0.006 | **0.994 ± 0.000** | 0.957 ± 0.010 |
| LTAFDB | Accuracy | 0.924 ± 0.013 | 0.912 ± 0.032 | 0.932 ± 0.011 | **0.954 ± 0.002** | 0.928 ± 0.002 |
|  | Macro-F1 | 0.921 ± 0.014 | 0.910 ± 0.032 | 0.930 ± 0.011 | **0.953 ± 0.002** | 0.925 ± 0.002 |
|  | Balanced accuracy | 0.919 ± 0.016 | 0.911 ± 0.027 | 0.933 ± 0.010 | **0.951 ± 0.002** | 0.918 ± 0.001 |
|  | Macro AUROC | 0.957 ± 0.013 | 0.964 ± 0.002 | 0.965 ± 0.004 | **0.974 ± 0.000** | 0.961 ± 0.001 |
| Icentia11k | Accuracy | 0.961 ± 0.008 | 0.970 ± 0.012 | 0.983 ± 0.005 | **0.997 ± 0.000** | 0.965 ± 0.003 |
|  | Macro-F1 | 0.893 ± 0.023 | 0.917 ± 0.033 | 0.956 ± 0.014 | **0.992 ± 0.001** | 0.908 ± 0.007 |
|  | Balanced accuracy | 0.885 ± 0.039 | 0.909 ± 0.032 | 0.960 ± 0.008 | **0.996 ± 0.000** | 0.919 ± 0.004 |
|  | Macro AUROC | 0.983 ± 0.003 | 0.984 ± 0.008 | 0.994 ± 0.001 | **0.997 ± 0.000** | 0.986 ± 0.001 |
| CinC 2017 | Accuracy | 0.823 ± 0.006 | 0.808 ± 0.010 | **0.831 ± 0.011** | 0.814 ± 0.012 | 0.804 ± 0.005 |
|  | Macro-F1 | 0.746 ± 0.008 | 0.742 ± 0.020 | 0.769 ± 0.007 | **0.772 ± 0.004** | 0.744 ± 0.004 |
|  | Balanced accuracy | 0.713 ± 0.004 | 0.730 ± 0.046 | 0.794 ± 0.016 | **0.806 ± 0.006** | 0.748 ± 0.020 |
|  | Macro AUROC | 0.932 ± 0.004 | 0.929 ± 0.007 | **0.949 ± 0.003** | 0.941 ± 0.003 | 0.928 ± 0.003 |

Mean ± SD over seeds. Bold = highest mean in the row, which does not by itself mean a significant difference.

### 8.3 Mean over the six datasets: shared and separate

| Model | Training | Accuracy | Macro-F1 | Balanced accuracy | Macro AUROC |
|---|---|---|---|---|---|
| ResNet | Separate | 0.861 | 0.757 | 0.789 | 0.937 |
| ResNet | Shared | 0.887 | 0.788 | 0.804 | 0.937 |
| ResNet + Transformer | Separate | 0.880 | 0.777 | 0.800 | 0.947 |
| ResNet + Transformer | Shared | 0.903 | 0.815 | 0.838 | 0.960 |
| CNN + BiGRU | Separate | 0.872 | 0.775 | 0.811 | 0.938 |
| CNN + BiGRU | Shared | 0.916 | 0.831 | 0.865 | 0.962 |
| ECGFounder | Separate | 0.918 | 0.824 | 0.847 | 0.963 |
| ECGFounder | Shared | 0.934 | 0.863 | 0.873 | 0.968 |
| CLEF | Separate | 0.821 | 0.684 | 0.728 | 0.871 |
| CLEF | Shared | 0.875 | 0.769 | 0.801 | 0.941 |

Unweighted mean over datasets with different tasks and difficulty; a descriptive summary only.

### 8.4 Shared compared with separate, per dataset

| Dataset | Model | F1 separate | F1 shared | Δ F1 [95% CI] | p (Holm) | AUROC separate | AUROC shared | Δ AUROC [95% CI] | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| MITDB | ResNet | 0.604 | 0.694 | +0.090 [0.025, 0.145] | 0.005 | 0.918 | 0.907 | −0.011 [−0.044, 0.061] | 0.884 |
|  | ResNet + Transformer | 0.630 | 0.699 | +0.069 [−0.012, 0.130] | 0.236 | 0.899 | 0.938 | +0.039 [0.007, 0.073] | 0.024 |
|  | CNN + BiGRU | 0.645 | 0.709 | +0.064 [0.019, 0.099] | 0.030 | 0.838 | 0.913 | +0.075 [0.020, 0.130] | 0.005 |
|  | ECGFounder | 0.631 | 0.776 | +0.144 [−0.014, 0.262] | 0.236 | 0.961 | 0.974 | +0.013 [0.001, 0.026] | 0.048 |
|  | CLEF | 0.516 | 0.635 | +0.119 [0.051, 0.174] | 0.016 | 0.850 | 0.920 | +0.070 [0.020, 0.137] | 0.008 |
| SVDB | ResNet | 0.716 | 0.686 | −0.031 [−0.066, −0.010] | 0.015 | 0.955 | 0.949 | −0.006 [−0.017, 0.001] | 0.360 |
|  | ResNet + Transformer | 0.711 | 0.703 | −0.007 [−0.045, 0.026] | 1.000 | 0.953 | 0.957 | +0.003 [−0.009, 0.020] | 1.000 |
|  | CNN + BiGRU | 0.674 | 0.698 | +0.024 [−0.033, 0.070] | 1.000 | 0.956 | 0.961 | +0.005 [−0.004, 0.015] | 0.888 |
|  | ECGFounder | 0.674 | 0.702 | +0.029 [−0.004, 0.052] | 0.360 | 0.923 | 0.928 | +0.005 [−0.010, 0.020] | 1.000 |
|  | CLEF | 0.547 | 0.581 | +0.034 [−0.059, 0.113] | 1.000 | 0.896 | 0.891 | −0.005 [−0.036, 0.043] | 1.000 |
| AFDB | ResNet | 0.717 | 0.790 | +0.073 | n/a | 0.908 | 0.890 | −0.018 | n/a |
|  | ResNet + Transformer | 0.824 | 0.917 | +0.093 | n/a | 0.970 | 0.986 | +0.016 | n/a |
|  | CNN + BiGRU | 0.779 | 0.922 | +0.143 | n/a | 0.958 | 0.986 | +0.028 | n/a |
|  | ECGFounder | 0.985 | 0.985 | −0.000 | n/a | 0.995 | 0.994 | −0.001 | n/a |
|  | CLEF | 0.618 | 0.819 | +0.201 | n/a | 0.679 | 0.957 | +0.278 | n/a |
| LTAFDB | ResNet | 0.895 | 0.921 | +0.026 [−0.007, 0.074] | 0.163 | 0.940 | 0.957 | +0.017 [−0.003, 0.046] | 0.326 |
|  | ResNet + Transformer | 0.886 | 0.910 | +0.024 [0.002, 0.058] | 0.048 | 0.947 | 0.964 | +0.017 [−0.001, 0.047] | 0.324 |
|  | CNN + BiGRU | 0.854 | 0.930 | +0.077 [0.012, 0.166] | 0.005 | 0.939 | 0.965 | +0.026 [0.001, 0.068] | 0.084 |
|  | ECGFounder | 0.944 | 0.953 | +0.009 [0.001, 0.022] | 0.045 | 0.966 | 0.974 | +0.008 [0.000, 0.021] | 0.015 |
|  | CLEF | 0.853 | 0.925 | +0.072 [0.011, 0.159] | 0.008 | 0.918 | 0.961 | +0.043 [−0.009, 0.113] | 0.326 |
| Icentia11k | ResNet | 0.889 | 0.893 | +0.004 [−0.039, 0.041] | 1.000 | 0.984 | 0.983 | −0.001 [−0.007, 0.007] | 1.000 |
|  | ResNet + Transformer | 0.857 | 0.917 | +0.060 [−0.004, 0.146] | 0.288 | 0.981 | 0.984 | +0.003 [−0.009, 0.021] | 1.000 |
|  | CNN + BiGRU | 0.945 | 0.956 | +0.011 [−0.022, 0.050] | 1.000 | 0.993 | 0.994 | +0.002 [−0.002, 0.006] | 1.000 |
|  | ECGFounder | 0.996 | 0.992 | −0.004 [−0.017, 0.001] | 0.804 | 0.996 | 0.997 | +0.000 [−0.000, 0.002] | 0.832 |
|  | CLEF | 0.850 | 0.908 | +0.057 [0.014, 0.117] | 0.025 | 0.962 | 0.986 | +0.023 [0.002, 0.052] | 0.015 |
| CinC 2017 | ResNet | 0.719 | 0.746 | +0.027 [0.002, 0.053] | 0.156 | 0.915 | 0.932 | +0.017 [0.009, 0.025] | < 0.001 |
|  | ResNet + Transformer | 0.753 | 0.742 | −0.011 [−0.033, 0.010] | 0.294 | 0.932 | 0.929 | −0.003 [−0.010, 0.003] | 0.582 |
|  | CNN + BiGRU | 0.755 | 0.769 | +0.014 [−0.002, 0.031] | 0.255 | 0.944 | 0.949 | +0.005 [0.001, 0.009] | 0.036 |
|  | ECGFounder | 0.714 | 0.772 | +0.058 [0.033, 0.082] | < 0.001 | 0.939 | 0.941 | +0.002 [−0.004, 0.009] | 0.582 |
|  | CLEF | 0.718 | 0.744 | +0.026 [−0.006, 0.057] | 0.255 | 0.918 | 0.928 | +0.009 [0.000, 0.018] | 0.126 |

Δ = shared minus separate, over the seeds both have; positive = the shared model is better. 95% intervals and
two-sided p-values from a paired bootstrap over test subjects
(2,000 replicates), Holm-adjusted over the 5 models of each
dataset and metric. n/a: fewer than 10 test subjects. Accuracy and balanced accuracy:
`results_shared/tables/shared_vs_separate.csv`.

![Shared and separate models](results_shared/figures/figure_shared_vs_separate.png)

### 8.5 Per-class results of the shared models

| Dataset | Model | Class | Test units | Precision | Recall | Specificity | F1 | AUROC |
|---|---|---|---|---|---|---|---|---|
| MITDB | ResNet | N | 44,005 | 0.967 ± 0.001 | 0.971 ± 0.002 | 0.709 ± 0.010 | 0.969 ± 0.001 | 0.922 ± 0.023 |
|  |  | S | 1,831 | 0.260 ± 0.052 | 0.198 ± 0.022 | 0.978 ± 0.003 | 0.225 ± 0.033 | 0.807 ± 0.063 |
|  |  | V | 3,203 | 0.856 ± 0.021 | 0.922 ± 0.015 | 0.989 ± 0.002 | 0.888 ± 0.016 | 0.994 ± 0.003 |
| MITDB | ResNet + Transformer | N | 44,005 | 0.969 ± 0.001 | 0.967 ± 0.009 | 0.730 ± 0.010 | 0.968 ± 0.004 | 0.953 ± 0.014 |
|  |  | S | 1,831 | 0.229 ± 0.037 | 0.230 ± 0.085 | 0.970 ± 0.007 | 0.227 ± 0.056 | 0.867 ± 0.033 |
|  |  | V | 3,203 | 0.887 ± 0.021 | 0.916 ± 0.002 | 0.992 ± 0.002 | 0.901 ± 0.010 | 0.995 ± 0.003 |
| MITDB | CNN + BiGRU | N | 44,005 | 0.972 ± 0.002 | 0.964 ± 0.007 | 0.760 ± 0.021 | 0.968 ± 0.003 | 0.934 ± 0.023 |
|  |  | S | 1,831 | 0.236 ± 0.039 | 0.239 ± 0.010 | 0.969 ± 0.006 | 0.237 ± 0.025 | 0.807 ± 0.053 |
|  |  | V | 3,203 | 0.881 ± 0.054 | 0.964 ± 0.010 | 0.991 ± 0.005 | 0.921 ± 0.034 | 0.998 ± 0.001 |
| MITDB | ECGFounder | N | 44,005 | 0.971 ± 0.001 | 0.976 ± 0.001 | 0.748 ± 0.006 | 0.974 ± 0.001 | 0.975 ± 0.002 |
|  |  | S | 1,831 | 0.463 ± 0.018 | 0.427 ± 0.007 | 0.981 ± 0.001 | 0.444 ± 0.010 | 0.951 ± 0.005 |
|  |  | V | 3,203 | 0.918 ± 0.016 | 0.901 ± 0.002 | 0.994 ± 0.001 | 0.909 ± 0.008 | 0.996 ± 0.001 |
| MITDB | CLEF | N | 44,005 | 0.964 ± 0.001 | 0.939 ± 0.005 | 0.697 ± 0.013 | 0.952 ± 0.002 | 0.931 ± 0.000 |
|  |  | S | 1,831 | 0.143 ± 0.013 | 0.184 ± 0.045 | 0.958 ± 0.006 | 0.160 ± 0.025 | 0.847 ± 0.003 |
|  |  | V | 3,203 | 0.726 ± 0.019 | 0.874 ± 0.010 | 0.977 ± 0.003 | 0.793 ± 0.008 | 0.983 ± 0.002 |
| SVDB | ResNet | N | 27,005 | 0.985 ± 0.003 | 0.897 ± 0.010 | 0.868 ± 0.032 | 0.939 ± 0.005 | 0.949 ± 0.008 |
|  |  | S | 1,486 | 0.292 ± 0.027 | 0.758 ± 0.018 | 0.903 ± 0.015 | 0.421 ± 0.026 | 0.927 ± 0.009 |
|  |  | V | 1,255 | 0.694 ± 0.047 | 0.703 ± 0.058 | 0.986 ± 0.004 | 0.697 ± 0.031 | 0.971 ± 0.009 |
| SVDB | ResNet + Transformer | N | 27,005 | 0.991 ± 0.003 | 0.879 ± 0.020 | 0.919 ± 0.026 | 0.931 ± 0.011 | 0.963 ± 0.005 |
|  |  | S | 1,486 | 0.274 ± 0.037 | 0.773 ± 0.047 | 0.890 ± 0.027 | 0.403 ± 0.034 | 0.924 ± 0.000 |
|  |  | V | 1,255 | 0.717 ± 0.104 | 0.856 ± 0.043 | 0.984 ± 0.009 | 0.776 ± 0.051 | 0.983 ± 0.003 |
| SVDB | CNN + BiGRU | N | 27,005 | 0.991 ± 0.001 | 0.894 ± 0.020 | 0.919 ± 0.010 | 0.940 ± 0.010 | 0.967 ± 0.009 |
|  |  | S | 1,486 | 0.371 ± 0.105 | 0.804 ± 0.028 | 0.922 ± 0.032 | 0.501 ± 0.091 | 0.945 ± 0.013 |
|  |  | V | 1,255 | 0.542 ± 0.108 | 0.836 ± 0.001 | 0.967 ± 0.014 | 0.653 ± 0.079 | 0.972 ± 0.005 |
| SVDB | ECGFounder | N | 27,005 | 0.968 ± 0.000 | 0.930 ± 0.005 | 0.697 ± 0.006 | 0.948 ± 0.002 | 0.927 ± 0.001 |
|  |  | S | 1,486 | 0.279 ± 0.008 | 0.493 ± 0.010 | 0.933 ± 0.004 | 0.356 ± 0.005 | 0.885 ± 0.002 |
|  |  | V | 1,255 | 0.830 ± 0.018 | 0.776 ± 0.005 | 0.993 ± 0.001 | 0.802 ± 0.011 | 0.971 ± 0.002 |
| SVDB | CLEF | N | 27,005 | 0.974 ± 0.002 | 0.843 ± 0.011 | 0.774 ± 0.019 | 0.904 ± 0.006 | 0.904 ± 0.002 |
|  |  | S | 1,486 | 0.172 ± 0.003 | 0.501 ± 0.058 | 0.873 ± 0.017 | 0.256 ± 0.004 | 0.810 ± 0.005 |
|  |  | V | 1,255 | 0.474 ± 0.038 | 0.761 ± 0.027 | 0.962 ± 0.006 | 0.583 ± 0.023 | 0.959 ± 0.003 |
| AFDB | ResNet | non-AF | 3,771 | 0.643 ± 0.085 | 0.925 ± 0.038 | 0.728 ± 0.085 | 0.758 ± 0.071 | 0.890 ± 0.072 |
|  |  | AF | 7,275 | 0.948 ± 0.028 | 0.728 ± 0.085 | 0.925 ± 0.038 | 0.822 ± 0.064 | 0.890 ± 0.072 |
| AFDB | ResNet + Transformer | non-AF | 3,771 | 0.828 ± 0.055 | 0.979 ± 0.003 | 0.893 ± 0.040 | 0.897 ± 0.034 | 0.986 ± 0.005 |
|  |  | AF | 7,275 | 0.988 ± 0.002 | 0.893 ± 0.040 | 0.979 ± 0.003 | 0.938 ± 0.023 | 0.986 ± 0.005 |
| AFDB | CNN + BiGRU | non-AF | 3,771 | 0.849 ± 0.113 | 0.971 ± 0.015 | 0.903 ± 0.083 | 0.903 ± 0.066 | 0.986 ± 0.006 |
|  |  | AF | 7,275 | 0.984 ± 0.008 | 0.903 ± 0.083 | 0.971 ± 0.015 | 0.940 ± 0.046 | 0.986 ± 0.006 |
| AFDB | ECGFounder | non-AF | 3,771 | 0.975 ± 0.003 | 0.985 ± 0.000 | 0.987 ± 0.002 | 0.980 ± 0.002 | 0.994 ± 0.000 |
|  |  | AF | 7,275 | 0.992 ± 0.000 | 0.987 ± 0.002 | 0.985 ± 0.000 | 0.990 ± 0.001 | 0.994 ± 0.000 |
| AFDB | CLEF | non-AF | 3,771 | 0.671 ± 0.011 | 0.954 ± 0.014 | 0.757 ± 0.010 | 0.788 ± 0.011 | 0.957 ± 0.010 |
|  |  | AF | 7,275 | 0.970 ± 0.009 | 0.757 ± 0.010 | 0.954 ± 0.014 | 0.850 ± 0.008 | 0.957 ± 0.010 |
| LTAFDB | ResNet | non-AF | 62,068 | 0.920 ± 0.035 | 0.952 ± 0.042 | 0.885 ± 0.059 | 0.935 ± 0.011 | 0.957 ± 0.014 |
|  |  | AF | 45,577 | 0.935 ± 0.050 | 0.885 ± 0.059 | 0.952 ± 0.042 | 0.907 ± 0.018 | 0.957 ± 0.013 |
| LTAFDB | ResNet + Transformer | non-AF | 62,068 | 0.931 ± 0.024 | 0.916 ± 0.070 | 0.905 ± 0.040 | 0.922 ± 0.032 | 0.964 ± 0.002 |
|  |  | AF | 45,577 | 0.894 ± 0.076 | 0.905 ± 0.040 | 0.916 ± 0.070 | 0.897 ± 0.032 | 0.964 ± 0.002 |
| LTAFDB | CNN + BiGRU | non-AF | 62,068 | 0.955 ± 0.008 | 0.925 ± 0.018 | 0.941 ± 0.011 | 0.940 ± 0.010 | 0.965 ± 0.004 |
|  |  | AF | 45,577 | 0.902 ± 0.021 | 0.941 ± 0.011 | 0.925 ± 0.018 | 0.921 ± 0.012 | 0.965 ± 0.004 |
| LTAFDB | ECGFounder | non-AF | 62,068 | 0.954 ± 0.002 | 0.967 ± 0.005 | 0.936 ± 0.003 | 0.960 ± 0.002 | 0.974 ± 0.000 |
|  |  | AF | 45,577 | 0.954 ± 0.006 | 0.936 ± 0.003 | 0.967 ± 0.005 | 0.945 ± 0.002 | 0.974 ± 0.000 |
| LTAFDB | CLEF | non-AF | 62,068 | 0.902 ± 0.004 | 0.982 ± 0.009 | 0.854 ± 0.008 | 0.940 ± 0.002 | 0.961 ± 0.001 |
|  |  | AF | 45,577 | 0.973 ± 0.013 | 0.854 ± 0.008 | 0.982 ± 0.009 | 0.909 ± 0.002 | 0.961 ± 0.001 |
| Icentia11k | ResNet | non-AF | 23,587 | 0.976 ± 0.009 | 0.981 ± 0.009 | 0.790 ± 0.083 | 0.978 ± 0.004 | 0.983 ± 0.003 |
|  |  | AF | 2,740 | 0.832 ± 0.061 | 0.790 ± 0.083 | 0.981 ± 0.009 | 0.807 ± 0.042 | 0.983 ± 0.003 |
| Icentia11k | ResNet + Transformer | non-AF | 23,587 | 0.981 ± 0.007 | 0.986 ± 0.007 | 0.833 ± 0.057 | 0.983 ± 0.007 | 0.984 ± 0.008 |
|  |  | AF | 2,740 | 0.870 ± 0.060 | 0.833 ± 0.057 | 0.986 ± 0.007 | 0.851 ± 0.059 | 0.984 ± 0.008 |
| Icentia11k | CNN + BiGRU | non-AF | 23,587 | 0.992 ± 0.002 | 0.990 ± 0.006 | 0.930 ± 0.015 | 0.991 ± 0.003 | 0.994 ± 0.001 |
|  |  | AF | 2,740 | 0.913 ± 0.045 | 0.930 ± 0.015 | 0.990 ± 0.006 | 0.921 ± 0.024 | 0.994 ± 0.001 |
| Icentia11k | ECGFounder | non-AF | 23,587 | 0.999 ± 0.000 | 0.997 ± 0.000 | 0.995 ± 0.000 | 0.998 ± 0.000 | 0.997 ± 0.000 |
|  |  | AF | 2,740 | 0.976 ± 0.002 | 0.995 ± 0.000 | 0.997 ± 0.000 | 0.986 ± 0.001 | 0.997 ± 0.000 |
| Icentia11k | CLEF | non-AF | 23,587 | 0.984 ± 0.001 | 0.977 ± 0.003 | 0.861 ± 0.007 | 0.980 ± 0.002 | 0.985 ± 0.001 |
|  |  | AF | 2,740 | 0.811 ± 0.020 | 0.861 ± 0.007 | 0.977 ± 0.003 | 0.835 ± 0.012 | 0.986 ± 0.001 |
| CinC 2017 | ResNet | N | 759 | 0.847 ± 0.018 | 0.936 ± 0.022 | 0.753 ± 0.039 | 0.889 ± 0.005 | 0.921 ± 0.004 |
|  |  | A | 118 | 0.830 ± 0.026 | 0.757 ± 0.010 | 0.984 ± 0.003 | 0.792 ± 0.008 | 0.972 ± 0.006 |
|  |  | O | 361 | 0.765 ± 0.039 | 0.642 ± 0.045 | 0.921 ± 0.022 | 0.696 ± 0.015 | 0.871 ± 0.006 |
|  |  | Noisy | 42 | 0.739 ± 0.029 | 0.516 ± 0.036 | 0.994 ± 0.001 | 0.607 ± 0.030 | 0.966 ± 0.008 |
| CinC 2017 | ResNet + Transformer | N | 759 | 0.847 ± 0.021 | 0.904 ± 0.016 | 0.761 ± 0.039 | 0.874 ± 0.012 | 0.915 ± 0.016 |
|  |  | A | 118 | 0.794 ± 0.017 | 0.757 ± 0.034 | 0.980 ± 0.003 | 0.774 ± 0.010 | 0.971 ± 0.006 |
|  |  | O | 361 | 0.734 ± 0.021 | 0.646 ± 0.028 | 0.908 ± 0.011 | 0.687 ± 0.015 | 0.869 ± 0.008 |
|  |  | Noisy | 42 | 0.696 ± 0.098 | 0.611 ± 0.192 | 0.990 ± 0.007 | 0.633 ± 0.075 | 0.960 ± 0.016 |
| CinC 2017 | CNN + BiGRU | N | 759 | 0.866 ± 0.007 | 0.925 ± 0.034 | 0.791 ± 0.020 | 0.894 ± 0.013 | 0.935 ± 0.003 |
|  |  | A | 118 | 0.823 ± 0.057 | 0.797 ± 0.066 | 0.982 ± 0.008 | 0.807 ± 0.019 | 0.985 ± 0.002 |
|  |  | O | 361 | 0.801 ± 0.065 | 0.645 ± 0.049 | 0.934 ± 0.033 | 0.712 ± 0.009 | 0.896 ± 0.002 |
|  |  | Noisy | 42 | 0.563 ± 0.018 | 0.810 ± 0.104 | 0.979 ± 0.002 | 0.663 ± 0.040 | 0.981 ± 0.007 |
| CinC 2017 | ECGFounder | N | 759 | 0.897 ± 0.002 | 0.832 ± 0.026 | 0.861 ± 0.008 | 0.863 ± 0.013 | 0.919 ± 0.005 |
|  |  | A | 118 | 0.891 ± 0.004 | 0.856 ± 0.008 | 0.989 ± 0.000 | 0.873 ± 0.003 | 0.984 ± 0.001 |
|  |  | O | 361 | 0.691 ± 0.033 | 0.766 ± 0.014 | 0.864 ± 0.023 | 0.726 ± 0.012 | 0.879 ± 0.004 |
|  |  | Noisy | 42 | 0.528 ± 0.021 | 0.770 ± 0.014 | 0.977 ± 0.002 | 0.626 ± 0.013 | 0.982 ± 0.002 |
| CinC 2017 | CLEF | N | 759 | 0.853 ± 0.002 | 0.896 ± 0.010 | 0.775 ± 0.005 | 0.874 ± 0.005 | 0.916 ± 0.002 |
|  |  | A | 118 | 0.746 ± 0.018 | 0.811 ± 0.013 | 0.972 ± 0.003 | 0.777 ± 0.004 | 0.976 ± 0.002 |
|  |  | O | 361 | 0.725 ± 0.024 | 0.625 ± 0.021 | 0.906 ± 0.014 | 0.671 ± 0.009 | 0.859 ± 0.009 |
|  |  | Noisy | 42 | 0.666 ± 0.078 | 0.659 ± 0.084 | 0.988 ± 0.005 | 0.656 ± 0.006 | 0.960 ± 0.003 |

### 8.6 Training of the shared models

| Model | Seed | Parameters | Epochs run | Selected epoch | Mean val. macro-F1 | Minutes |
|---|---|---|---|---|---|---|
| ResNet | 42 | 1,639,401 | 18 | 12 | 0.861 | 79 |
| ResNet | 43 | 1,639,401 | 18 | 12 | 0.854 | 79 |
| ResNet | 44 | 1,639,401 | 14 | 8 | 0.849 | 62 |
| ResNet + Transformer | 42 | 984,009 | 16 | 10 | 0.877 | 154 |
| ResNet + Transformer | 43 | 984,009 | 10 | 4 | 0.878 | 96 |
| ResNet + Transformer | 44 | 984,009 | 14 | 8 | 0.884 | 106 |
| CNN + BiGRU | 42 | 533,609 | 16 | 10 | 0.896 | 38 |
| CNN + BiGRU | 43 | 533,609 | 11 | 5 | 0.887 | 27 |
| CNN + BiGRU | 44 | 533,609 | 14 | 8 | 0.894 | 31 |
| ECGFounder | 42 | 30,665,817 | 17 | 11 | 0.884 | 251 |
| ECGFounder | 43 | 30,665,817 | 17 | 11 | 0.884 | 198 |
| ECGFounder | 44 | 30,665,817 | 19 | 13 | 0.883 | 231 |
| CLEF | 42 | 30,665,817 | 20 | 14 | 0.831 | 287 |
| CLEF | 43 | 30,665,817 | 20 | 14 | 0.823 | 244 |
| CLEF | 44 | 30,665,817 | 18 | 12 | 0.828 | 123 |

Minutes = training plus validation time of one fit; two fits ran on the GPU at the same time.

### 8.7 Every shared fit

| Dataset | Model | Seed | Accuracy | Macro-F1 | Balanced acc. | Macro AUROC | Macro AUPRC |
|---|---|---|---|---|---|---|---|
| MITDB | ResNet | 42 | 0.935 | 0.678 | 0.684 | 0.892 | 0.688 |
| MITDB | ResNet | 43 | 0.942 | 0.707 | 0.709 | 0.941 | 0.726 |
| MITDB | ResNet | 44 | 0.939 | 0.696 | 0.697 | 0.889 | 0.710 |
| MITDB | ResNet + Transformer | 42 | 0.935 | 0.679 | 0.685 | 0.942 | 0.719 |
| MITDB | ResNet + Transformer | 43 | 0.932 | 0.720 | 0.733 | 0.921 | 0.714 |
| MITDB | ResNet + Transformer | 44 | 0.942 | 0.698 | 0.695 | 0.951 | 0.741 |
| MITDB | CNN + BiGRU | 42 | 0.929 | 0.689 | 0.714 | 0.926 | 0.726 |
| MITDB | CNN + BiGRU | 43 | 0.943 | 0.725 | 0.728 | 0.884 | 0.715 |
| MITDB | CNN + BiGRU | 44 | 0.940 | 0.712 | 0.726 | 0.929 | 0.732 |
| MITDB | ECGFounder | 42 | 0.949 | 0.775 | 0.767 | 0.972 | 0.792 |
| MITDB | ECGFounder | 43 | 0.951 | 0.778 | 0.770 | 0.977 | 0.795 |
| MITDB | ECGFounder | 44 | 0.950 | 0.774 | 0.766 | 0.973 | 0.791 |
| MITDB | CLEF | 42 | 0.903 | 0.644 | 0.678 | 0.920 | 0.659 |
| MITDB | CLEF | 43 | 0.909 | 0.626 | 0.658 | 0.922 | 0.659 |
| MITDB | CLEF | 44 | 0.908 | 0.634 | 0.660 | 0.920 | 0.656 |
| SVDB | ResNet | 42 | 0.883 | 0.675 | 0.763 | 0.944 | 0.688 |
| SVDB | ResNet | 43 | 0.891 | 0.698 | 0.806 | 0.957 | 0.743 |
| SVDB | ResNet | 44 | 0.872 | 0.684 | 0.788 | 0.946 | 0.683 |
| SVDB | ResNet + Transformer | 42 | 0.885 | 0.696 | 0.839 | 0.959 | 0.753 |
| SVDB | ResNet + Transformer | 43 | 0.881 | 0.721 | 0.840 | 0.958 | 0.736 |
| SVDB | ResNet + Transformer | 44 | 0.852 | 0.693 | 0.829 | 0.954 | 0.739 |
| SVDB | CNN + BiGRU | 42 | 0.873 | 0.699 | 0.849 | 0.954 | 0.715 |
| SVDB | CNN + BiGRU | 43 | 0.882 | 0.685 | 0.838 | 0.965 | 0.799 |
| SVDB | CNN + BiGRU | 44 | 0.905 | 0.710 | 0.847 | 0.965 | 0.805 |
| SVDB | ECGFounder | 42 | 0.901 | 0.703 | 0.736 | 0.928 | 0.716 |
| SVDB | ECGFounder | 43 | 0.906 | 0.707 | 0.732 | 0.929 | 0.715 |
| SVDB | ECGFounder | 44 | 0.898 | 0.696 | 0.731 | 0.926 | 0.709 |
| SVDB | CLEF | 42 | 0.813 | 0.588 | 0.711 | 0.891 | 0.641 |
| SVDB | CLEF | 43 | 0.828 | 0.581 | 0.702 | 0.894 | 0.643 |
| SVDB | CLEF | 44 | 0.827 | 0.574 | 0.693 | 0.889 | 0.634 |
| AFDB | ResNet | 42 | 0.755 | 0.749 | 0.788 | 0.847 | 0.794 |
| AFDB | ResNet | 43 | 0.874 | 0.868 | 0.896 | 0.974 | 0.971 |
| AFDB | ResNet | 44 | 0.757 | 0.753 | 0.796 | 0.850 | 0.806 |
| AFDB | ResNet + Transformer | 42 | 0.952 | 0.948 | 0.959 | 0.990 | 0.990 |
| AFDB | ResNet + Transformer | 43 | 0.898 | 0.892 | 0.917 | 0.981 | 0.977 |
| AFDB | ResNet + Transformer | 44 | 0.917 | 0.911 | 0.932 | 0.987 | 0.986 |
| AFDB | CNN + BiGRU | 42 | 0.930 | 0.924 | 0.936 | 0.981 | 0.979 |
| AFDB | CNN + BiGRU | 43 | 0.870 | 0.865 | 0.897 | 0.985 | 0.984 |
| AFDB | CNN + BiGRU | 44 | 0.978 | 0.976 | 0.979 | 0.993 | 0.991 |
| AFDB | ECGFounder | 42 | 0.987 | 0.986 | 0.987 | 0.994 | 0.994 |
| AFDB | ECGFounder | 43 | 0.985 | 0.984 | 0.985 | 0.993 | 0.993 |
| AFDB | ECGFounder | 44 | 0.987 | 0.985 | 0.986 | 0.994 | 0.993 |
| AFDB | CLEF | 42 | 0.820 | 0.815 | 0.849 | 0.948 | 0.944 |
| AFDB | CLEF | 43 | 0.818 | 0.813 | 0.851 | 0.956 | 0.953 |
| AFDB | CLEF | 44 | 0.835 | 0.830 | 0.867 | 0.967 | 0.965 |
| LTAFDB | ResNet | 42 | 0.914 | 0.910 | 0.902 | 0.942 | 0.939 |
| LTAFDB | ResNet | 43 | 0.939 | 0.937 | 0.933 | 0.961 | 0.961 |
| LTAFDB | ResNet | 44 | 0.918 | 0.917 | 0.921 | 0.968 | 0.968 |
| LTAFDB | ResNet + Transformer | 42 | 0.942 | 0.940 | 0.939 | 0.963 | 0.961 |
| LTAFDB | ResNet + Transformer | 43 | 0.914 | 0.911 | 0.907 | 0.964 | 0.966 |
| LTAFDB | ResNet + Transformer | 44 | 0.878 | 0.877 | 0.886 | 0.966 | 0.966 |
| LTAFDB | CNN + BiGRU | 42 | 0.943 | 0.942 | 0.944 | 0.968 | 0.966 |
| LTAFDB | CNN + BiGRU | 43 | 0.930 | 0.929 | 0.930 | 0.961 | 0.954 |
| LTAFDB | CNN + BiGRU | 44 | 0.922 | 0.920 | 0.925 | 0.967 | 0.967 |
| LTAFDB | ECGFounder | 42 | 0.952 | 0.951 | 0.950 | 0.973 | 0.974 |
| LTAFDB | ECGFounder | 43 | 0.956 | 0.955 | 0.953 | 0.974 | 0.975 |
| LTAFDB | ECGFounder | 44 | 0.953 | 0.952 | 0.952 | 0.974 | 0.975 |
| LTAFDB | CLEF | 42 | 0.926 | 0.923 | 0.917 | 0.962 | 0.962 |
| LTAFDB | CLEF | 43 | 0.930 | 0.926 | 0.920 | 0.960 | 0.960 |
| LTAFDB | CLEF | 44 | 0.929 | 0.925 | 0.918 | 0.961 | 0.962 |
| Icentia11k | ResNet | 42 | 0.968 | 0.910 | 0.888 | 0.985 | 0.945 |
| Icentia11k | ResNet | 43 | 0.961 | 0.901 | 0.923 | 0.984 | 0.920 |
| Icentia11k | ResNet | 44 | 0.953 | 0.867 | 0.845 | 0.979 | 0.879 |
| Icentia11k | ResNet + Transformer | 42 | 0.976 | 0.933 | 0.926 | 0.987 | 0.968 |
| Icentia11k | ResNet + Transformer | 43 | 0.956 | 0.879 | 0.872 | 0.974 | 0.931 |
| Icentia11k | ResNet + Transformer | 44 | 0.978 | 0.938 | 0.930 | 0.991 | 0.976 |
| Icentia11k | CNN + BiGRU | 42 | 0.988 | 0.968 | 0.969 | 0.995 | 0.991 |
| Icentia11k | CNN + BiGRU | 43 | 0.985 | 0.959 | 0.953 | 0.995 | 0.989 |
| Icentia11k | CNN + BiGRU | 44 | 0.977 | 0.941 | 0.957 | 0.993 | 0.982 |
| Icentia11k | ECGFounder | 42 | 0.997 | 0.992 | 0.996 | 0.997 | 0.998 |
| Icentia11k | ECGFounder | 43 | 0.997 | 0.992 | 0.996 | 0.997 | 0.998 |
| Icentia11k | ECGFounder | 44 | 0.997 | 0.991 | 0.996 | 0.997 | 0.998 |
| Icentia11k | CLEF | 42 | 0.961 | 0.901 | 0.917 | 0.984 | 0.933 |
| Icentia11k | CLEF | 43 | 0.967 | 0.914 | 0.923 | 0.987 | 0.943 |
| Icentia11k | CLEF | 44 | 0.965 | 0.908 | 0.916 | 0.986 | 0.938 |
| CinC 2017 | ResNet | 42 | 0.818 | 0.737 | 0.708 | 0.929 | 0.795 |
| CinC 2017 | ResNet | 43 | 0.820 | 0.750 | 0.714 | 0.932 | 0.812 |
| CinC 2017 | ResNet | 44 | 0.830 | 0.751 | 0.716 | 0.936 | 0.812 |
| CinC 2017 | ResNet + Transformer | 42 | 0.797 | 0.733 | 0.703 | 0.922 | 0.802 |
| CinC 2017 | ResNet + Transformer | 43 | 0.817 | 0.766 | 0.782 | 0.936 | 0.836 |
| CinC 2017 | ResNet + Transformer | 44 | 0.811 | 0.728 | 0.703 | 0.928 | 0.814 |
| CinC 2017 | CNN + BiGRU | 42 | 0.819 | 0.761 | 0.778 | 0.946 | 0.850 |
| CinC 2017 | CNN + BiGRU | 43 | 0.834 | 0.774 | 0.810 | 0.952 | 0.868 |
| CinC 2017 | CNN + BiGRU | 44 | 0.840 | 0.771 | 0.795 | 0.950 | 0.853 |
| CinC 2017 | ECGFounder | 42 | 0.826 | 0.776 | 0.808 | 0.944 | 0.860 |
| CinC 2017 | ECGFounder | 43 | 0.813 | 0.772 | 0.811 | 0.942 | 0.852 |
| CinC 2017 | ECGFounder | 44 | 0.802 | 0.768 | 0.799 | 0.938 | 0.843 |
| CinC 2017 | CLEF | 42 | 0.802 | 0.743 | 0.726 | 0.929 | 0.809 |
| CinC 2017 | CLEF | 43 | 0.810 | 0.748 | 0.752 | 0.930 | 0.817 |
| CinC 2017 | CLEF | 44 | 0.801 | 0.742 | 0.765 | 0.925 | 0.809 |

Full precision: `results_shared/tables/per_fit_results.csv`. Predictions and probabilities of every test
unit: `runs/shared/seed<S>/<model>/<dataset>/`.

### 8.8 Integrity of the shared run

Checked by `build_package.py` when this report was written:

* PASSED: All 15 shared fits (5 models × 3 seeds) finished, each tested on all 6 datasets
* PASSED: Every shared weight file `best.pt` matches the SHA-256 recorded when it was selected
* PASSED: Each test set was scored with the weights of the selected epoch
* PASSED: The 90 shared test sets are identical to those of the separate models (same SHA-256 of the test windows and same number of test units)
* PASSED: The study code, splits and data used by the shared run are identical to those of the separate run (same SHA-256 in both protocol locks)
* PASSED: The shared code has not changed since the shared run started

## 9. Limitations

* **Few test patients.** MITDB, SVDB and LTAFDB have 22, 12 and 13 test patients, and AFDB has 3. The
  intervals are wide, and the AFDB scores describe three patients rather than a population.
* **Few validation patients.** MITDB has 4 and AFDB 3, so the choice of epoch is noisy there.
* **CinC 2017 is split by recording.** The dataset has no patient identifiers, so two recordings of one
  person could be in different splits.
* **Three seeds** give only a rough estimate of the training randomness. The bootstrap intervals describe
  the sampling of test subjects, not the variation between training runs.
* **One shared training recipe.** Hyperparameters were set in advance and not tuned per model, so a model
  could do better with its own tuning.
* **The comparison is between complete systems.** The foundation models also differ from the other three
  in size (30.7 M against 0.5-1.6 M parameters), input rate (500 against 250 Hz) and learning rate, so a
  difference cannot be attributed to pre-training alone.
* **Two-lead use of one-lead foundation models.** Their first kernel was copied to both leads; the released
  weights were not pre-trained on two leads.
* **Pre-training data.** According to their papers and release pages, ECGFounder was pre-trained on the
  Harvard-Emory ECG Database (10,771,552 mostly 10-second 12-lead clinical ECGs from 1,818,247 patients;
  the one-lead model on lead I and leads derived from it), and CLEF on MIMIC-IV-ECG (10-second 12-lead
  ECGs recorded at Beth Israel Deaconess Medical Center between 2008 and 2019). None of the six study
  datasets is named as pre-training data. The released files agree: the ECGFounder file still holds its
  150-label pre-training output layer (CinC 2017 has 4 classes), and the CLEF file records a
  MIMIC-IV pre-training run (`resnet_mimiciv_pretrain`). The ECGFounder paper uses CinC 2017 only as an
  external test set, and the CLEF paper uses Icentia11k only for downstream evaluation. CLEF's
  pre-training added noise from the MIT-BIH Noise Stress Test Database as augmentation; the only ECGs in
  that database are noisy copies of MITDB records 118 and 119, which are in the MITDB training split
  here, not the test split. Patient overlap cannot be ruled out completely, because the pre-training
  databases are de-identified: MITDB was also recorded in Boston (Beth Israel Hospital, 1975-1979), but
  decades earlier and as ambulatory recordings rather than 10-second clinical ECGs.
* **The second MITDB lead varies** (V1 in 37 records, V5, V2 or V4 in the other 6).
* **Fusion and unclassifiable beats are not used,** so the beat results do not cover all AAMI classes.
* **Icentia11k is a subset** of 510 patients with mostly about 70 min per patient. Its AF share is
  set by the selection (60 of 510 patients) and is not a population prevalence.
* **No external validation.** Each model is tested on the database it was trained on.
* **Shared against separate is not a single-factor comparison.** Besides the sharing, the shared models
  differ in batch composition (64 windows of each dataset against 256 of one), in the number of training
  steps and in the choice of epoch (one for all datasets against one per dataset). Their hyperparameters
  were taken from the separate models, not tuned for shared training.
* **Possible patient overlap between databases.** MITDB, SVDB, AFDB and LTAFDB come from PhysioNet and have
  no common patient identifiers, so it cannot be checked whether one person appears in more than one
  database; a shared model could then have trained on a person who is in another database's test split.
* **The shared comparison tests are Holm-adjusted per dataset and metric** (5 models), not over all 25
  comparisons together.

## 10. Code guide

| File | Content |
|---|---|
| `study/protocol.json` | Every setting of the study (copied in Appendix A) |
| `study/datasets.py` | Dataset descriptions, subject-level splits, window definitions, labels |
| `study/signals.py` | Reading, band-pass filter, resampling, z-score |
| `study/prepare.py` | Builds the window arrays and records file hashes, counts and exclusions |
| `study/models.py` | The five classifiers, the shared readout, loading of the released weights |
| `study/vendor/` | Backbone architecture code with its licenses and sources |
| `study/training.py` | One fit: training loop, validation, epoch selection, exact resume |
| `study/evaluate.py` | The single test evaluation of a fit |
| `study/metrics.py` | Metrics, recording-level aggregation for CinC 2017, subject-level bootstrap |
| `study/run.py` | Pilot, locked full run, two GPU workers |
| `study/monitor.py`, `study/report.py` | Progress window; tables and figures |
| `tests/test_study.py` | 29 tests of labels, splits, signals, metrics, models, training and data |
| `splits.json` | The subjects of every split |
| `download_datasets.py`, `extract_ltafdb.py`, `DATASETS.md` | Obtaining the raw data |
| `shared/protocol.json` | Settings of the shared models that differ from `study/protocol.json` (Appendix A) |
| `shared/models.py` | Shared classifier: one first convolution per lead count, shared backbone, one head per task |
| `shared/training.py` | One shared fit: mixed batches of all six datasets, validation, epoch selection, exact resume |
| `shared/evaluate.py` | The single test evaluation of a shared fit on each dataset |
| `shared/common.py`, `shared/run.py` | Job list, protocol lock, pilot and locked full run with two GPU workers |
| `shared/monitor.py`, `shared/report.py` | Progress window; tables and figure of section 8 |
| `tests/test_shared.py` | 7 tests: batch sampling, equality with the separate models at equal weights, lead check, every used parameter trains, bit-identical resume |
| `build_package.py` | Writes this report and the zip file |

Results of each fit, in `runs/full/seed<S>/<dataset>/<model>/`:

| File | Content |
|---|---|
| `config.json` | Settings of the fit, class counts and class weights |
| `history.csv`, `history.json` | Loss, validation metrics and learning rate of every epoch |
| `selected.json` | Selected epoch and the SHA-256 of its weights |
| `val_probabilities.npy`, `test_probabilities.npy` | Predicted class probabilities |
| `test_predictions.csv.gz` | True and predicted class of every test unit |
| `test_metrics.json` | All test metrics |

`runs/full/logs/` and `runs/full/events/` hold the complete training logs.

The shared fits are in `runs/shared/seed<S>/<model>/` (`config.json`, `history.csv`, `history.json`,
`selected.json`) with one folder per dataset holding its probabilities, predictions and
`test_metrics.json`. Logs: `runs/shared/logs/`, `runs/shared/events/` and `logs/shared_runner.log`.
Tables and figure: `results_shared/` (`RESULTS_SHARED.md`, LaTeX and Markdown tables, CSV files).

**Not in the zip because of their size:** the raw data (14 GB), the window arrays (23 GB), the released
foundation-model weights (0.7 GB) and the 105 trained weight files `best.pt` (90 separate, 15 shared). The
SHA-256 of every trained weight file is in `results/tables/trained_weights.csv`. The sources and SHA-256 of the released
weights are in `pretrained/*.json`.

**Known text error.** `study/datasets.py` and `cache/mitdb/manifest.json` describe the MITDB leads as
"V1 in 40 of 44 used records". The correct count is 37 of 43 (section 2.4). Both files are part of the
hashed study protocol and were left as they were during training; `study/report.py` prints the corrected
text. The sentence is a description only and affects no window, label or metric.

## 11. Reproducing the study

Environment: Windows 11, Python 3.14, PyTorch 2.14.1 (CUDA 13.0), NVIDIA RTX A6000 (48 GB). Package
versions are in `requirements-study.lock`.

1. Create a virtual environment in `.venv` and install `requirements-study.lock`. PyTorch comes from its
   CUDA package index.
2. Download the raw data with `download_datasets.py` (see `DATASETS.md`), and put the two released weight
   files in `pretrained/`.
3. Run the numbered command files in order: `1_run_tests.cmd` (the data tests need step 2 of the command
   files), `2_prepare_data.cmd`, `3_run_pilot.cmd`, `4_run_full_training.cmd`. `5_show_progress.cmd`
   shows progress and `6_build_report.cmd` rebuilds the tables.

Rebuilding the tables with `6_build_report.cmd` also needs the trained weights, because their hashes are
checked first.

4. Shared models, after the separate run: `7_run_shared_training.cmd` runs the shared pilot and then the
   15 shared fits; `8_show_shared_progress.cmd` shows progress. The tables of section 8 are written at the
   end and can be rebuilt with `.venv\Scripts\python.exe -m shared.report`. The tests of both
   experiments run with `tests\run_all.py`.

### 11.1 Integrity

* Deterministic GPU computation (`torch.use_deterministic_algorithms`, no TF32, fixed cuBLAS
  workspace); every random generator is re-seeded from (seed, dataset, model, epoch). Two runs,
  and a run interrupted after epoch 2 and resumed, give bit-identical weights (tests).
* The pilot must pass with the exact code and data before the full run starts; the full run
  records SHA-256 hashes of every code file, every data cache and the released weights
  (`runs/full/protocol_lock.json`) and refuses to continue if any of them changes.
* Every raw record file is hashed in `cache/<dataset>/records.csv`; every fit stores the
  SHA-256 of its selected weights and of its test probabilities. Before any table is written,
  the report verifies these hashes, verifies that all models of a dataset were tested on the
  same windows, and recomputes the metrics from the saved probabilities.

Checks passed when the tables were built:

* best.pt of all 90 fits matches the SHA-256 recorded at selection and at test time
* every model of a dataset was tested on identical test windows (same test_set_sha256)
* test probabilities match the SHA-256 recorded at evaluation time
* accuracy, macro-F1 and balanced accuracy recomputed from the saved probabilities match test_metrics.json

## Appendix A: all settings

`study/protocol.json`:

```json
{
  "study": "Native-lead comparison of five ECG classifiers on six public PhysioNet datasets (10-second windows)",
  "version": 1,
  "seeds": [
    42,
    43,
    44
  ],
  "datasets": [
    "mitdb",
    "svdb",
    "afdb",
    "ltafdb",
    "icentia11k",
    "cinc2017"
  ],
  "models": [
    "resnet",
    "resnet_transformer",
    "cnn_bigru",
    "ecgfounder",
    "clef"
  ],
  "window_seconds": 10,
  "model_input_hz": {
    "resnet": 250,
    "resnet_transformer": 250,
    "cnn_bigru": 250,
    "ecgfounder": 500,
    "clef": 500
  },
  "preprocessing": {
    "description": "Identical for every model. Band-pass the whole record at its native rate, cut the target window with a guard on both sides, resample the guarded segment to 250 Hz and to 500 Hz, drop the guard, z-score every channel of every window.",
    "bandpass_hz": [
      0.67,
      40.0
    ],
    "bandpass_order": 4,
    "guard_seconds": 2,
    "flat_channel_std_mv": 0.001,
    "storage_dtype": "float16"
  },
  "labels": {
    "beat": [
      "N",
      "S",
      "V"
    ],
    "af": [
      "non-AF",
      "AF"
    ],
    "cinc": [
      "N",
      "A",
      "O",
      "~"
    ]
  },
  "aami_beat_groups": {
    "N": [
      "N",
      "L",
      "R",
      "e",
      "j"
    ],
    "S": [
      "A",
      "a",
      "J",
      "S"
    ],
    "V": [
      "V",
      "E"
    ]
  },
  "af_window_rule": {
    "description": "A 10 s window is AF when at least half of it lies inside an annotated (AFIB episode. Windows with less than half of their duration inside any annotated rhythm episode have an unknown rhythm and are excluded.",
    "min_af_fraction": 0.5,
    "min_annotated_fraction": 0.5
  },
  "cinc2017_reference": "REFERENCE-v3.csv",
  "training_window_cap_per_subject": {
    "description": "Training split only, class-stratified random sample with a fixed seed. Validation and test splits are never capped.",
    "ltafdb": 2000
  },
  "training": {
    "batch_size": 256,
    "eval_batch_size": 1024,
    "max_epochs": 30,
    "max_epochs_min_steps": 6000,
    "max_epochs_rule": "A fit ends after at most max(max_epochs, ceil(max_epochs_min_steps / training steps per epoch)) epochs, so that the small training sets can take as many optimizer steps as they need: MITDB 42, CinC 2017 77, every other dataset 30 epochs. Early stopping usually ends a fit before that.",
    "min_epochs": 5,
    "early_stopping_patience": 6,
    "optimizer": "AdamW",
    "betas": [
      0.9,
      0.999
    ],
    "weight_decay": 0.0001,
    "lr_new_parameters": 0.0003,
    "lr_pretrained_parameters": 1e-05,
    "pretrained_head_warmup_epochs": 2,
    "lr_scheduler": {
      "type": "ReduceLROnPlateau",
      "mode": "max",
      "factor": 0.5,
      "patience": 2,
      "min_lr": 1e-07
    },
    "gradient_clip_norm": 1.0,
    "class_weight_power": 0.5,
    "class_weight_clip": [
      0.5,
      5.0
    ],
    "augmentation": {
      "amplitude_scale": [
        0.9,
        1.1
      ],
      "gaussian_noise_std": 0.01
    },
    "precision": "bfloat16 autocast, float32 weights",
    "selection_metric": "validation macro-F1 with argmax decisions (recording-level for cinc2017)",
    "deterministic": true
  },
  "evaluation": {
    "decision_rule": "argmax of the softmax probabilities, no threshold tuning",
    "bootstrap_replicates": 2000,
    "bootstrap_seed": 20261218,
    "bootstrap_unit": "subject (patient or recording)",
    "confidence_level": 0.95
  },
  "pilot": {
    "description": "Short end-to-end check of every dataset x model on real data before the locked run. No pilot number is a result.",
    "seed": 42,
    "epochs": 3,
    "steps_per_epoch": 8,
    "pretrained_head_warmup_epochs": 1,
    "max_eval_windows": 3000,
    "benchmark_steps": 25,
    "benchmark_warmup_steps": 5
  },
  "workers": 2
}
```

`shared/protocol.json` (shared models, section 8):

```json
{
  "study": "Shared models: one model per architecture trained on all six datasets together, each dataset on its native leads",
  "version": 1,
  "inherits": "Everything not listed here (windows, labels, splits, preprocessing, optimizer, learning rates, loss weights, augmentation, early stopping, decision rule, bootstrap) is taken unchanged from study/protocol.json.",
  "input_layers": "One first convolution for one-lead datasets and one for two-lead datasets. All later layers are shared by all datasets.",
  "output_layers": "One linear layer per task: beat (MITDB, SVDB), af (AFDB, LTAFDB, Icentia11k), cinc (CinC 2017).",
  "windows_per_dataset_and_step": 64,
  "steps_per_epoch": 1000,
  "max_epochs": 30,
  "batch_rule": "Every step uses 64 training windows of each of the six datasets (384 in total), so that a large dataset cannot dominate. The windows of a dataset are used in a random order without replacement; when all have been used, a new random order starts.",
  "loss_rule": "Class-weighted cross-entropy per dataset (same class weights as the separate models), then the unweighted mean over the six datasets.",
  "selection_metric": "Unweighted mean of the six validation macro-F1 scores. One epoch, and so one set of weights, is selected for all datasets.",
  "pilot": {
    "seed": 42,
    "epochs": 3,
    "steps_per_epoch": 8
  },
  "workers": 2
}
```

## Appendix B: hashes of the locked code

Recorded in `runs/full/protocol_lock.json` when the full run started
(2026-12-18T08:27:35+00:00).

| File | SHA-256 |
|---|---|
| `study/__init__.py` | `6eb50bb2f242a943ca39494ff5fe3e9af89efb11952780070d34b1752ca44b53` |
| `study/common.py` | `96ad8f11640c82b82c3d3c345bc976df9169c22f987b442583e948ad695832da` |
| `study/datasets.py` | `18032d05c69cae6ef8e190a4e995ab7a1b18b50432c6c52879ec7a031c8fbc64` |
| `study/evaluate.py` | `a89a8e5b0fe25be070744078f961e46e268dde67693e68d27fc66245e9e88318` |
| `study/metrics.py` | `745ab40ebd180514af5def6a32a3589055fa20c13307576b8ecca10bb5eba24f` |
| `study/models.py` | `fe08fbc00a732b9bbf46b80e335088dc62d08551495831076ccf466638c6ef09` |
| `study/prepare.py` | `ff3c74322c5cf81108ae053b4900ccd09fd7b95dd61dc29c599635ce8ac12138` |
| `study/run.py` | `53e703d84a790cca62668e77f61169fa37c16f32720cd353fa59743057a107e2` |
| `study/signals.py` | `cd312f36553af182972240d7db19d791b3919f12247b8d1977e36486f814a14e` |
| `study/training.py` | `8b9bfd70cae745e622610fe68445adc9e8c79186f6411cf667d3b2134d9e2f22` |
| `study/vendor/__init__.py` | `64e0753312b1f9aa3df532b4f725e52c3d97b5a100e4a5674bdce30a26f849b2` |
| `study/vendor/cnn_bigru.py` | `4eb7734b49686094df6631bccacf86fb8e5f06ba66cbb9f0b445607a42650548` |
| `study/vendor/foundation_net1d.py` | `1c12731f482f6040002a862d93003d271c398664a287fe11a0a030e67d7eeba0` |
| `study/vendor/long_transformer.py` | `5159280037b912d82ad43fb694845efea40acc98644f3c40ef808bfefba5bfd1` |
| `study/vendor/scratch_net1d.py` | `dfadc19814fced677b0ffc3d2a9d6ae9c73c491957772fba221623cea0326dd6` |
| `study/protocol.json` | `3c97d9523f9e832e183ec0a61e81de96aceba48885671a4910142c4d540cc46c` |
| `study/vendor/SOURCES.json` | `2083abe81b518f314f2d9f3c67423c30f676cf16d1d8a8bba9dc7ccd29e683f1` |
| `splits.json` | `9258357fddcc7c9cd343d089e0f3e68b369323959b0bb17ac36267ddafb3f591` |

Shared models: recorded in `runs/shared/protocol_lock.json` when the shared run started
(2026-12-21T02:24:24+00:00). That lock also holds every file above with the same SHA-256 (checked in
section 8.8), plus:

| File | SHA-256 |
|---|---|
| `shared/__init__.py` | `f319e731c963a82b417424c4704bd27208f6f05dc20c3b201b63687f449da412` |
| `shared/common.py` | `c00d2962ab9a4fac4ec168ed3b40827955631a9374bc5d5078db5c8a0d79f240` |
| `shared/evaluate.py` | `4075ecc8b0b067ec84f5279b85e96ed41dc618afc29fc7b45101f38284ee3408` |
| `shared/models.py` | `81657f70bd2a7bae7188968b46d59efcd32d7f5ca49c45c518276dc98c362882` |
| `shared/protocol.json` | `8b3a7e5ab773e875adb403cd715d0421a73b4520129917720118cb3582446260` |
| `shared/run.py` | `727fd6bcbfcb6a4eee598d7d529c3e82f8c73e1b398a960663e993b5c23b57bf` |
| `shared/training.py` | `15a742b9ca8464782216099ef3d5efbc7b592503f19c6def00940d8e7c29e862` |
