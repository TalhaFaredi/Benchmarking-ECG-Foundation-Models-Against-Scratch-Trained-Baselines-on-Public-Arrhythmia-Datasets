# Study protocol (methods)

This protocol describes the separate-model experiment. The shared-model experiment uses the same dataset windows and preprocessing with the additional settings in [shared/protocol.json](shared/protocol.json) and [section 8 of the full report](FULL_REPORT.md#8-shared-models-one-model-for-all-six-datasets).

This text describes exactly what the code in `study/` does, with every number taken from
`study/protocol.json` or from the generated data manifests. The counts tables are also
generated automatically in `results/tables/table1_datasets.*` and
`results/tables/table1b_class_counts.*`; if anything here ever disagrees with those files,
the generated files are authoritative.

## 1. Design

Five classifiers are trained and tested separately on each of six public PhysioNet datasets,
each dataset with its native number of leads. Each (model, dataset) pair is trained with three
seeds (42, 43, 44), giving 90 fits. Every fit uses the same windows, labels, subject-level
splits, preprocessing, training-window order, loss, optimizer, batch size, epoch budget,
early-stopping rule, selection metric and test procedure. Only architectural settings
differ: the input rate, and for the two pre-trained models a lower learning rate on the
released weights plus two head-only warm-up epochs.

## 2. Datasets and subject-level splits

| Dataset | Task | Classes | Leads used | Native rate | Subjects train / val / test | Windows train / val / test |
|---|---|---|---|---|---|---|
| MITDB (MIT-BIH Arrhythmia) | beat | N / S / V | 2 (MLII + V1, V2, V4 or V5) | 360 Hz | 17 / 4 / 22 | 37,216 / 11,154 / 49,039 |
| SVDB (MIT-BIH Supraventricular Arrhythmia) | beat | N / S / V | 2 | 128 Hz | 54 / 12 / 12 | 127,446 / 26,275 / 29,746 |
| AFDB (MIT-BIH Atrial Fibrillation) | rhythm | non-AF / AF | 2 | 250 Hz | 17 / 3 / 3 | 62,242 / 11,046 / 11,046 |
| LTAFDB (Long-Term AF) | rhythm | non-AF / AF | 2 | 128 Hz | 58 / 13 / 13 | 116,000 / 105,062 / 107,645 |
| Icentia11k (510-patient subset) | rhythm | non-AF / AF | 1 | 250 Hz | 353 / 74 / 76 | 112,678 / 21,366 / 26,327 |
| CinC 2017 (training set) | rhythm | Normal / AF / Other / Noisy | 1 | 300 Hz | 5,968 / 1,280 / 1,280 recordings | 20,059 / 4,353 / 4,268 crops |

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
  section 3), leaving 353 / 74 / 76 patients with windows.
* **CinC 2017:** 8,528 recordings split 70/15/15, stratified by label. Labels are from
  `REFERENCE-v3.csv`, the final relabelled reference of the challenge.

No subject appears in more than one partition (checked when the splits are loaded, when the
cache is built, and in the tests).

## 3. Windows and labels (10 s for every dataset)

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

## 4. Preprocessing (identical for every model)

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

## 5. Models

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

## 6. Training (identical for every model)

* AdamW (β = 0.9, 0.999; weight decay 1e-4), batch size 256, last incomplete batch dropped.
  Learning rate 3e-4 for randomly initialized weights (whole scratch models; the new head of
  the foundation models) and 1e-5 for pre-trained weights. The pre-trained backbone is frozen
  for the first 2 epochs (head only); the learning-rate schedule starts after that.
* ReduceLROnPlateau on validation macro-F1 (factor 0.5, patience 2 epochs, minimum 1e-7).
* Class-weighted cross-entropy, w_c = clip(sqrt(N / (K · n_c)), 0.5, 5) with n_c the training
  windows of class c (values per dataset in `results/RESULTS.md`, section 1).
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

## 7. Model selection and test evaluation

* After every epoch the whole validation split is evaluated. The selected weights are those of
  the epoch with the highest validation macro-F1 (argmax decisions; recording level for CinC
  2017). No decision threshold is tuned.
* The test split is never loaded during training or selection. After selection, every fit is
  evaluated on its test split exactly once. All models of a dataset are evaluated on the
  identical test windows (checked by a SHA-256 of the test window list).

## 8. Metrics and statistics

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

## 9. Reproducibility and integrity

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

## 10. Differences from ECG_Report_v2

1. Each dataset is used with its native leads (two leads for MITDB, SVDB, AFDB and LTAFDB)
   instead of one lead.
2. One model per dataset for all five models; there is no shared multi-dataset model.
3. All models of a dataset are tested on identical windows (in v2 the pre-trained runs used
   a larger sample of test windows on LTAFDB and Icentia11k).
4. Decisions are the argmax class; no AF threshold is tuned on validation data.
5. CinC 2017 labels come from `REFERENCE-v3.csv`.
6. MITDB record 201 (same patient as test record 202) is not used for training.
7. AF windows that are less than half covered by any rhythm annotation are excluded.
8. Every model and dataset is trained with three seeds; results are reported as mean ± SD
   with subject-level bootstrap confidence intervals.
