# Results: native-lead comparison of five ECG classifiers on six PhysioNet datasets

Generated 2026-12-21T00:45:07+00:00 by `python -m study.report` from `runs/full/`. **90 of 90 fits finished.**
Code fingerprint `92a343a4b0515cb3` (SHA-256 over the locked code files, see `runs/full/protocol_lock.json`). Hardware: NVIDIA RTX A6000, PyTorch 2.14.1+cu130, CUDA 13.0.

## 1. Datasets and windows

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

## 2. Models

| Model | Initial weights | Input rate | Parameters |
|---|---|---|---|
| ResNet | random | 250 Hz | 1,636,354 - 1,637,315 |
| ResNet + Transformer | random | 250 Hz | 980,610 - 982,147 |
| CNN + BiGRU | random | 250 Hz | 530,594 - 531,843 |
| ECGFounder | pre-trained (1-lead release) | 500 Hz | 30,656,050 - 30,658,579 |
| CLEF | pre-trained (1-lead release) | 500 Hz | 30,656,050 - 30,658,579 |

Parameter counts differ slightly between datasets (leads in the first layer, classes in the head); exact counts per dataset: `tables/table2_models.csv`.

## 3. Test results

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

| Model | Datasets | Accuracy | Macro-F1 | Balanced accuracy | Macro AUROC |
|---|---|---|---|---|---|
| ResNet | 6 of 6 | 0.861 | 0.757 | 0.789 | 0.937 |
| ResNet + Transformer | 6 of 6 | 0.880 | 0.777 | 0.800 | 0.947 |
| CNN + BiGRU | 6 of 6 | 0.872 | 0.775 | 0.811 | 0.938 |
| ECGFounder | 6 of 6 | 0.918 | 0.824 | 0.847 | 0.963 |
| CLEF | 6 of 6 | 0.821 | 0.684 | 0.728 | 0.871 |

Only comparable between models that cover the same datasets.

## 4. Per-class results

| Dataset | Model | Class | Test units | Precision | Recall | Specificity | F1 | AUROC |
|---|---|---|---|---|---|---|---|---|
| MITDB | CNN + BiGRU | N (normal) | 44,005 | 0.960 ± 0.003 | 0.968 ± 0.018 | 0.649 ± 0.028 | 0.964 ± 0.009 | 0.870 ± 0.007 |
|  |  | S (SVEB) | 1,831 | 0.205 ± 0.045 | 0.084 ± 0.035 | 0.986 ± 0.009 | 0.114 ± 0.034 | 0.652 ± 0.035 |
|  |  | V (VEB) | 3,203 | 0.802 ± 0.170 | 0.938 ± 0.031 | 0.981 ± 0.020 | 0.856 ± 0.097 | 0.993 ± 0.003 |
| SVDB | ResNet | N (normal) | 27,005 | 0.988 ± 0.001 | 0.898 ± 0.009 | 0.891 ± 0.012 | 0.941 ± 0.006 | 0.957 ± 0.004 |
|  |  | S (SVEB) | 1,486 | 0.299 ± 0.010 | 0.814 ± 0.043 | 0.900 ± 0.005 | 0.437 ± 0.015 | 0.935 ± 0.008 |
|  |  | V (VEB) | 1,255 | 0.812 ± 0.116 | 0.739 ± 0.023 | 0.992 ± 0.006 | 0.771 ± 0.047 | 0.974 ± 0.010 |
| AFDB | ECGFounder | Non-AF | 3,771 | 0.971 ± 0.002 | 0.990 ± 0.001 | 0.985 ± 0.001 | 0.980 ± 0.001 | 0.995 ± 0.001 |
|  |  | AF | 7,275 | 0.995 ± 0.001 | 0.985 ± 0.001 | 0.990 ± 0.001 | 0.990 ± 0.001 | 0.995 ± 0.001 |
| LTAFDB | ECGFounder | Non-AF | 62,068 | 0.946 ± 0.001 | 0.960 ± 0.003 | 0.925 ± 0.001 | 0.953 ± 0.002 | 0.966 ± 0.004 |
|  |  | AF | 45,577 | 0.945 ± 0.004 | 0.925 ± 0.001 | 0.960 ± 0.003 | 0.935 ± 0.002 | 0.966 ± 0.004 |
| Icentia11k | ECGFounder | Non-AF | 23,587 | 0.999 ± 0.000 | 0.999 ± 0.000 | 0.991 ± 0.002 | 0.999 ± 0.000 | 0.997 ± 0.000 |
|  |  | AF | 2,740 | 0.994 ± 0.001 | 0.991 ± 0.002 | 0.999 ± 0.000 | 0.992 ± 0.001 | 0.996 ± 0.000 |
| CinC 2017 | CNN + BiGRU | Normal | 759 | 0.862 ± 0.018 | 0.907 ± 0.036 | 0.786 ± 0.039 | 0.883 ± 0.008 | 0.929 ± 0.001 |
|  |  | AF | 118 | 0.817 ± 0.026 | 0.766 ± 0.043 | 0.983 ± 0.003 | 0.790 ± 0.022 | 0.979 ± 0.002 |
|  |  | Other rhythm | 361 | 0.759 ± 0.062 | 0.642 ± 0.054 | 0.917 ± 0.036 | 0.692 ± 0.006 | 0.884 ± 0.005 |
|  |  | Noisy | 42 | 0.561 ± 0.086 | 0.802 ± 0.060 | 0.978 ± 0.008 | 0.654 ± 0.037 | 0.985 ± 0.003 |

Precision = share of units given the class that truly belong to it; recall (sensitivity) = share of the class's units that were found; specificity = share of the other units not given the class. All models: `tables/table5b_per_class_all_models.md`.

## 5. Pairwise model comparisons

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

Difference of seed-mean test metrics (first model minus second) over the seeds both models have; 95% CI and two-sided p-value from the paired subject-level bootstrap, Holm-adjusted over the 10 pairs of a dataset and metric. Unadjusted p-values and accuracy differences: `tables/table6_pairwise_comparisons.csv`.

## 6. Training summary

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

## 7. Protocol (identical for every model; full settings in `study/protocol.json`)

* Seeds 42, 43, 44; every seed trains every model on every dataset.
* Input: 10 s windows, the dataset's native leads, band-pass 0.67-40.0 Hz (order 4, zero phase) at the native rate, polyphase resampling to 250 Hz (ResNet, ResNet + Transformer, CNN + BiGRU) or 500 Hz (ECGFounder, CLEF, their pre-training rate), z-score per lead and window.
* Optimizer AdamW (weight decay 0.0001), batch 256, learning rate 0.0003 for new weights and 1e-05 for pre-trained weights; pre-trained backbones frozen for the first 2 epochs; ReduceLROnPlateau (factor 0.5, patience 2) on validation macro-F1.
* At most max(30, ceil(6000 / training steps per epoch)) epochs (MITDB 42, SVDB 30, AFDB 30, LTAFDB 30, Icentia11k 30, CinC 2017 77), early stopping after 6 epochs without improvement (at least 5 epochs); the epoch with the best validation macro-F1 is kept.
* Class-weighted cross-entropy (w = clip(sqrt(N / (K n_c)), 0.5, 5.0)), gradient clipping 1.0, augmentation: gain U(0.9, 1.1) and Gaussian noise (SD 0.01); bfloat16 autocast; deterministic GPU kernels.
* Test split evaluated once per fit after selection; decision rule: argmax of the softmax probabilities, no threshold tuning.

## 8. Figures

![Test macro-F1](figures/figure_macro_f1.png)

![Test macro AUROC](figures/figure_macro_auroc.png)

## 9. Integrity checks (all passed)

* best.pt of all 90 fits matches the SHA-256 recorded at selection and at test time
* every model of a dataset was tested on identical test windows (same test_set_sha256)
* test probabilities match the SHA-256 recorded at evaluation time
* accuracy, macro-F1 and balanced accuracy recomputed from the saved probabilities match test_metrics.json

## Files

Every table exists as Markdown (`.md`), LaTeX (`.tex`, booktabs) and CSV with full precision (`.csv`). One row per fit: `tables/per_fit_results.csv`; confusion matrices: `tables/confusion_matrices.csv`; per-fit details (history, predictions, weights): `runs/full/seed<S>/<dataset>/<model>/`.

* `figures/figure_accuracy.pdf`
* `figures/figure_accuracy.png`
* `figures/figure_balanced_accuracy.pdf`
* `figures/figure_balanced_accuracy.png`
* `figures/figure_macro_auroc.pdf`
* `figures/figure_macro_auroc.png`
* `figures/figure_macro_f1.pdf`
* `figures/figure_macro_f1.png`
* `tables/confusion_matrices.csv`
* `tables/per_fit_results.csv`
* `tables/table1_datasets.csv`
* `tables/table1_datasets.md`
* `tables/table1_datasets.tex`
* `tables/table1b_class_counts.csv`
* `tables/table1b_class_counts.md`
* `tables/table1b_class_counts.tex`
* `tables/table2_models.csv`
* `tables/table2_models.md`
* `tables/table2_models.tex`
* `tables/table3_test_results.csv`
* `tables/table3_test_results.md`
* `tables/table3_test_results.tex`
* `tables/table3b_confidence_intervals.md`
* `tables/table3b_confidence_intervals.tex`
* `tables/table4_mean_over_datasets.csv`
* `tables/table4_mean_over_datasets.md`
* `tables/table4_mean_over_datasets.tex`
* `tables/table5_per_class_best_model.md`
* `tables/table5_per_class_best_model.tex`
* `tables/table5b_per_class_all_models.csv`
* `tables/table5b_per_class_all_models.md`
* `tables/table5b_per_class_all_models.tex`
* `tables/table6_pairwise_comparisons.csv`
* `tables/table6_pairwise_comparisons.md`
* `tables/table6_pairwise_comparisons.tex`
* `tables/table7_training.csv`
* `tables/table7_training.md`
* `tables/table7_training.tex`
