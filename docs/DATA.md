# Data sources and preparation

The datasets are publicly available from their originating PhysioNet projects.

| Dataset key | Source | Native sampling rate | Leads | Task |
|---|---|---:|---:|---|
| mitdb | [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) | 360 Hz | 2 | Beat labels N, S, V |
| svdb | [MIT-BIH Supraventricular Arrhythmia Database](https://physionet.org/content/svdb/1.0.0/) | 128 Hz | 2 | Beat labels N, S, V |
| afdb | [MIT-BIH Atrial Fibrillation Database](https://physionet.org/content/afdb/1.0.0/) | 250 Hz | 2 | AF / non-AF |
| ltafdb | [Long-Term AF Database](https://physionet.org/content/ltafdb/1.0.0/) | 128 Hz | 2 | AF / non-AF |
| icentia11k | [Icentia11k continuous ECG](https://physionet.org/content/icentia11k-continuous-ecg/1.0/) | 250 Hz | 1 | AF / non-AF |
| cinc2017 | [PhysioNet/CinC Challenge 2017](https://physionet.org/content/challenge-2017/1.0.0/) | 300 Hz | 1 | Normal / AF / other / noisy |

## Selection and labeling

- **MITDB.** Uses the inter-patient DS1/DS2 convention. Validation records are 209, 215, 223 and 230. Paced records 102, 104, 107 and 217 are excluded. Training record 201 is excluded because it belongs to the same patient as test record 202. Record 114 has MLII in its second channel and is reordered.
- **SVDB.** Both recorded channels are used. Beat targets are N, S and V. Fusion and unclassifiable/paced beats are excluded in both beat datasets. The 10-second window is centered on the annotated beat. Beats near the recording boundary without a full window are excluded.
- **AFDB and LTAFDB.** Non-overlapping 10-second windows. At least half the window must be covered by a known rhythm annotation. AF requires at least half the window to be labeled AFIB. LTAFDB training is capped at 2,000 windows per patient by a fixed class-stratified sampler. Validation and test use all eligible windows.
- **Icentia11k.** The frozen subset contains 510 selected patients (60 with AF, 450 without). Segment s00 is used for each patient. For an AF patient without an AF window in s00, the first later AF-containing segment is also included. Seven patients lack an eligible annotated window, leaving 503 represented in the cache. Unannotated gaps are excluded.
- **CinC 2017.** Uses the final relabeled `REFERENCE-v3.csv`. Each recording is divided into approximately evenly spaced 10-second crops covering the recording, with zero padding for short signals. Crop probabilities are averaged to obtain a recording prediction. The split is by recording.

The [frozen split file](../splits.json) records the original assignments. [study/datasets.py](../study/datasets.py) applies the documented MITDB correction and checks that split subjects are disjoint. [Generated dataset and class counts](../results/tables/table1_datasets.md) and [class counts](../results/tables/table1b_class_counts.md) describe the actual windows.

## Processing

1. Read every native channel in physical units through WFDB.
2. Apply a fourth-order zero-phase Butterworth band-pass at 0.67–40 Hz over the record.
3. Resample each 10-second window with a two-second guard to 250 Hz and 500 Hz, then remove the guard.
4. Z-score each usable lead. Flat leads (SD below 0.001 mV) and leads containing missing samples are zeroed. A window with no usable lead is excluded.
5. Store identical indexed windows as float16 waveform arrays at both rates.

The input shapes are (batch, leads, 2500) for scratch-trained networks and (batch, leads, 5000) for foundation models.

## Published metadata

Every dataset has a folder under [cache](../cache/) containing:

| Artifact | Meaning |
|---|---|
| windows.csv | Ordered row index, split, subject, record, window start/length, label and quality information |
| records.csv | Record details and hashes of source waveform/annotation files |
| excluded.csv | Exclusions and their reasons |
| manifest.json | Exact window counts, classes, shapes, preprocessing settings and file hashes |

The per-window metadata and predictions are sufficient to verify reported test metrics. Raw recordings and large waveform arrays are obtained and regenerated locally. See [reproduction](REPRODUCIBILITY.md).
