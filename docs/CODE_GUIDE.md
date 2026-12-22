# Code guide

## Follow the experiment

```mermaid
flowchart TD
    A[PhysioNet records and annotations] --> B[study/datasets.py]
    S[splits.json and study/protocol.json] --> B
    B --> C[study/prepare.py and signals.py]
    C --> D[10-second windows at 250 and 500 Hz]
    D --> E[study/training.py]
    D --> F[shared/training.py]
    E --> G[90 selected separate checkpoints]
    F --> H[15 selected shared checkpoints]
    G --> I[study/evaluate.py]
    H --> J[shared/evaluate.py]
    I --> K[Saved probabilities and metrics]
    J --> K
    K --> L[study/report.py and shared/report.py]
    L --> M[Tables, figures and FULL_REPORT.md]
```

### Separate experiment

| Module | Entry points and responsibility |
|---|---|
| [study/protocol.json](../study/protocol.json) | Seeds, datasets, class maps, 10-second windows, rates, optimizer, stopping rule, bootstrap settings |
| [study/common.py](../study/common.py) | Project paths, stable seeds, atomic JSON writes, protocol and code fingerprints |
| [study/datasets.py](../study/datasets.py) | `load_splits`, `index_unit`, beat and rhythm annotation parsing, CinC crop starts, training cap |
| [study/signals.py](../study/signals.py) | `read_record`, zero-phase band-pass, guarded resampling, normalization and invalid-lead detection |
| [study/prepare.py](../study/prepare.py) | `prepare_dataset`, `verify_cache`, window arrays and metadata |
| [study/models.py](../study/models.py) | `build_model`, shared readout across architectures, pretrained initialization, `load_trained_model` |
| [study/training.py](../study/training.py) | `GpuSplit`, `train_epoch`, `fit`, optimizer, augmentation, selection and resume |
| [study/evaluate.py](../study/evaluate.py) | `evaluate_fit`, test probabilities and test-window fingerprint |
| [study/metrics.py](../study/metrics.py) | `scored_units`, `summarize`, subject bootstrap and paired comparisons |
| [study/run.py](../study/run.py) | Pilot checks, protocol lock, two parallel GPU workers, full experiment |
| [study/report.py](../study/report.py) | Integrity checks, tables, paired bootstrap and figures |
| [study/monitor.py](../study/monitor.py) | Read-only run progress |

Backbone definitions live in [study/vendor](../study/vendor/). The source manifest records their origins and adaptation hashes.

The beat classifiers concatenate a feature average near the central annotated beat (±0.2 s) with the last-sequence temporal mean. AF and CinC classifiers use the temporal mean. Each task has a linear output layer. All five architectures implement this readout convention.

### Shared experiment

The shared experiment reuses the same windows, splits, labels and signal processing.

```mermaid
flowchart LR
    A[One-lead ECG] --> C[One-lead first convolution]
    B[Two-lead ECG] --> D[Two-lead first convolution]
    C --> E[Shared remaining backbone]
    D --> E
    E --> F[Beat head: MITDB, SVDB]
    E --> G[AF head: AFDB, LTAFDB, Icentia11k]
    E --> H[CinC head: N, A, O, noisy]
```

| Module | Responsibility |
|---|---|
| [shared/protocol.json](../shared/protocol.json) | Shared-specific inputs, sampling, loss, epoch and validation rules |
| [shared/common.py](../shared/common.py) | Shared jobs, paths and code lock |
| [shared/models.py](../shared/models.py) | `SharedClassifier`, separate first convolutions by lead count, shared backbone and task heads |
| [shared/training.py](../shared/training.py) | `epoch_rows`, equal per-dataset batches, mean of six class-weighted losses, validation and selection |
| [shared/evaluate.py](../shared/evaluate.py) | Evaluation of one selected shared checkpoint on all six test datasets |
| [shared/run.py](../shared/run.py) | Shared pilot, protocol lock, worker management and full run |
| [shared/report.py](../shared/report.py) | Shared-model metrics and paired comparison against separate models |
| [shared/monitor.py](../shared/monitor.py) | Read-only shared training progress |

Every shared training step samples 64 windows from each dataset. An epoch consists of 1,000 such steps. The average of the six validation macro-F1 scores selects one set of weights for the six datasets.

## Ancillary entry points

- [download_datasets.py](../download_datasets.py) obtains the six datasets using public data sources and frozen patient selections.
- [extract_ltafdb.py](../extract_ltafdb.py) extracts the optional locally obtained LTAFDB archive.
- [tests/run_all.py](../tests/run_all.py) runs the separate and shared unit and integration tests.
- [build_package.py](../build_package.py) generates the comprehensive report and the original lightweight supplementary ZIP.
- [tools/verify_artifacts.py](../tools/verify_artifacts.py) verifies the public artifacts on CPU without GPU training or raw waveforms.

The numbered Windows command files wrap the original entry points. The locked training files preserve their original bytes, including comments and source provenance, so their SHA-256 values match the completed experiments.

## Follow an individual result

For example, the final separate ECGFounder model on MITDB at seed 42 has its configuration, epoch history, selected checkpoint and test outputs under [runs/full/seed42/mitdb/ecgfounder](../runs/full/seed42/mitdb/ecgfounder/).

The equivalent jointly trained checkpoint and its MITDB evaluation live under [runs/shared/seed42/ecgfounder](../runs/shared/seed42/ecgfounder/). See the [checkpoint guide](WEIGHTS.md) for the exact file conventions.
