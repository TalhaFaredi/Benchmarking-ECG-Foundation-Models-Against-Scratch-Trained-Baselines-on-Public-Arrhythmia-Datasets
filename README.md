# Benchmarking ECG Foundation Models Against Scratch-Trained Baselines on Public Arrhythmia Datasets

This repository accompanies a controlled comparison of five ECG classifiers on six public PhysioNet datasets. It contains the training and evaluation implementation, frozen data splits, selected model checkpoints, per-fit test predictions, statistical analyses, and paper-ready figures.

The study preserves each dataset's native lead count and uses the same 10-second ECG windows and held-out subjects across architectures. It also evaluates a shared multi-dataset model for each architecture.

## Study at a glance

| Experiment | Training design | Seeds | Completed fits |
|---|---|---|---:|
| Separate models | One architecture trained separately on each dataset | 42, 43, 44 | 90 |
| Shared models | One architecture trained jointly on all six datasets | 42, 43, 44 | 15 |

The repository also includes the 35 short pilot checkpoints and two original pretrained weights. Pilot results are used for implementation checks. All reported benchmark results come from the 105 completed full fits.

### Datasets and tasks

| Dataset | Task | Labels | Native leads | Train / validation / test subjects |
|---|---|---|---:|---|
| MIT-BIH Arrhythmia (MITDB) | Annotated beat | N / S / V | 2 | 17 / 4 / 22 |
| MIT-BIH Supraventricular (SVDB) | Annotated beat | N / S / V | 2 | 54 / 12 / 12 |
| MIT-BIH AF (AFDB) | AF rhythm | non-AF / AF | 2 | 17 / 3 / 3 |
| Long-Term AF (LTAFDB) | AF rhythm | non-AF / AF | 2 | 58 / 13 / 13 |
| Icentia11k (subset) | AF rhythm | non-AF / AF | 1 | 353 / 74 / 76 |
| PhysioNet/CinC 2017 | Recording rhythm | N / A / O / ~ | 1 | 5,968 / 1,280 / 1,280 |

N, S and V denote normal, supraventricular and ventricular AAMI beat groups. In CinC 2017, N / A / O / ~ denote normal, AF, other rhythm and noisy. CinC uses recording-level splits because patient IDs are unavailable. Icentia11k subject counts refer to the selected patients with eligible windows. See [dataset details](docs/DATA.md) and [exact window counts](results/tables/table1_datasets.md).

### Models

| Architecture | Initialization | Input rate | Approx. parameters |
|---|---|---:|---:|
| ResNet | Random | 250 Hz | 1.64 M |
| ResNet + Transformer | Random | 250 Hz | 0.98 M |
| CNN + BiGRU | Random | 250 Hz | 0.53 M |
| ECGFounder | Released single-lead weights | 500 Hz | 30.66 M |
| CLEF-Medium | Released single-lead weights | 500 Hz | 30.66 M |

The foundation models use the same Net1D backbone layout with their respective released weights. For a two-lead dataset, the initial one-lead convolution kernel is repeated across both leads and divided by two. During fine-tuning, each lead's kernel can adapt independently. The data processing, label rules, splits, loss, stopping and evaluation are specified in the [protocol](PROTOCOL.md).

## Results

The table reports unweighted means over the six datasets, with each dataset's score first averaged over three seeds. Macro-F1 is the primary comparison metric.

| Model | Separate macro-F1 | Shared macro-F1 | Separate accuracy | Shared accuracy |
|---|---:|---:|---:|---:|
| ResNet | 0.757 | 0.788 | 0.861 | 0.887 |
| ResNet + Transformer | 0.777 | 0.815 | 0.880 | 0.903 |
| CNN + BiGRU | 0.775 | 0.831 | 0.872 | 0.916 |
| **ECGFounder** | **0.824** | **0.863** | **0.918** | **0.934** |
| CLEF-Medium | 0.684 | 0.769 | 0.821 | 0.875 |

### Separate-model comparison

![Test macro-F1 by model and dataset](results/figures/figure_macro_f1.png)

[Detailed test results](results/tables/table3_test_results.md) · [95% confidence intervals](results/tables/table3b_confidence_intervals.md) · [per-class metrics](results/tables/table5b_per_class_all_models.md) · [pairwise comparisons](results/tables/table6_pairwise_comparisons.md)

### Shared-model comparison

![Shared versus separate model test performance](results_shared/figures/figure_shared_vs_separate.png)

[Shared test results](results_shared/tables/table_s1_shared_results.md) · [shared versus separate statistical comparisons](results_shared/tables/table_s3_shared_vs_separate.md)

ECGFounder has the highest mean macro-F1 on the three AF datasets in the separate experiment. The shared setup increases average macro-F1 for every architecture. Individual dataset differences vary, and the shared recipe also changes batch composition, training steps, and the epoch-selection criterion. Supraventricular beat classification remains a challenging task.

## Reviewer guide

| Need | Start here |
|---|---|
| Complete methods, results and limitations | [Full study report](FULL_REPORT.md) |
| Experimental settings and evaluation | [Methods protocol](PROTOCOL.md), [separate configuration](study/protocol.json), [shared configuration](shared/protocol.json) |
| Data sources, selection and label conventions | [Dataset guide](docs/DATA.md), [frozen splits](splits.json) |
| Understand or navigate the implementation | [Code guide](docs/CODE_GUIDE.md) |
| Locate or load a trained model | [Checkpoint guide](docs/WEIGHTS.md), [checkpoint inventory](checkpoint_manifest.csv) |
| Verify predictions or repeat the experiments | [Reproduction guide](docs/REPRODUCIBILITY.md) |
| Known limitations and documentation corrections | [Study notes](docs/STUDY_NOTES.md) |
| Original model code and checkpoint provenance | [Source manifest](study/vendor/SOURCES.json), [ECGFounder](pretrained/ecgfounder.json), [CLEF](pretrained/clef.json), [third-party notices](docs/THIRD_PARTY.md) |

## Repository layout

```text
study/                  Separate-model data, models, training, evaluation, reporting
  vendor/               Backbone implementations, upstream sources and licenses
shared/                 Shared-model architecture, training, evaluation, reporting
tests/                  Unit and integration tests
tools/                  Reviewer artifact verification
docs/                   Code, data, checkpoints and reproduction guides
pretrained/             Two original foundation-model weights (Git LFS)
cache/                  Window indexes, counts, exclusions and provenance hashes
runs/
  full/seed{42,43,44}/<dataset>/<model>/  90 selected checkpoints and fit outputs
  shared/seed{42,43,44}/<model>/         15 shared checkpoints and dataset outputs
  pilot/                30 short pilot checkpoints with training metadata
  shared_pilot/         5 shared pilot checkpoints with training metadata
results/                Separate-model report, tables, figures
results_shared/         Shared-model report, tables, figures
```

Raw signal downloads and the large preprocessed waveform arrays are regenerated from the public data sources. The published metadata and prediction arrays support independent metric checks without downloading the signals or running GPU training. The original experiment's file layout is preserved so the locked training code and checkpoint loaders continue to work.

## Quick start for reviewers

Clone the source and results without automatically downloading all model checkpoints using Git LFS. This example uses Bash; PowerShell instructions and selective weight downloads are in the [checkpoint guide](docs/WEIGHTS.md).

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/TalhaFaredi/Benchmarking-ECG-Foundation-Models-Against-Scratch-Trained-Baselines-on-Public-Arrhythmia-Datasets.git
cd Benchmarking-ECG-Foundation-Models-Against-Scratch-Trained-Baselines-on-Public-Arrhythmia-Datasets
python -m pip install numpy pandas scikit-learn
python -m tools.verify_artifacts
```

The verification command recomputes the final test metrics from the published probabilities, checks test-window identities and validates the locked source, metadata and checkpoint references. After downloading the checkpoints, run `python -m tools.verify_artifacts --weights` to verify their binary SHA-256 hashes as well.

For exact training, use the recorded Python, PyTorch/CUDA and dependency versions in [requirements-study.lock](requirements-study.lock). See the [reproduction guide](docs/REPRODUCIBILITY.md) before running the numbered Windows launchers.

## Scope and limitations

The study evaluates classification of annotated beats and fixed-duration rhythm windows, with recording-level aggregation for CinC. Several held-out cohorts are small (AFDB has three test patients), CinC lacks patient identifiers, and the Icentia11k sample is selected. Model size, input rate and fine-tuning settings also differ across model families. The comparison evaluates the complete systems and includes within-dataset held-out tests. See [limitations](FULL_REPORT.md#9-limitations) for the full discussion.

Upstream model notices and release metadata are retained in [study/vendor](study/vendor/) and [pretrained](pretrained/). Cite the originating datasets and upstream foundation-model releases when using these experiments.
