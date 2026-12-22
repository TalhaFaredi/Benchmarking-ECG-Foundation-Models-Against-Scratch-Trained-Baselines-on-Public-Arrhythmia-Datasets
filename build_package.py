"""Write FULL_REPORT.md and pack documentation, code and results into one zip file.

    .venv\\Scripts\\python.exe build_package.py

Read-only on the study: it uses the finished files in ``runs/full``, ``runs/shared``, ``results/`` and
``results_shared/``. All result tables in FULL_REPORT.md are copied from those files; none is typed by
hand.

Not packed because of their size: raw data (``datasets/``), window arrays (``cache/*/x*.npy``),
released weights (``pretrained/*``) and the 105 trained weight files (``best.pt``: 90 separate, 15
shared). The zip lists the SHA-256 of every trained weight file in ``results/tables/trained_weights.csv``.
"""
from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FULL = ROOT / "runs" / "full"
SHARED_RESULTS = ROOT / "results_shared"
SHARED_RUNS = ROOT / "runs" / "shared"
ZIP_PATH = ROOT / "ECG_study_package.zip"
TOP = "ECG_study_package"          # single top-level folder inside the zip

PROTOCOL = json.loads((ROOT / "study" / "protocol.json").read_text(encoding="utf-8"))
SHARED_PROTOCOL = json.loads((ROOT / "shared" / "protocol.json").read_text(encoding="utf-8"))
SEEDS = (42, 43, 44)
DATASET_NAMES = {"mitdb": "MITDB", "svdb": "SVDB", "afdb": "AFDB", "ltafdb": "LTAFDB",
                 "icentia11k": "Icentia11k", "cinc2017": "CinC 2017"}
MODEL_NAMES = {"resnet": "ResNet", "resnet_transformer": "ResNet + Transformer", "cnn_bigru": "CNN + BiGRU",
               "ecgfounder": "ECGFounder", "clef": "CLEF"}
LABEL_NAMES = {"~": "Noisy"}


# --------------------------------------------------------------------------- text helpers
def read(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def section(text: str, number: int) -> str:
    """Body of '## <number>. ...' (heading removed)."""
    found = re.search(rf"^## {number}\. [^\n]*\n(.*?)(?=^## |\Z)", text, flags=re.M | re.S)
    if not found:
        raise ValueError(f"section {number} not found")
    return found.group(1).strip()


def table(name: str) -> str:
    """A generated Markdown table without its bold caption line."""
    return re.sub(r"\A\*\*.*?\*\*\n+", "", read(RESULTS / "tables" / name)).strip()


def markdown(rows: list[list], header: list[str]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(v) for v in row) + " |" for row in rows])


# --------------------------------------------------------------------------- tables from the CSV files
def per_fit_table(fits: pd.DataFrame) -> str:
    rows = [[DATASET_NAMES[f.dataset], MODEL_NAMES[f.model], f.seed, f"{f.best_epoch} / {f.epochs_run}",
             f"{f.best_val_macro_f1:.3f}", f"{f.accuracy:.3f}", f"{f.macro_f1:.3f}", f"{f.balanced_accuracy:.3f}",
             f"{f.macro_auroc:.3f}", f"{f.macro_auprc:.3f}"]
            for d in DATASET_NAMES for m in MODEL_NAMES
            for f in fits[(fits.dataset == d) & (fits.model == m)].sort_values("seed").itertuples()]
    return markdown(rows, ["Dataset", "Model", "Seed", "Selected / run epochs", "Val. macro-F1", "Accuracy",
                           "Macro-F1", "Balanced acc.", "Macro AUROC", "Macro AUPRC"])


def confusion_tables(cells: pd.DataFrame) -> str:
    """Counts summed over the three seeds: rows = true class, columns = predicted class."""
    parts = []
    for d in DATASET_NAMES:
        labels = list(dict.fromkeys(cells[cells.dataset == d].true_label))
        shown = [LABEL_NAMES.get(x, x) for x in labels]
        rows = []
        for m in MODEL_NAMES:
            sums = cells[(cells.dataset == d) & (cells.model == m)].groupby(["true_label", "predicted_label"])["count"].sum()
            for i, true in enumerate(labels):
                counts = [int(sums.get((true, p), 0)) for p in labels]
                rows.append([MODEL_NAMES[m] if i == 0 else "", shown[i], *(f"{c:,}" for c in counts),
                             f"{counts[i] / sum(counts):.1%}"])
        parts.append(f"**{DATASET_NAMES[d]}**\n\n" + markdown(
            rows, ["Model", "True class", *(f"Predicted {x}" for x in shown), "Correct"]))
    return "\n\n".join(parts)


def validation_test_table(fits: pd.DataFrame) -> str:
    means = fits.groupby(["dataset", "model"])[["best_val_macro_f1", "macro_f1"]].mean()
    rows = [[DATASET_NAMES[d], *(f"{means.loc[(d, m), 'best_val_macro_f1']:.3f} → {means.loc[(d, m), 'macro_f1']:.3f}"
                                 for m in MODEL_NAMES)] for d in DATASET_NAMES]
    return markdown(rows, ["Dataset", *MODEL_NAMES.values()])


def main_table(fits: pd.DataFrame, column: str) -> str:
    grouped = fits.groupby(["dataset", "model"])[column].agg(["mean", "std"])
    rows = []
    for d in DATASET_NAMES:
        best = max(round(grouped.loc[(d, m), "mean"], 3) for m in MODEL_NAMES)
        cells = []
        for m in MODEL_NAMES:
            mean, sd = grouped.loc[(d, m)]
            text = f"{mean:.3f} ± {sd:.3f}"
            cells.append(f"**{text}**" if round(mean, 3) == best else text)
        rows.append([DATASET_NAMES[d], *cells])
    return markdown(rows, ["Dataset", *MODEL_NAMES.values()])


def weights_frame() -> pd.DataFrame:
    """Every trained weight file: 90 separate fits, then 15 shared fits."""
    rows = []
    for kind, pattern, base in (("separate", "seed*/*/*/selected.json", FULL),
                                ("shared", "seed*/*/selected.json", SHARED_RUNS)):
        for path in sorted(base.glob(pattern)):
            weights = path.with_name("best.pt")
            rows.append(dict(kind=kind, weights=weights.relative_to(ROOT).as_posix(), bytes=weights.stat().st_size,
                             sha256=json.loads(read(path))["best_sha256"]))
    return pd.DataFrame(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------------- shared models
def shared_checks() -> list[tuple[str, bool]]:
    """Checks of the 15 shared fits; every one must pass before the report is written."""
    full_lock = json.loads(read(FULL / "protocol_lock.json"))
    lock = json.loads(read(SHARED_RUNS / "protocol_lock.json"))
    study_files = {k: v for k, v in lock["code"].items() if not k.startswith("shared/")}
    shared_files = {k: v for k, v in lock["code"].items() if k.startswith("shared/")}
    selected = {(s, m): json.loads(read(SHARED_RUNS / f"seed{s}" / m / "selected.json"))
                for s in SEEDS for m in MODEL_NAMES}
    same_test, same_hash, files_ok = True, True, True
    for (s, m), sel in selected.items():
        weights = SHARED_RUNS / f"seed{s}" / m / "best.pt"
        files_ok &= weights.is_file() and sha256(weights) == sel["best_sha256"]
        for d in DATASET_NAMES:
            shared = json.loads(read(SHARED_RUNS / f"seed{s}" / m / d / "test_metrics.json"))
            separate = json.loads(read(FULL / f"seed{s}" / d / m / "test_metrics.json"))
            same_test &= shared["test_set_sha256"] == separate["test_set_sha256"]
            same_test &= shared["test_units"] == separate["test_units"]
            same_hash &= shared["best_sha256"] == sel["best_sha256"]
    return [
        ("All 15 shared fits (5 models × 3 seeds) finished, each tested on all 6 datasets", len(selected) == 15),
        ("Every shared weight file `best.pt` matches the SHA-256 recorded when it was selected", files_ok),
        ("Each test set was scored with the weights of the selected epoch", same_hash),
        ("The 90 shared test sets are identical to those of the separate models (same SHA-256 of "
         "the test windows and same number of test units)", same_test),
        ("The study code, splits and data used by the shared run are identical to those of the separate "
         "run (same SHA-256 in both protocol locks)",
         all(full_lock["code"].get(k) == v for k, v in study_files.items())
         and lock["data"] == {k: v for k, v in full_lock["data"].items() if k in lock["data"]}),
        ("The shared code has not changed since the shared run started",
         all(sha256(ROOT / k) == v for k, v in shared_files.items())),
    ]


def shared_per_fit_table() -> str:
    fits = pd.read_csv(SHARED_RESULTS / "tables" / "per_fit_results.csv")
    fits = fits[fits.kind == "shared"]
    rows = [[DATASET_NAMES[f.dataset], MODEL_NAMES[f.model], f.seed, f"{f.accuracy:.3f}", f"{f.macro_f1:.3f}",
             f"{f.balanced_accuracy:.3f}", f"{f.macro_auroc:.3f}", f"{f.macro_auprc:.3f}"]
            for d in DATASET_NAMES for m in MODEL_NAMES
            for f in fits[(fits.dataset == d) & (fits.model == m)].sort_values("seed").itertuples()]
    if len(rows) != 90:
        raise ValueError(f"expected 90 shared test results (15 fits × 6 datasets), found {len(rows)}")
    return markdown(rows, ["Dataset", "Model", "Seed", "Accuracy", "Macro-F1", "Balanced acc.", "Macro AUROC",
                           "Macro AUPRC"])


def shared_section() -> str:
    text = read(SHARED_RESULTS / "RESULTS_SHARED.md")
    text = text.replace("](figures/", "](results_shared/figures/").replace("`tables/", "`results_shared/tables/")
    checks = "\n".join(f"* {'PASSED' if ok else 'FAILED'}: {name}" for name, ok in shared_checks())
    if "FAILED" in checks:
        raise SystemExit("a shared-model check failed:\n" + checks)
    lock = json.loads(read(SHARED_RUNS / "protocol_lock.json"))
    return f"""## 8. Shared models: one model for all six datasets

Sections 2 to 7 describe separate models: one classifier per dataset, model and seed. This section
reports a second experiment with the same five architectures: **one shared model per architecture and
seed, trained on all six datasets at once** (5 models × 3 seeds = 15 fits). It answers whether one set of
weights can serve all six datasets, and how its test scores compare with those of the separate models on
exactly the same test windows. The shared run started on {lock["created_utc"][:10]} after its own pilot
(`runs/shared_pilot/PASSED.json`) and was locked in the same way as the separate run.

### 8.1 Design

{section(text, 6)}

The settings are in `shared/protocol.json` (Appendix A).

### 8.2 Test results of the shared models, mean ± SD over seeds

{section(text, 1)}

### 8.3 Mean over the six datasets: shared and separate

{section(text, 2)}

Unweighted mean over datasets with different tasks and difficulty; a descriptive summary only.

### 8.4 Shared compared with separate, per dataset

{section(text, 3)}

### 8.5 Per-class results of the shared models

{section(text, 4)}

### 8.6 Training of the shared models

{section(text, 5)}

Minutes = training plus validation time of one fit; two fits ran on the GPU at the same time.

### 8.7 Every shared fit

{shared_per_fit_table()}

Full precision: `results_shared/tables/per_fit_results.csv`. Predictions and probabilities of every test
unit: `runs/shared/seed<S>/<model>/<dataset>/`.

### 8.8 Integrity of the shared run

Checked by `build_package.py` when this report was written:

{checks}"""


# --------------------------------------------------------------------------- FULL_REPORT.md
def full_report(fits: pd.DataFrame, cells: pd.DataFrame) -> str:
    results, protocol = read(RESULTS / "RESULTS.md"), read(ROOT / "PROTOCOL.md")
    # Section numbers of PROTOCOL.md and RESULTS.md -> section numbers of this report.
    protocol = protocol.replace("(rule in\n  section 3)", "(rule in\n  section 2.3)")
    protocol = protocol.replace("in `results/RESULTS.md`, section 1)", "in section 2.1)")
    results = results.replace("](figures/", "](results/figures/").replace("`tables/", "`results/tables/")
    test_tables = section(results, 3).split("\n\n")     # [results, note, intervals, note, mean, note]
    if len(test_tables) != 6:
        raise ValueError("unexpected layout of RESULTS.md section 3")
    settings = json.dumps(PROTOCOL, indent=2, ensure_ascii=False)
    lock = json.loads(read(FULL / "protocol_lock.json"))
    code_hashes = markdown([[f"`{k}`", f"`{v}`"] for k, v in lock["code"].items()], ["File", "SHA-256"])
    shared_lock = json.loads(read(SHARED_RUNS / "protocol_lock.json"))
    shared_hashes = markdown([[f"`{k}`", f"`{v}`"] for k, v in shared_lock["code"].items() if k.startswith("shared/")],
                             ["File", "SHA-256"])
    shared_settings = json.dumps(SHARED_PROTOCOL, indent=2, ensure_ascii=False)
    shared = shared_section()
    # One row per fit and dataset, 3 seeds × 6 datasets for every model: the plain mean is the mean over datasets.
    means = pd.read_csv(SHARED_RESULTS / "tables" / "per_fit_results.csv").groupby(["kind", "model"])["macro_f1"].mean()
    shared_mean_table = markdown(
        [[MODEL_NAMES[m], f"{means.loc[('separate', m)]:.3f}", f"{means.loc[('shared', m)]:.3f}",
          f"{means.loc[('shared', m)] - means.loc[('separate', m)]:+.3f}"] for m in MODEL_NAMES],
        ["Model", "Separate models", "Shared model", "Difference"])

    return f"""# Five ECG classifiers on six PhysioNet datasets, each on its native leads: full report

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

{main_table(fits, "macro_f1")}

**Test accuracy** (mean ± SD over 3 seeds):

{main_table(fits, "accuracy")}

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

{shared_mean_table}

* Every architecture has a higher mean with shared training, and ECGFounder remains the best model.
* In the per-dataset comparison (section 8.4; AFDB not tested), 9 of the 25 macro-F1 differences are
  significantly in favour of the shared model and 1 (ResNet on SVDB, −0.031) is significantly in favour of
  the separate models; the other 15 are not significant.
* The F1 of the shared ECGFounder for supraventricular beats on MITDB is 0.444 (separate: 0.160).
* Shared and separate training differ in more than the sharing (batch composition, number of steps,
  one selected epoch for all datasets), so the difference is the effect of the whole shared setup.

## 2. Data

### 2.1 Datasets, windows and class counts

{section(results, 1)}

### 2.2 Subject-level splits

{section(protocol, 2).split("Subject = patient, except", 1)[1].join(["Subject = patient, except", ""])}

### 2.3 Windows and labels

{section(protocol, 3)}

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

{section(protocol, 4)}

**Why these steps.** The high-pass edge removes baseline wander and the low-pass edge removes mains
interference and most muscle noise. Zero-phase filtering does not shift the waves in time. Filtering
the whole record and cutting windows with a guard keeps filter edge effects out of the windows.
Z-scoring removes differences in gain between recorders; absolute amplitude is lost as a consequence.
No step uses statistics of the training, validation or test split, so preprocessing cannot leak
information between them.

## 4. Models

{section(protocol, 5)}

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

{section(protocol, 6)}

{section(protocol, 7)}

## 6. Evaluation and statistics

{section(protocol, 8)}

## 7. Results

### 7.1 Test results, mean ± SD over seeds

{test_tables[0]}

{test_tables[1]}

![Test macro-F1](results/figures/figure_macro_f1.png)

![Test macro AUROC](results/figures/figure_macro_auroc.png)

### 7.2 95% confidence intervals

{test_tables[2]}

{test_tables[3].strip()}

### 7.3 Mean over the six datasets

{test_tables[4]}

Unweighted mean over datasets with different tasks and difficulty; a descriptive summary only.

### 7.4 Per-class results of every model

{table("table5b_per_class_all_models.md")}

Precision = share of units given the class that truly belong to it. Recall (sensitivity) = share of the
class's units that were found. Specificity = share of the other units not given the class.

### 7.5 Confusion matrices

Counts are summed over the three seeds, so every test unit is counted three times. Counts per seed:
`results/tables/confusion_matrices.csv`.

{confusion_tables(cells)}

### 7.6 Pairwise model comparisons

{section(results, 5)}

### 7.7 Training summary

{section(results, 6)}

### 7.8 Validation compared with test

Mean macro-F1 over seeds, validation (selected epoch) → test:

{validation_test_table(fits)}

Large drops, above all on AFDB, show how much a score depends on which few patients are in a split.

### 7.9 Every fit

{per_fit_table(fits)}

Full precision: `results/tables/per_fit_results.csv`.

{shared}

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
   end and can be rebuilt with `.venv\\Scripts\\python.exe -m shared.report`. The tests of both
   experiments run with `tests\\run_all.py`.

### 11.1 Integrity

{section(protocol, 9)}

Checks passed when the tables were built:

{section(results, 9)}

## Appendix A: all settings

`study/protocol.json`:

```json
{settings}
```

`shared/protocol.json` (shared models, section 8):

```json
{shared_settings}
```

## Appendix B: hashes of the locked code

Recorded in `runs/full/protocol_lock.json` when the full run started
({lock["created_utc"]}).

{code_hashes}

Shared models: recorded in `runs/shared/protocol_lock.json` when the shared run started
({shared_lock["created_utc"]}). That lock also holds every file above with the same SHA-256 (checked in
section 8.8), plus:

{shared_hashes}
"""


# --------------------------------------------------------------------------- zip file
def package_files() -> list[Path]:
    """Everything that goes into the zip, as paths under ROOT."""
    files = [ROOT / name for name in (
        "FULL_REPORT.md", "README.md", "PROTOCOL.md", "DATASETS.md", "requirements-study.lock", "splits.json",
        "download_datasets.py", "extract_ltafdb.py", "build_package.py")]
    files += ROOT.glob("[1-8]_*.cmd")
    for folder in ("study", "tests", "results", "shared", "results_shared"):
        files += [p for p in (ROOT / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    files += [p for p in (ROOT / "cache").rglob("*") if p.is_file() and p.suffix in (".json", ".csv")]
    files += (ROOT / "pretrained").glob("*.json")
    files += (ROOT / "logs").glob("*.log")
    files += [FULL / "protocol_lock.json"]
    for folder in ("logs", "events"):
        files += [p for p in (FULL / folder).rglob("*") if p.is_file()]
    files += [p for p in FULL.glob("seed*/*/*/*") if p.is_file() and p.suffix != ".pt"]
    pilot = ROOT / "runs" / "pilot"
    files += [pilot / name for name in ("PASSED.json", "benchmark.json", "environment.json")]
    # Shared models: lock, logs, every fit's files except the weights, and the shared pilot's result.
    files += [SHARED_RUNS / "protocol_lock.json", ROOT / "runs" / "shared_pilot" / "PASSED.json"]
    for folder in ("logs", "events"):
        files += [p for p in (SHARED_RUNS / folder).rglob("*") if p.is_file()]
    files += [p for p in SHARED_RUNS.glob("seed*/*/*") if p.is_file() and p.suffix != ".pt"]
    files += [p for p in SHARED_RUNS.glob("seed*/*/*/*") if p.is_file()]
    missing = [p for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    return sorted(set(files))


def main() -> None:
    fits = pd.read_csv(RESULTS / "tables" / "per_fit_results.csv")
    cells = pd.read_csv(RESULTS / "tables" / "confusion_matrices.csv")
    weights = weights_frame()
    if len(fits) != 90 or len(weights) != 105:
        raise SystemExit(f"expected 90 separate and 15 shared fits, found {len(fits)} separate results and "
                         f"{len(weights)} weight files")
    weights.to_csv(RESULTS / "tables" / "trained_weights.csv", index=False)
    (ROOT / "FULL_REPORT.md").write_text(full_report(fits, cells), encoding="utf-8", newline="\n")

    files = package_files()
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, f"{TOP}/{path.relative_to(ROOT).as_posix()}")
    print(f"{ZIP_PATH}: {len(files)} files, {ZIP_PATH.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
