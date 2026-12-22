"""Paper tables, figures and RESULTS.md from the finished fits (reads runs/, never changes them).

    .venv\\Scripts\\python.exe -m study.report                 # the full study  -> results/
    .venv\\Scripts\\python.exe -m study.report --stage pilot   # pilot (a check of this script only) -> runs/pilot/report/

Works on partial results while the study is running: every number states how
many seeds it is based on, and missing fits are listed.

Statistics (all on the test split, which no training or selection step has seen)
--------------------------------------------------------------------------------
* Point estimate of a model on a dataset: mean over seeds of the test metric.
  "±" is the standard deviation over seeds (training randomness).
* 95% CI: percentile interval of the seed-mean metric over 2000 bootstrap
  replicates that resample test subjects (patients; recordings for CinC 2017)
  with replacement (test-sampling uncertainty). Every model and seed is
  evaluated on the same replicates (paired bootstrap).
* Model comparison: difference of seed-mean metrics on the same replicates ->
  95% CI and a two-sided bootstrap p-value; Holm adjustment over the 10 model
  pairs of a dataset and metric.
* Datasets with fewer than 10 test subjects get no CI and no p-value (AFDB has
  3 test patients: a bootstrap over 3 clusters does not estimate uncertainty).
* Replicates in which a class has no test unit are left out of the intervals
  (macro metrics are undefined there); their number is reported.

Integrity checks before anything is reported (any failure stops the report):
weights, probabilities and test windows are verified against the SHA-256
recorded at evaluation time, every model of a dataset must have been tested on
the identical windows, and every metric is recomputed from the saved
probabilities.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (CACHE_DIR, PROTOCOL, RESULTS_DIR, RUNS_DIR, TASK_OF_DATASET, labels_of, max_epochs_for,
                     read_json, sha256_bytes, sha256_file, utc_now, write_json, write_text)
from .evaluate import test_set_fingerprint
from .metrics import (bootstrap_confusion_metrics, bootstrap_counts, bootstrap_macro_auroc, paired_p_value,
                      per_class_f1, percentile_interval, scored_units, subject_confusions, summarize)
from .models import DISPLAY_NAMES, is_pretrained
from .training import load_windows, pilot_subset

MIN_TEST_SUBJECTS_FOR_INTERVALS = 10
MODELS = list(PROTOCOL["models"])
DATASETS = list(PROTOCOL["datasets"])
DATASET_NAMES = {"mitdb": "MITDB", "svdb": "SVDB", "afdb": "AFDB", "ltafdb": "LTAFDB",
                 "icentia11k": "Icentia11k", "cinc2017": "CinC 2017"}
LABEL_NAMES = {
    "beat": {"N": "N (normal)", "S": "S (SVEB)", "V": "V (VEB)"},
    "af": {"non-AF": "Non-AF", "AF": "AF"},
    "cinc": {"N": "Normal", "A": "AF", "O": "Other rhythm", "~": "Noisy"},
}
METRICS = {
    "accuracy": "Accuracy",
    "macro_f1": "Macro-F1",
    "balanced_accuracy": "Balanced accuracy",
    "macro_auroc": "Macro AUROC",
    "macro_auprc": "Macro AUPRC",
    "cinc_f1_nao": "CinC F1 (N, A, O)",
}
BOOTSTRAPPED = ("accuracy", "macro_f1", "balanced_accuracy", "macro_auroc", "cinc_f1_nao")
COMPARED = ("macro_f1", "macro_auroc", "accuracy")
# Categorical slots 1-5 of the validated reference palette (dataviz skill), one per model, fixed order.
MODEL_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, SECONDARY_INK, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# =========================================================================== loading and checking
@dataclass
class Fit:
    seed: int
    dataset: str
    model: str
    folder: Path
    config: dict
    selected: dict
    history: list
    metrics: dict


@dataclass
class DatasetResult:
    dataset: str
    labels: list[str]
    test_windows: int
    test_units: int
    test_subjects: int
    intervals: bool
    absent_classes: list = field(default_factory=list)       # classes with no test unit at all
    replicates_without_a_class: int = 0
    replicates: dict = field(default_factory=dict)          # (model, seed) -> {metric: (R,) array}


def stage_seeds(stage: str) -> list[int]:
    return [PROTOCOL["pilot"]["seed"]] if stage == "pilot" else list(PROTOCOL["seeds"])


def collect_fits(stage: str) -> tuple[list[Fit], list[str], list[str]]:
    """Finished fits, keys of missing fits, and integrity checks passed."""
    stage_dir = RUNS_DIR / stage
    fits, missing, checks = [], [], []
    for seed in stage_seeds(stage):
        for dataset in DATASETS:
            for model in MODELS:
                folder = stage_dir / f"seed{seed}" / dataset / model
                if not (folder / "test_metrics.json").exists():
                    missing.append(f"seed{seed}_{dataset}_{model}")
                    continue
                fit = Fit(seed, dataset, model, folder, read_json(folder / "config.json"),
                          read_json(folder / "selected.json"), read_json(folder / "history.json"),
                          read_json(folder / "test_metrics.json"))
                weights = sha256_file(folder / "best.pt")
                if weights != fit.selected["best_sha256"] or weights != fit.metrics["best_sha256"]:
                    raise RuntimeError(f"{folder / 'best.pt'} is not the file that was selected and tested")
                fits.append(fit)
    if fits:
        checks.append(f"best.pt of all {len(fits)} fits matches the SHA-256 recorded at selection and at test time")
    return fits, missing, checks


def test_meta(dataset: str, pilot: bool) -> pd.DataFrame:
    """The test windows in evaluation order (same selection as training.GpuSplit)."""
    frame = load_windows(dataset)
    rows = frame[frame.split == "test"]
    limit = PROTOCOL["pilot"]["max_eval_windows"]
    if pilot and len(rows) > limit:
        rows = pilot_subset(rows, limit)
    return rows.reset_index(drop=True)


def analyse_dataset(dataset: str, fits: list[Fit], pilot: bool) -> DatasetResult:
    """Verify every fit of one dataset and compute its bootstrap replicates."""
    meta = test_meta(dataset, pilot)
    fingerprint = test_set_fingerprint(meta)
    labels = labels_of(dataset)
    k = len(labels)
    result = None
    for fit in fits:
        if fit.metrics["test_set_sha256"] != fingerprint:
            raise RuntimeError(f"{fit.folder}: tested on other windows than the current test split")
        probabilities_file = fit.folder / "test_probabilities.npy"
        if sha256_file(probabilities_file) != fit.metrics["probabilities_sha256"]:
            raise RuntimeError(f"{probabilities_file} changed after evaluation")
        units, probabilities = scored_units(meta, np.load(probabilities_file), dataset)
        if result is None:
            codes, subjects = pd.factorize(units.subject, sort=True)
            y = units.label.to_numpy().astype(int)
            counts = bootstrap_counts(len(subjects))
            absent = [labels[c] for c in range(k) if not (y == c).any()]
            result = DatasetResult(dataset, labels, len(meta), len(units), len(subjects),
                                   len(subjects) >= MIN_TEST_SUBJECTS_FOR_INTERVALS and not absent, absent)
        recomputed = summarize(y, probabilities, labels)
        for metric in ("accuracy", "macro_f1", "balanced_accuracy"):
            if abs(recomputed[metric] - fit.metrics[metric]) > 1e-9:
                raise RuntimeError(f"{fit.folder}: {metric} does not match the saved probabilities")
        if not result.intervals:
            continue
        confusions = subject_confusions(codes, y, probabilities.argmax(1), k, len(subjects))
        boot = bootstrap_confusion_metrics(confusions, counts)
        missing_class = boot.pop("missing_class")
        boot["macro_auroc"] = bootstrap_macro_auroc(codes, y, probabilities, counts)
        if dataset == "cinc2017":
            pooled = (counts @ confusions.reshape(len(subjects), k * k)).reshape(-1, k, k)
            boot["cinc_f1_nao"] = per_class_f1(pooled)[:, :3].mean(axis=1)
        result.replicates[(fit.model, fit.seed)] = {m: np.where(missing_class, np.nan, v) for m, v in boot.items()}
        result.replicates_without_a_class = int(missing_class.sum())
    return result


# =========================================================================== statistics
def mean_sd(values: list[float]) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else math.nan


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (same order as the input)."""
    order = np.argsort(p_values)
    adjusted, running = np.empty(len(p_values)), 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def group(fits: list[Fit], dataset: str, model: str) -> list[Fit]:
    return sorted((f for f in fits if f.dataset == dataset and f.model == model), key=lambda f: f.seed)


def summary_frame(fits: list[Fit], results: dict[str, DatasetResult]) -> pd.DataFrame:
    """One row per dataset x model: mean, SD over seeds, per-seed values and 95% CI of every metric."""
    rows = []
    for dataset in DATASETS:
        for model in MODELS:
            members = group(fits, dataset, model)
            if not members:
                continue
            r = results[dataset]
            row = dict(dataset=dataset, model=model, n_seeds=len(members), seeds=" ".join(str(f.seed) for f in members),
                       test_subjects=r.test_subjects, test_units=r.test_units, test_windows=r.test_windows)
            for metric in METRICS:
                values = [f.metrics.get(metric) for f in members]
                if any(v is None for v in values):
                    continue
                row[f"{metric}_mean"], row[f"{metric}_sd"] = mean_sd(values)
                row[f"{metric}_per_seed"] = " ".join(f"{v:.6f}" for v in values)
                if metric in BOOTSTRAPPED and r.intervals:
                    seed_mean = np.mean([r.replicates[(model, f.seed)][metric] for f in members], axis=0)
                    row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = percentile_interval(seed_mean)
            rows.append(row)
    return pd.DataFrame(rows)


def comparison_frame(fits: list[Fit], results: dict[str, DatasetResult]) -> pd.DataFrame:
    """Every model pair on every dataset: difference (A - B) of seed-mean metrics, CI, p, Holm p."""
    rows = []
    for dataset in DATASETS:
        r = results.get(dataset)
        if r is None:
            continue
        for metric in COMPARED:
            block = []
            for a, b in combinations(MODELS, 2):
                fa, fb = group(fits, dataset, a), group(fits, dataset, b)
                seeds = sorted({f.seed for f in fa} & {f.seed for f in fb})
                if not seeds:
                    continue
                va = [f.metrics[metric] for f in fa if f.seed in seeds]
                vb = [f.metrics[metric] for f in fb if f.seed in seeds]
                if None in va or None in vb:
                    continue
                row = dict(dataset=dataset, metric=metric, model_a=a, model_b=b, seeds=" ".join(map(str, seeds)),
                           mean_a=float(np.mean(va)), mean_b=float(np.mean(vb)),
                           difference=float(np.mean(va) - np.mean(vb)),
                           ci_low=math.nan, ci_high=math.nan, p_value=math.nan, p_holm=math.nan)
                if r.intervals:
                    d = (np.mean([r.replicates[(a, s)][metric] for s in seeds], axis=0)
                         - np.mean([r.replicates[(b, s)][metric] for s in seeds], axis=0))
                    row["ci_low"], row["ci_high"] = percentile_interval(d)
                    row["p_value"] = paired_p_value(d)
                block.append(row)
            tested = [row for row in block if not math.isnan(row["p_value"])]
            for row, adjusted in zip(tested, holm([row["p_value"] for row in tested]) if tested else []):
                row["p_holm"] = adjusted
            rows += block
    return pd.DataFrame(rows)


def per_class_frame(fits: list[Fit]) -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        for model in MODELS:
            members = group(fits, dataset, model)
            if not members:
                continue
            for c, label in enumerate(labels_of(dataset)):
                row = dict(dataset=dataset, model=model, label=label, n_seeds=len(members),
                           support=members[0].metrics["per_class"][c]["support"])
                for key in ("precision", "recall", "specificity", "f1", "auroc", "auprc"):
                    values = [f.metrics["per_class"][c][key] for f in members]
                    if None not in values:
                        row[f"{key}_mean"], row[f"{key}_sd"] = mean_sd(values)
                rows.append(row)
    return pd.DataFrame(rows)


def training_frame(fits: list[Fit]) -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        for model in MODELS:
            members = group(fits, dataset, model)
            if not members:
                continue
            epochs = [f.selected["epochs_run"] for f in members]
            best = [f.selected["best_epoch"] for f in members]
            minutes = [(f.selected["train_seconds"] + f.selected["val_seconds"]) / 60 for f in members]
            speed = [np.mean([h["windows_per_second"] for h in f.history if not h["backbone_frozen"]]) for f in members]
            rows.append(dict(dataset=dataset, model=model, n_seeds=len(members), parameters=members[0].config["parameters"],
                             pretrained_parameters=members[0].config["pretrained_parameters"],
                             input_hz=members[0].config["input_hz"], channels=members[0].config["channels"],
                             train_windows=members[0].config["train_windows"], val_windows=members[0].config["val_windows"],
                             epochs_mean=float(np.mean(epochs)), epochs_min=min(epochs), epochs_max=max(epochs),
                             best_epoch_mean=float(np.mean(best)), best_epoch_min=min(best), best_epoch_max=max(best),
                             stopped_early=sum(f.selected["stopped_early"] for f in members),
                             best_val_macro_f1_mean=float(np.mean([f.selected["best_val_macro_f1"] for f in members])),
                             minutes_per_fit_mean=float(np.mean(minutes)), train_windows_per_second=float(np.mean(speed))))
    return pd.DataFrame(rows)


# Correction of one descriptive sentence. The MITDB lead text stored in study/datasets.py and in
# cache/mitdb/manifest.json says "V1 in 40 of 44"; the raw headers of the 43 records used give the
# counts below. Those two files are hashed in runs/full/protocol_lock.json and therefore stay as they
# were during training; only the printed description is corrected. No window, label or metric is affected.
LEAD_TEXT_CORRECTIONS = {
    "mitdb": "MLII + one chest lead (of the 43 records used: V1 in 37, V5 in 3, V2 in 2, V4 in 1)",
}


def dataset_frames(fits: list[Fit]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dataset overview and per-class window counts, from the cache manifests."""
    from .datasets import load_splits, subject_of
    splits = load_splits()
    overview, classes = [], []
    for dataset in DATASETS:
        m = read_json(CACHE_DIR / dataset / "manifest.json")
        without = {part: sorted({subject_of(dataset, u) for u in splits[dataset][part]} - set(m["subjects"][part]))
                   for part in ("train", "val", "test")}
        counts = pd.DataFrame(m["counts"])
        total = lambda split, column="windows": int(counts[(counts.split == split) & (counts.label == "ALL")][column].iloc[0])
        weights = next((f.config["class_weights"] for f in fits if f.dataset == dataset), None)
        before_cap = m.get("candidate_windows_before_training_cap") or {}
        overview.append(dict(
            dataset=dataset, title=m["title"], physionet=m["physionet"], task=m["task"], classes=" / ".join(m["labels"]),
            leads=m["channels"], lead_description=LEAD_TEXT_CORRECTIONS.get(dataset, m["leads"]), native_hz=m["native_hz"], subject_unit=m["subject_unit"],
            split_rule=m["split_rule"],
            subjects_train=len(m["subjects"]["train"]), subjects_val=len(m["subjects"]["val"]),
            subjects_test=len(m["subjects"]["test"]),
            windows_train=total("train"), windows_val=total("val"), windows_test=total("test"),
            scored_units_test=total("test", "scored_units"),
            training_cap_per_subject=m.get("training_cap_per_subject") or 0,
            train_windows_before_cap=sum(v for k, v in before_cap.items() if k.startswith("train/"))
            if m.get("training_cap_per_subject") else 0,
            excluded="; ".join(f"{k.replace('_', ' ')}: {v:,}" for k, v in m["excluded"].items()) or "none",
            windows_with_a_zeroed_channel=m["windows_with_a_zeroed_channel"],
            subjects_without_windows="; ".join(f"{part}: {', '.join(units)}" for part, units in without.items() if units),
            class_weights=" / ".join(f"{w:.3f}" for w in weights) if weights else None,
            notes=" ".join(m["notes"])))
        for row in m["counts"]:
            classes.append(dict(row))
    return pd.DataFrame(overview), pd.DataFrame(classes)


# =========================================================================== formatting
def number(value, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:.{digits}f}"


def p_text(p: float) -> str:
    if p is None or math.isnan(p):
        return "n/a"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |" for row in rows]
    return "\n".join(lines)


def latex_cell(text) -> str:
    text = str(text)
    bold = text.startswith("**") and text.endswith("**") and len(text) > 4
    if bold:
        text = text[2:-2]
    for old, new in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"),
                     ("~", r"\textasciitilde{}"), ("±", r"$\pm$"), ("Δ", r"$\Delta$"), ("–", "--"), ("−", "--"),
                     ("<", r"$<$"), ("≥", r"$\geq$")):
        text = text.replace(old, new)
    return rf"\textbf{{{text}}}" if bold else text


def latex_table(header: list[str], rows: list[list[str]], caption: str, label: str) -> str:
    lines = ["% Requires \\usepackage{booktabs}. Generated by study/report.py; do not edit by hand.",
             r"\begin{table}[ht]", r"\centering", rf"\caption{{{latex_cell(caption)}}}", rf"\label{{{label}}}",
             r"\small", rf"\begin{{tabular}}{{{'l' * 2 + 'c' * (len(header) - 2)}}}", r"\toprule",
             " & ".join(latex_cell(h) for h in header) + r" \\", r"\midrule"]
    lines += [" & ".join(latex_cell(c) for c in row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


class Writer:
    """Writes every table as Markdown (.md), LaTeX (.tex) and machine-readable CSV (.csv)."""

    def __init__(self, out: Path):
        self.out = out
        self.files: list[str] = []

    def table(self, name: str, header: list[str], rows: list[list[str]], caption: str, frame: pd.DataFrame | None,
              notes: str = "") -> str:
        text = markdown_table(header, rows)
        write_text(self.out / "tables" / f"{name}.md", f"**{caption}**\n\n{text}\n\n{notes}\n".rstrip() + "\n")
        write_text(self.out / "tables" / f"{name}.tex", latex_table(header, rows, caption, f"tab:{name}"))
        self.files += [f"tables/{name}.md", f"tables/{name}.tex"]
        if frame is not None:
            self.csv(name, frame)
        return text

    def csv(self, name: str, frame: pd.DataFrame) -> None:
        write_text(self.out / "tables" / f"{name}.csv", frame.to_csv(index=False, lineterminator="\n"))
        self.files.append(f"tables/{name}.csv")


def value_of(summary: pd.DataFrame, dataset: str, model: str, column: str):
    row = summary[(summary.dataset == dataset) & (summary.model == model)]
    if row.empty or column not in row or pd.isna(row[column].iloc[0]):
        return None
    return float(row[column].iloc[0])


def best_models(summary: pd.DataFrame, dataset: str, metric: str) -> set[str]:
    means = {m: value_of(summary, dataset, m, f"{metric}_mean") for m in MODELS}
    means = {m: round(v, 3) for m, v in means.items() if v is not None}
    if len(means) < 2:
        return set()
    top = max(means.values())
    return {m for m, v in means.items() if v == top}


def dataset_metrics(dataset: str) -> list[str]:
    extra = ["cinc_f1_nao"] if dataset == "cinc2017" else []
    return ["accuracy", "macro_f1", "balanced_accuracy", "macro_auroc", "macro_auprc"] + extra


# =========================================================================== figures
def metric_figure(summary: pd.DataFrame, metric: str, title: str, path: Path, no_interval: list[str]) -> bool:
    """Dot-and-whisker small multiples: one panel per dataset, one row per model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    datasets = [d for d in DATASETS if any(value_of(summary, d, m, f"{metric}_mean") is not None for m in MODELS)]
    if not datasets:
        return False
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
                         "font.size": 9})
    columns = 3
    rows = math.ceil(len(datasets) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(10.8, 2.35 * rows + 0.9), squeeze=False)
    for index, (axis, dataset) in enumerate(zip(axes.flat, datasets)):
        xs = []
        for row_index, model in enumerate(MODELS):
            y = len(MODELS) - 1 - row_index                          # first model on top
            mean = value_of(summary, dataset, model, f"{metric}_mean")
            if mean is None:
                continue
            color = MODEL_COLORS[row_index]
            low = value_of(summary, dataset, model, f"{metric}_ci_low")
            high = value_of(summary, dataset, model, f"{metric}_ci_high")
            if low is not None and high is not None:
                axis.plot([low, high], [y, y], color=color, linewidth=2, solid_capstyle="round", zorder=2)
                xs += [low, high]
            seeds = summary[(summary.dataset == dataset) & (summary.model == model)][f"{metric}_per_seed"].iloc[0]
            seed_values = [float(v) for v in str(seeds).split()]
            axis.scatter(seed_values, [y] * len(seed_values), s=18, facecolors="white", edgecolors=color,
                         linewidths=1.1, zorder=3)
            axis.scatter([mean], [y], s=70, color=color, edgecolors="white", linewidths=2, zorder=4)
            xs += seed_values + [mean]
        low, high = min(xs), max(xs)
        pad = max(0.01, 0.12 * (high - low))
        axis.set_xlim(max(0.0, low - pad), min(1.0, high + pad))
        axis.set_ylim(-0.6, len(MODELS) - 0.4)
        axis.set_yticks(range(len(MODELS)))
        axis.set_yticklabels([DISPLAY_NAMES[m] for m in reversed(MODELS)] if index % columns == 0 else [])
        axis.set_title(DATASET_NAMES[dataset], loc="left", color=INK, fontsize=10, fontweight="semibold")
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(AXIS)
        axis.tick_params(colors=SECONDARY_INK, length=0, labelsize=8.5)
        for label in axis.get_yticklabels():
            label.set_color(INK)
    for axis in list(axes.flat)[len(datasets):]:
        axis.set_visible(False)
    figure.suptitle(title, x=0.01, y=0.995, ha="left", color=INK, fontsize=11, fontweight="semibold")
    missing = f"; not drawn for {', '.join(no_interval)}" if no_interval else ""
    figure.text(0.01, 0.005, "Filled dot: mean over seeds. Open circles: individual seeds. Line: 95% CI of the seed "
                f"mean (bootstrap over test subjects{missing}). x-axes differ between panels.",
                color=SECONDARY_INK, fontsize=8, ha="left", va="bottom")
    figure.tight_layout(rect=(0, 0.035, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path.with_suffix(".png"), dpi=200, facecolor="white")
    figure.savefig(path.with_suffix(".pdf"), facecolor="white")
    plt.close(figure)
    return True


# =========================================================================== the report
def build_report(stage: str = "full", out: Path | None = None) -> Path:
    pilot = stage == "pilot"
    out = out or (RUNS_DIR / "pilot" / "report" if pilot else RESULTS_DIR)
    out.mkdir(parents=True, exist_ok=True)
    fits, missing, checks = collect_fits(stage)
    total = len(stage_seeds(stage)) * len(DATASETS) * len(MODELS)
    results = {}
    for dataset in DATASETS:
        members = [f for f in fits if f.dataset == dataset]
        if members:
            results[dataset] = analyse_dataset(dataset, members, pilot)
    if fits:
        checks += ["every model of a dataset was tested on identical test windows (same test_set_sha256)",
                   "test probabilities match the SHA-256 recorded at evaluation time",
                   "accuracy, macro-F1 and balanced accuracy recomputed from the saved probabilities match test_metrics.json"]
    summary = summary_frame(fits, results)
    comparisons = comparison_frame(fits, results)
    per_class = per_class_frame(fits)
    training = training_frame(fits)
    overview, class_counts = dataset_frames(fits)
    w = Writer(out)
    md: list[str] = []
    lock_file = RUNS_DIR / stage / ("PASSED.json" if pilot else "protocol_lock.json")
    lock = read_json(lock_file) if lock_file.exists() else None
    code_hash = sha256_bytes(json.dumps(lock["code"], sort_keys=True).encode())[:16] if lock else "n/a"
    env = (lock or {}).get("environment") or (read_json(RUNS_DIR / "pilot" / "environment.json")
                                              if (RUNS_DIR / "pilot" / "environment.json").exists() else {})

    md += ["# Results: native-lead comparison of five ECG classifiers on six PhysioNet datasets", ""]
    if pilot:
        md += ["> **PILOT CHECK ONLY.** 3 epochs of 8 steps and test subsets of at most 3000 windows. "
               "These numbers test the reporting code and are not results.", ""]
    md += [f"Generated {utc_now()} by `python -m study.report{' --stage pilot' if pilot else ''}` from `runs/{stage}/`. "
           f"**{len(fits)} of {total} fits finished.**" + (" Missing fits are listed at the end; every number states "
                                                            "how many seeds it averages." if missing else ""),
           f"Code fingerprint `{code_hash}` (SHA-256 over the locked code files, see `runs/{stage}/{lock_file.name}`). "
           f"Hardware: {env.get('gpu', 'n/a')}, PyTorch {env.get('torch', 'n/a')}, CUDA {env.get('cuda', 'n/a')}.", ""]

    # ---- 1. datasets
    md += ["## 1. Datasets and windows", ""]
    rows = [[DATASET_NAMES[r.dataset], r.task, r.classes, str(r.leads), f"{r.native_hz:g}",
             f"{r.subjects_train:,} / {r.subjects_val:,} / {r.subjects_test:,}",
             f"{r.windows_train:,} / {r.windows_val:,} / {r.windows_test:,}",
             f"{r.scored_units_test:,}", r.excluded] for r in overview.itertuples()]
    md += [w.table("table1_datasets", ["Dataset", "Task", "Classes", "Leads", "Native Hz", "Subjects train / val / test",
                                       "Windows train / val / test", "Test units", "Excluded windows"], rows,
                   "Datasets, subject-level splits and 10 s windows (native leads)", overview), ""]
    count_rows = []
    for dataset in DATASETS:
        c = class_counts[class_counts.dataset == dataset]
        for label in labels_of(dataset) + ["ALL"]:
            cells = []
            for split in ("train", "val", "test"):
                hit = c[(c.split == split) & (c.label == label)]
                cells.append(f"{int(hit.windows.iloc[0]):,} ({int(hit.subjects.iloc[0])})" if not hit.empty else "0")
            name = "all" if label == "ALL" else LABEL_NAMES[TASK_OF_DATASET[dataset]][label]
            count_rows.append([DATASET_NAMES[dataset] if label == labels_of(dataset)[0] else "", name] + cells)
    md += [w.table("table1b_class_counts", ["Dataset", "Class", "Train windows (subjects)", "Validation windows (subjects)",
                                            "Test windows (subjects)"], count_rows,
                   "Windows per class and split; in brackets the number of subjects with at least one such window",
                   class_counts), ""]
    md += ["Notes:", ""]
    md += [f"* **{DATASET_NAMES[r.dataset]}** ({r.title}, PhysioNet `{r.physionet}`): {r.lead_description}; "
           f"subject = {r.subject_unit}; split: {r.split_rule}. {r.notes}".rstrip()
           + (f" Training windows before / after the cap: {int(r.train_windows_before_cap):,} / {r.windows_train:,}."
              if r.training_cap_per_subject else "")
           + (f" {r.windows_with_a_zeroed_channel} windows had one flat or missing lead, which was set to zero."
              if r.windows_with_a_zeroed_channel else "")
           + (f" Subjects of the split without any usable window (all windows excluded): "
              f"{r.subjects_without_windows}." if r.subjects_without_windows else "")
           + (f" Class weights in the loss: {r.class_weights}." if r.class_weights else "")
           for r in overview.itertuples()]
    md += ["* Beat datasets: one window per annotated beat, centred on it (AAMI N/S/V; F and Q beats are not used). "
           "AF datasets: non-overlapping 10 s windows, AF if at least half of the window lies inside an annotated AF "
           "episode; windows with less than half of their duration inside any annotated rhythm are excluded. CinC 2017: "
           "each recording is cut into ceil(duration / 10 s) evenly spaced crops; the scored unit is the recording "
           "(mean of its crops' probabilities).", ""]

    # ---- 2. models
    md += ["## 2. Models", ""]
    model_rows = []
    for model in MODELS:
        t = training[training.model == model] if not training.empty else training
        params = (f"{t.parameters.min():,}" + (f" - {t.parameters.max():,}" if t.parameters.max() != t.parameters.min()
                                               else "")) if not t.empty else "n/a"
        model_rows.append([DISPLAY_NAMES[model], "pre-trained (1-lead release)" if is_pretrained(model) else "random",
                           f"{PROTOCOL['model_input_hz'][model]} Hz", params])
    md += [w.table("table2_models", ["Model", "Initial weights", "Input rate", "Parameters"], model_rows,
                   "Models (identical readout and training protocol for all)",
                   training[["model", "dataset", "channels", "input_hz", "parameters", "pretrained_parameters"]]
                   if not training.empty else None,
                   "Parameter counts differ slightly between datasets (number of leads in the first layer, number of "
                   "classes in the head); exact counts per dataset in `table2_models.csv`."), "",
           "Parameter counts differ slightly between datasets (leads in the first layer, classes in the head); exact "
           "counts per dataset: `tables/table2_models.csv`.", ""]

    if not fits:
        md += ["No fit has finished yet."]
        write_text(out / "RESULTS.md", "\n".join(md) + "\n")
        return out

    # ---- 3. main results
    md += ["## 3. Test results", ""]
    rows = []
    for dataset in DATASETS:
        if dataset not in results:
            continue
        for i, metric in enumerate(dataset_metrics(dataset)):
            best = best_models(summary, dataset, metric)
            cells = []
            for model in MODELS:
                mean = value_of(summary, dataset, model, f"{metric}_mean")
                sd = value_of(summary, dataset, model, f"{metric}_sd")
                text = "n/a" if mean is None else number(mean) + (f" ± {number(sd)}" if sd is not None else "")
                cells.append(f"**{text}**" if model in best else text)
            rows.append([DATASET_NAMES[dataset] if i == 0 else "", METRICS[metric]] + cells)
    seeds_note = ("Mean ± SD over " + ", ".join(sorted({str(n) for n in summary.n_seeds})) + " seed(s) per cell. "
                  "Bold = best mean in the row (ties at 3 decimals all bold). Macro metrics average all classes of the "
                  "task with equal weight; decisions are the argmax class (no threshold tuning).")
    md += [w.table("table3_test_results", ["Dataset", "Metric"] + [DISPLAY_NAMES[m] for m in MODELS], rows,
                   "Test results of every model on every dataset (mean ± SD over seeds)", summary, seeds_note), "",
           seeds_note, ""]

    rows = []
    for dataset in DATASETS:
        if dataset not in results:
            continue
        r = results[dataset]
        for i, metric in enumerate(m for m in dataset_metrics(dataset) if m in BOOTSTRAPPED):
            cells = []
            for model in MODELS:
                mean = value_of(summary, dataset, model, f"{metric}_mean")
                low = value_of(summary, dataset, model, f"{metric}_ci_low")
                high = value_of(summary, dataset, model, f"{metric}_ci_high")
                cells.append("n/a" if mean is None else number(mean) + (f" [{number(low)}, {number(high)}]"
                                                                         if low is not None else ""))
            plural = "subject" if r.test_subjects == 1 else "subjects"
            label = f"{DATASET_NAMES[dataset]} ({r.test_subjects:,} test {plural})" if i == 0 else ""
            rows.append([label, METRICS[metric]] + cells)
    ci_note = (f"95% percentile intervals of the seed-mean metric, {PROTOCOL['evaluation']['bootstrap_replicates']} "
               "bootstrap replicates resampling test subjects (patients; recordings for CinC 2017), identical "
               f"replicates for all models. No interval for datasets with fewer than {MIN_TEST_SUBJECTS_FOR_INTERVALS} "
               "test subjects. "
               + " ".join(f"{DATASET_NAMES[d]}: {r.replicates_without_a_class} replicates without a class were left out."
                          for d, r in results.items() if r.replicates_without_a_class)
               + " ".join(f" {DATASET_NAMES[d]}: no test unit of class {', '.join(r.absent_classes)}, so no interval."
                          for d, r in results.items() if r.absent_classes))
    md += [w.table("table3b_confidence_intervals", ["Dataset", "Metric"] + [DISPLAY_NAMES[m] for m in MODELS], rows,
                   "Test results with 95% confidence intervals (subject-level bootstrap)", None, ci_note), "",
           ci_note, ""]

    rows, frame = [], []
    for model in MODELS:
        covered = [d for d in DATASETS if value_of(summary, d, model, "macro_f1_mean") is not None]
        if not covered:
            continue
        values = {}
        for metric in ("accuracy", "macro_f1", "balanced_accuracy", "macro_auroc"):
            per_dataset = [value_of(summary, d, model, f"{metric}_mean") for d in covered]
            values[metric] = math.nan if None in per_dataset else float(np.mean(per_dataset))   # undefined somewhere
        frame.append(dict(model=model, datasets=len(covered), **values))
        rows.append([DISPLAY_NAMES[model], f"{len(covered)} of {len(DATASETS)}"] + [number(values[m]) for m in values])
    md += [w.table("table4_mean_over_datasets", ["Model", "Datasets", "Accuracy", "Macro-F1", "Balanced accuracy",
                                                 "Macro AUROC"], rows,
                   "Unweighted mean over the test sets (each dataset counts once)", pd.DataFrame(frame)), "",
           "Only comparable between models that cover the same datasets.", ""]

    # ---- 4. per class
    md += ["## 4. Per-class results", ""]
    rows, all_rows = [], []
    for dataset in DATASETS:
        if dataset not in results:
            continue
        top = sorted(best_models(summary, dataset, "macro_f1")) or [m for m in MODELS if not group(fits, dataset, m) == []][:1]
        for model in MODELS:
            sub = per_class[(per_class.dataset == dataset) & (per_class.model == model)]
            for i, r in enumerate(sub.itertuples()):
                cells = [LABEL_NAMES[TASK_OF_DATASET[dataset]][r.label], f"{r.support:,}"] + [
                    number(getattr(r, f"{k}_mean", None)) + (f" ± {number(getattr(r, f'{k}_sd'))}"
                                                             if not math.isnan(getattr(r, f"{k}_sd", math.nan)) else "")
                    for k in ("precision", "recall", "specificity", "f1", "auroc")]
                all_rows.append([DATASET_NAMES[dataset] if i == 0 else "", DISPLAY_NAMES[model] if i == 0 else ""] + cells)
                if model == top[0]:
                    rows.append([DATASET_NAMES[dataset] if i == 0 else "", DISPLAY_NAMES[model] if i == 0 else ""] + cells)
    header = ["Dataset", "Model", "Class", "Test units", "Precision", "Recall", "Specificity", "F1", "AUROC"]
    md += [w.table("table5_per_class_best_model", header, rows,
                   "Per-class test results of the best model per dataset (highest mean macro-F1)", None), ""]
    w.table("table5b_per_class_all_models", header, all_rows, "Per-class test results of every model", per_class)
    md += ["Precision = share of units given the class that truly belong to it; recall (sensitivity) = share of the "
           "class's units that were found; specificity = share of the other units not given the class. "
           "All models: `tables/table5b_per_class_all_models.md`.", ""]

    # ---- 5. comparisons
    md += ["## 5. Pairwise model comparisons", ""]
    if not comparisons.empty:
        rows = []
        for dataset in DATASETS:
            sub = comparisons[comparisons.dataset == dataset]
            first = True
            for (a, b), pair in sub.groupby(["model_a", "model_b"], sort=False):
                cells = []
                for metric in ("macro_f1", "macro_auroc"):
                    c = pair[pair.metric == metric]
                    if c.empty:
                        cells += ["n/a", "n/a"]
                        continue
                    c = c.iloc[0]
                    ci = f" [{number(c.ci_low)}, {number(c.ci_high)}]" if not math.isnan(c.ci_low) else ""
                    cells += [f"{c.difference:+.3f}{ci}", p_text(c.p_holm)]
                rows.append([DATASET_NAMES[dataset] if first else "", f"{DISPLAY_NAMES[a]} − {DISPLAY_NAMES[b]}"] + cells)
                first = False
        note = ("Difference of seed-mean test metrics (first model minus second) over the seeds both models have; "
                "95% CI and two-sided p-value from the paired subject-level bootstrap, Holm-adjusted over the 10 pairs "
                "of a dataset and metric. Unadjusted p-values and accuracy differences: "
                "`tables/table6_pairwise_comparisons.csv`.")
        md += [w.table("table6_pairwise_comparisons", ["Dataset", "Comparison", "Δ Macro-F1 [95% CI]", "p (Holm)",
                                                       "Δ Macro AUROC [95% CI]", "p (Holm)"], rows,
                       "Pairwise comparisons of the models on each test set", comparisons, note), "", note, ""]

    # ---- 6. training
    md += ["## 6. Training summary", ""]
    rows = [[DATASET_NAMES[r.dataset], DISPLAY_NAMES[r.model], f"{r.epochs_mean:.1f} ({r.epochs_min}-{r.epochs_max})",
             f"{r.best_epoch_mean:.1f} ({r.best_epoch_min}-{r.best_epoch_max})", f"{r.stopped_early}/{r.n_seeds}",
             number(r.best_val_macro_f1_mean), f"{r.minutes_per_fit_mean:.1f}", f"{r.train_windows_per_second:,.0f}"]
            for r in training.itertuples()]
    md += [w.table("table7_training", ["Dataset", "Model", "Epochs run", "Selected epoch", "Stopped early",
                                       "Best val. macro-F1", "Minutes per fit", "Training windows/s"], rows,
                   "Training: epochs (mean, range over seeds), early stopping, time", training), "",
           "Times were measured with two fits sharing the GPU and include validation after every epoch.", ""]

    # ---- 7. protocol
    t, e = PROTOCOL["training"], PROTOCOL["evaluation"]
    md += ["## 7. Protocol (identical for every model; full settings in `study/protocol.json`)", "",
           f"* Seeds {', '.join(map(str, PROTOCOL['seeds']))}; every seed trains every model on every dataset.",
           f"* Input: 10 s windows, the dataset's native leads, band-pass {PROTOCOL['preprocessing']['bandpass_hz'][0]}-"
           f"{PROTOCOL['preprocessing']['bandpass_hz'][1]} Hz (order {PROTOCOL['preprocessing']['bandpass_order']}, "
           "zero phase) at the native rate, polyphase resampling to 250 Hz (ResNet, ResNet + Transformer, CNN + BiGRU) "
           "or 500 Hz (ECGFounder, CLEF, their pre-training rate), z-score per lead and window.",
           f"* Optimizer AdamW (weight decay {t['weight_decay']}), batch {t['batch_size']}, learning rate "
           f"{t['lr_new_parameters']} for new weights and {t['lr_pretrained_parameters']} for pre-trained weights; "
           f"pre-trained backbones frozen for the first {t['pretrained_head_warmup_epochs']} epochs; ReduceLROnPlateau "
           f"(factor {t['lr_scheduler']['factor']}, patience {t['lr_scheduler']['patience']}) on validation macro-F1.",
           f"* At most max({t['max_epochs']}, ceil({t['max_epochs_min_steps']} / training steps per epoch)) epochs ("
           + ", ".join(f"{DATASET_NAMES[r.dataset]} {max_epochs_for(r.windows_train)}" for r in overview.itertuples())
           + f"), early stopping after {t['early_stopping_patience']} epochs without improvement (at least "
           f"{t['min_epochs']} epochs); the epoch with the best validation macro-F1 is kept.",
           f"* Class-weighted cross-entropy (w = clip(sqrt(N / (K n_c)), {t['class_weight_clip'][0]}, "
           f"{t['class_weight_clip'][1]})), gradient clipping {t['gradient_clip_norm']}, augmentation: gain "
           f"U({t['augmentation']['amplitude_scale'][0]}, {t['augmentation']['amplitude_scale'][1]}) and Gaussian noise "
           f"(SD {t['augmentation']['gaussian_noise_std']}); bfloat16 autocast; deterministic GPU kernels.",
           f"* Test split evaluated once per fit after selection; decision rule: {e['decision_rule']}.", ""]

    # ---- 8. checks and files
    figures = []
    no_interval = [f"{DATASET_NAMES[d]} ({r.test_subjects} test subject{'s' if r.test_subjects != 1 else ''})"
                   for d, r in results.items() if not r.intervals]
    for metric, title in (("macro_f1", "Test macro-F1"), ("macro_auroc", "Test macro AUROC"),
                          ("accuracy", "Test accuracy"), ("balanced_accuracy", "Test balanced accuracy")):
        if metric_figure(summary, metric, title + (" (PILOT CHECK, not results)" if pilot else ""),
                         out / "figures" / f"figure_{metric}", no_interval):
            figures += [f"figures/figure_{metric}.png", f"figures/figure_{metric}.pdf"]
    if figures:
        md += ["## 8. Figures", "", "![Test macro-F1](figures/figure_macro_f1.png)", "",
               "![Test macro AUROC](figures/figure_macro_auroc.png)", ""]
    w.csv("per_fit_results", pd.DataFrame([dict(seed=f.seed, dataset=f.dataset, model=f.model,
                                               best_epoch=f.selected["best_epoch"], epochs_run=f.selected["epochs_run"],
                                               best_val_macro_f1=f.selected["best_val_macro_f1"],
                                               test_units=f.metrics["test_units"], test_subjects=f.metrics["test_subjects"],
                                               **{m: f.metrics.get(m) for m in METRICS}, weights=f"runs/{stage}/seed"
                                               f"{f.seed}/{f.dataset}/{f.model}/best.pt") for f in fits]))
    confusion_rows = [dict(seed=f.seed, dataset=f.dataset, model=f.model, true_label=t_label, predicted_label=p_label,
                           count=f.metrics["confusion"][i][j])
                      for f in fits for i, t_label in enumerate(f.metrics["labels"])
                      for j, p_label in enumerate(f.metrics["labels"])]
    w.csv("confusion_matrices", pd.DataFrame(confusion_rows))
    md += ["## 9. Integrity checks (all passed)", ""] + [f"* {c}" for c in checks] + [""]
    if missing:
        md += [f"## Missing fits ({len(missing)})", "", ", ".join(missing), ""]
    md += ["## Files", "", "Every table exists as Markdown (`.md`), LaTeX (`.tex`, booktabs) and CSV with full precision "
           "(`.csv`). One row per fit: `tables/per_fit_results.csv`; confusion matrices: "
           "`tables/confusion_matrices.csv`; per-fit details (history, predictions, weights): "
           f"`runs/{stage}/seed<S>/<dataset>/<model>/`.", ""]
    md += [f"* `{f}`" for f in sorted(set(w.files + figures))]
    write_text(out / "RESULTS.md", "\n".join(md) + "\n")
    clean = lambda v: None if isinstance(v, float) and math.isnan(v) else v
    write_json(out / "report.json", dict(generated_utc=utc_now(), stage=stage, fits_finished=len(fits), fits_total=total,
                                         missing=missing, checks=checks, code_fingerprint=code_hash,
                                         summary=[{k: clean(v) for k, v in row.items()} for row in summary.to_dict("records")]))
    print(f"report: {len(fits)}/{total} fits -> {out}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the paper tables, figures and RESULTS.md.")
    parser.add_argument("--stage", choices=("full", "pilot"), default="full")
    parser.add_argument("--out", type=Path, default=None, help="output folder (default: results/, or runs/pilot/report)")
    args = parser.parse_args()
    build_report(args.stage, args.out)


if __name__ == "__main__":
    main()
