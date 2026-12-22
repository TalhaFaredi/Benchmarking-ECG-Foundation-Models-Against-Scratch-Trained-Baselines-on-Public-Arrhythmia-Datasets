"""Tables and figure of the shared models, and their comparison with the separate models.

    .venv\\Scripts\\python.exe -m shared.report        -> results_shared/RESULTS_SHARED.md, tables/, figures/

Read-only on ``runs/``. Before a number is used, the report checks the SHA-256 of the weights and
probabilities and that shared and separate models were tested on identical windows.

Comparison: for every dataset and model, shared minus separate, both averaged over the seeds that both
have. 95% intervals and p-values come from the same paired bootstrap over test subjects as in the
separate-model study (same replicates), Holm-adjusted over the five models of a dataset and metric. No
interval or p-value is given for a dataset with fewer than 10 test subjects.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from study.common import PROTOCOL, ROOT, RUNS_DIR, labels_of, read_json, sha256_file, utc_now
from study.evaluate import test_set_fingerprint
from study.metrics import (bootstrap_confusion_metrics, bootstrap_counts, bootstrap_macro_auroc, paired_p_value,
                           percentile_interval, scored_units, subject_confusions)
from study.models import DISPLAY_NAMES
from study.training import load_windows

from .common import DATASETS, FULL, MODELS, SHARED, all_jobs, job_done

OUT = ROOT / "results_shared"
DATASET_NAMES = {"mitdb": "MITDB", "svdb": "SVDB", "afdb": "AFDB", "ltafdb": "LTAFDB", "icentia11k": "Icentia11k",
                 "cinc2017": "CinC 2017"}
METRICS = {"accuracy": "Accuracy", "macro_f1": "Macro-F1", "balanced_accuracy": "Balanced accuracy",
           "macro_auroc": "Macro AUROC"}
MIN_SUBJECTS = 10


# --------------------------------------------------------------------------- reading and checking
def fit_folder(kind: str, seed: int, dataset: str, model: str, shared_root: Path) -> Path:
    if kind == "shared":
        return shared_root / f"seed{seed}" / model / dataset
    return RUNS_DIR / "full" / f"seed{seed}" / dataset / model


def load_fits(seeds_of: dict[str, list[int]], shared_root: Path) -> tuple[pd.DataFrame, dict]:
    """Point metrics of every fit, and the bootstrap replicates of accuracy, macro-F1, ... per fit."""
    rows, replicates, weights_checked = [], {}, {}
    for dataset in DATASETS:
        frame = load_windows(dataset)
        meta = frame[frame.split == "test"].reset_index(drop=True)
        fingerprint, k = test_set_fingerprint(meta), len(labels_of(dataset))
        counts = None
        for model, seeds in seeds_of.items():
            for seed in seeds:
                for kind in ("shared", "separate"):
                    folder = fit_folder(kind, seed, dataset, model, shared_root)
                    m = read_json(folder / "test_metrics.json")
                    best = (folder.parent if kind == "shared" else folder) / "best.pt"
                    if best not in weights_checked:
                        weights_checked[best] = sha256_file(best)
                    if weights_checked[best] != m["best_sha256"]:
                        raise RuntimeError(f"{best} differs from the weights that were tested")
                    if sha256_file(folder / "test_probabilities.npy") != m["probabilities_sha256"]:
                        raise RuntimeError(f"{folder}: test probabilities changed")
                    if m["test_set_sha256"] != fingerprint:
                        raise RuntimeError(f"{folder}: not tested on the current test windows")
                    units, p = scored_units(meta, np.load(folder / "test_probabilities.npy"), dataset)
                    y = units.label.to_numpy()
                    if abs((p.argmax(1) == y).mean() - m["accuracy"]) > 1e-12:
                        raise RuntimeError(f"{folder}: stored accuracy cannot be reproduced")
                    rows.append(dict(kind=kind, dataset=dataset, model=model, seed=seed, n_subjects=m["test_subjects"],
                                     **{c: m[c] for c in (*METRICS, "macro_auprc")}))
                    if m["test_subjects"] < MIN_SUBJECTS:
                        continue
                    codes, names = pd.factorize(units.subject, sort=True)
                    if counts is None:
                        counts = bootstrap_counts(len(names))
                    values = bootstrap_confusion_metrics(subject_confusions(codes, y, p.argmax(1), k, len(names)), counts)
                    missing = values.pop("missing_class")
                    values["macro_auroc"] = bootstrap_macro_auroc(codes, y, p, counts)
                    replicates[kind, dataset, model, seed] = {c: np.where(missing, np.nan, v) for c, v in values.items()}
        print(f"report: {DATASET_NAMES[dataset]} read", flush=True)
    return pd.DataFrame(rows), replicates


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjustment (NaN entries are ignored)."""
    p = np.asarray(p_values, dtype=float)
    out, valid = np.full(len(p), np.nan), np.flatnonzero(np.isfinite(p))
    running = 0.0
    for rank, i in enumerate(valid[np.argsort(p[valid], kind="stable")]):
        running = max(running, min(1.0, (len(valid) - rank) * p[i]))
        out[i] = running
    return out.tolist()


def compare(fits: pd.DataFrame, replicates: dict, seeds_of: dict[str, list[int]]) -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        for metric in METRICS:
            block = []
            for model, seeds in seeds_of.items():
                cell = fits[(fits.dataset == dataset) & (fits.model == model)]
                mean = cell.groupby("kind")[metric].mean()
                row = dict(dataset=dataset, metric=metric, model=model, seeds=len(seeds), separate=mean["separate"],
                           shared=mean["shared"], difference=mean["shared"] - mean["separate"],
                           low=np.nan, high=np.nan, p=np.nan)
                if ("shared", dataset, model, seeds[0]) in replicates:
                    average = {kind: np.mean([replicates[kind, dataset, model, s][metric] for s in seeds], axis=0)
                               for kind in ("shared", "separate")}
                    difference = average["shared"] - average["separate"]
                    row["low"], row["high"] = percentile_interval(difference)
                    row["p"] = paired_p_value(difference)
                block.append(row)
            for row, adjusted in zip(block, holm([r["p"] for r in block])):
                rows.append({**row, "p_holm": adjusted})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- output
def markdown(header: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def latex(header: list[str], rows: list[list], caption: str) -> str:
    def cell(value) -> str:
        text = str(value)
        bold = text.startswith("**")
        text = (text.strip("*").replace("%", r"\%").replace("&", r"\&").replace("±", r"$\pm$")
                .replace("−", "$-$").replace("<", "$<$"))
        return rf"\textbf{{{text}}}" if bold else text
    body = [" & ".join(map(cell, r)) + r" \\" for r in rows]
    return "\n".join([r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}",
                      rf"\begin{{tabular}}{{{'l' * len(header)}}}", r"\toprule", " & ".join(map(cell, header)) + r" \\",
                      r"\midrule", *body, r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def write_table(name: str, header: list[str], rows: list[list], caption: str) -> str:
    text = markdown(header, rows)
    (OUT / "tables" / f"{name}.md").write_text(f"**{caption}**\n\n{text}\n", encoding="utf-8")
    (OUT / "tables" / f"{name}.tex").write_text(latex(header, rows, caption), encoding="utf-8")
    return text


def signed(value: float) -> str:
    return f"{value:+.3f}".replace("-", "−")


def interval(row) -> str:
    return "n/a" if np.isnan(row.low) else f"[{row.low:.3f}, {row.high:.3f}]".replace("-", "−")


def p_text(p: float) -> str:
    return "n/a" if np.isnan(p) else "< 0.001" if p < 0.001 else f"{p:.3f}"


def mean_sd(values: pd.Series) -> str:
    return f"{values.mean():.3f}" + (f" ± {values.std(ddof=1):.3f}" if len(values) > 1 else "")


def figure(comparison: pd.DataFrame, models: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "pdf.fonttype": 42})
    f1 = comparison[comparison.metric == "macro_f1"]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2), sharey=True)
    for ax, dataset in zip(axes.flat, DATASETS):
        rows = f1[f1.dataset == dataset].set_index("model")
        for i, model in enumerate(models):
            r = rows.loc[model]
            ax.plot([r.separate, r.shared], [i, i], color="#b8b8b8", lw=2, zorder=1, solid_capstyle="round")
            ax.scatter(r.separate, i, s=46, facecolor="white", edgecolor="#555555", linewidth=1.6, zorder=2,
                       label="Separate models" if i == 0 else None)
            ax.scatter(r.shared, i, s=46, color="#257de0", edgecolor="white", linewidth=1, zorder=3,
                       label="Shared model" if i == 0 else None)
        ax.set_title(DATASET_NAMES[dataset], loc="left", fontweight="bold", fontsize=10)
        ax.set_yticks(range(len(models)), [DISPLAY_NAMES[m] for m in models])
        ax.set_ylim(len(models) - 0.5, -0.5)
        ax.margins(x=0.12)
        ax.grid(axis="x", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#b8b8b8")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncols=2, frameon=False)
    fig.suptitle("Test macro-F1: separate models and shared model", x=0.01, ha="left", fontweight="bold")
    fig.text(0.01, 0.005, "Means over seeds. The x-axes differ between panels.", color="#666666", fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / "figures" / f"figure_shared_vs_separate.{suffix}", dpi=200)
    plt.close(fig)


def build_report(shared_root: Path | None = None) -> None:
    shared_root = shared_root or RUNS_DIR / FULL
    finished = [j for j in all_jobs(FULL) if all((shared_root / f"seed{j.seed}" / j.model / d / "test_metrics.json").exists()
                                                 for d in DATASETS)]
    seeds_of = {m: [j.seed for j in finished if j.model == m] for m in MODELS}
    seeds_of = {m: s for m, s in seeds_of.items() if s}
    if not seeds_of:
        raise SystemExit("No shared fit has finished yet.")
    for sub in ("tables", "figures"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    fits, replicates = load_fits(seeds_of, shared_root)
    comparison, models = compare(fits, replicates, seeds_of), list(seeds_of)
    fits.to_csv(OUT / "tables" / "per_fit_results.csv", index=False, lineterminator="\n")
    comparison.to_csv(OUT / "tables" / "shared_vs_separate.csv", index=False, lineterminator="\n")
    names = [DISPLAY_NAMES[m] for m in models]
    shared = fits[fits.kind == "shared"]

    # 1. shared models: every metric
    rows = []
    for d in DATASETS:
        for i, (metric, title) in enumerate(METRICS.items()):
            cells = {m: shared[(shared.dataset == d) & (shared.model == m)][metric] for m in models}
            top = max(round(c.mean(), 3) for c in cells.values())
            rows.append([DATASET_NAMES[d] if i == 0 else "", title,
                         *(f"**{mean_sd(c)}**" if round(c.mean(), 3) == top else mean_sd(c) for c in cells.values())])
    t1 = write_table("table_s1_shared_results", ["Dataset", "Metric", *names], rows,
                     "Test results of the shared models (mean ± SD over seeds)")

    # 2. mean over datasets, both training modes
    means = fits.groupby(["kind", "model"])[list(METRICS)].mean()
    rows = [[DISPLAY_NAMES[m], "Separate" if kind == "separate" else "Shared",
             *(f"{means.loc[(kind, m), c]:.3f}" for c in METRICS)] for m in models for kind in ("separate", "shared")]
    t2 = write_table("table_s2_mean_over_datasets", ["Model", "Training", *METRICS.values()], rows,
                     "Unweighted mean over the six test sets")

    # 3. shared minus separate
    rows = []
    for d in DATASETS:
        for i, m in enumerate(models):
            row = [DATASET_NAMES[d] if i == 0 else "", DISPLAY_NAMES[m]]
            for metric in ("macro_f1", "macro_auroc"):
                r = comparison[(comparison.dataset == d) & (comparison.model == m) & (comparison.metric == metric)].iloc[0]
                row += [f"{r.separate:.3f}", f"{r.shared:.3f}", f"{signed(r.difference)} {interval(r)}".replace(" n/a", ""),
                        p_text(r.p_holm)]
            rows.append(row)
    t3 = write_table("table_s3_shared_vs_separate",
                     ["Dataset", "Model", "F1 separate", "F1 shared", "Δ F1 [95% CI]", "p (Holm)", "AUROC separate",
                      "AUROC shared", "Δ AUROC [95% CI]", "p (Holm)"], rows,
                     "Shared model minus separate models, test macro-F1 and macro AUROC")

    # 4. per class
    rows = []
    for d in DATASETS:
        for m in models:
            metrics = [read_json(fit_folder("shared", s, d, m, shared_root) / "test_metrics.json") for s in seeds_of[m]]
            for c, label in enumerate(labels_of(d)):
                cell = lambda key: mean_sd(pd.Series([x["per_class"][c][key] for x in metrics]))
                rows.append([DATASET_NAMES[d] if c == 0 else "", DISPLAY_NAMES[m] if c == 0 else "",
                             "Noisy" if label == "~" else label, f"{metrics[0]['per_class'][c]['support']:,}",
                             *(cell(k) for k in ("precision", "recall", "specificity", "f1", "auroc"))])
    t4 = write_table("table_s4_shared_per_class", ["Dataset", "Model", "Class", "Test units", "Precision", "Recall",
                                                   "Specificity", "F1", "AUROC"], rows,
                     "Per-class test results of the shared models (mean ± SD over seeds)")

    # 5. training
    rows = []
    for m in models:
        for s in seeds_of[m]:
            path = shared_root / f"seed{s}" / m
            if (path / "selected.json").exists():
                x, c = read_json(path / "selected.json"), read_json(path / "config.json")
                rows.append([DISPLAY_NAMES[m], s, f"{c['parameters']:,}", x["epochs_run"], x["best_epoch"],
                             f"{x['best_val_macro_f1']:.3f}", f"{(x['train_seconds'] + x['val_seconds']) / 60:.0f}"])
    t5 = write_table("table_s5_training", ["Model", "Seed", "Parameters", "Epochs run", "Selected epoch",
                                           "Mean val. macro-F1", "Minutes"], rows, "Training of the shared models")
    figure(comparison, models)

    total = len(all_jobs(FULL))
    incomplete = "" if len(finished) == total else (
        f"\n**Incomplete: {len(finished)} of {total} fits have finished. Numbers will change.**\n")
    text = f"""# Shared models: one model per architecture for all six datasets

Generated {utc_now()} by `python -m shared.report`. {len(finished)} of {total} shared fits finished.
{incomplete}
**Shared** = one set of weights trained on all six datasets together. **Separate** = one model per dataset (the
main study, `results/RESULTS.md`). Both use the same windows, splits, preprocessing and test sets.

## 1. Test results of the shared models

{t1}

Mean ± SD over seeds. Bold = highest mean in the row, which does not by itself mean a significant difference.

## 2. Mean over the six test sets

{t2}

## 3. Shared compared with separate

{t3}

Δ = shared minus separate, over the seeds both have; positive = the shared model is better. 95% intervals and
two-sided p-values from a paired bootstrap over test subjects
({PROTOCOL['evaluation']['bootstrap_replicates']:,} replicates), Holm-adjusted over the {len(models)} models of each
dataset and metric. n/a: fewer than {MIN_SUBJECTS} test subjects. Accuracy and balanced accuracy:
`tables/shared_vs_separate.csv`.

![Shared and separate models](figures/figure_shared_vs_separate.png)

## 4. Per-class results of the shared models

{t4}

## 5. Training

{t5}

## 6. Method

* **Input:** {SHARED['input_layers']} Every dataset keeps its native leads (two for MITDB, SVDB, AFDB and LTAFDB;
  one for Icentia11k and CinC 2017). For ECGFounder and CLEF both first convolutions start from the released
  one-lead kernel, as in the separate models.
* **Output:** {SHARED['output_layers']}
* **Batches:** {SHARED['batch_rule']}
* **Loss:** {SHARED['loss_rule']}
* **Epoch:** {SHARED['steps_per_epoch']:,} steps; at most {SHARED['max_epochs']} epochs; early stopping after
  {PROTOCOL['training']['early_stopping_patience']} epochs without improvement.
* **Selection:** {SHARED['selection_metric']} The test sets are evaluated once, after selection.
* **Unchanged from the separate models:** optimizer, learning rates, head-only warm-up of the pre-trained models,
  class weights, augmentation, precision, seeds and the argmax decision rule (`study/protocol.json`).

**Reading the comparison.** Shared and separate training also differ in batch composition (64 windows of each
dataset against 256 of one), in the number of training steps and in how the epoch is chosen (one epoch for all
datasets against one per dataset). The difference is the effect of the whole shared-training setup. Overlap of
patients between the six databases cannot be checked, because they have no common patient identifiers.
"""
    (OUT / "RESULTS_SHARED.md").write_text(text, encoding="utf-8")
    print(f"report: {len(finished)}/{total} shared fits -> {OUT}", flush=True)


if __name__ == "__main__":
    build_report()
