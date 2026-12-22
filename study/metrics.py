"""Metrics, the CinC recording-level aggregation, and the subject-level bootstrap.

Scored unit: one window (one annotated beat for MITDB/SVDB, one 10 s window for
the AF datasets), except CinC 2017 where the unit is one recording (the mean of
its crops' softmax probabilities). Decisions are always the argmax class; no
threshold is tuned on any split.

Definitions (one-vs-rest for every class c; TP/FP/FN/TN counted over scored units):
  precision (PPV) = TP / (TP + FP)          recall (sensitivity) = TP / (TP + FN)
  specificity     = TN / (TN + FP)          F1 = 2 TP / (2 TP + FP + FN)
  macro-F1        = mean of the per-class F1 over all classes of the task
  balanced acc.   = mean of the per-class recall
  AUROC / AUPRC   = sklearn roc_auc_score / average_precision_score of the class probability
  CinC F1         = mean F1 of N, A and O (the official CinC 2017 score)

Uncertainty: 95% percentile intervals from a bootstrap that resamples whole
subjects (patients, or recordings for CinC) with replacement, because windows
of one subject are correlated. The resampled subjects are the same for every
model and seed (paired bootstrap), so differences between models are tested on
identical resamples.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .common import PROTOCOL


# --------------------------------------------------------------------------- scored units
def scored_units(meta: pd.DataFrame, probabilities: np.ndarray, dataset: str) -> tuple[pd.DataFrame, np.ndarray]:
    """One row per scored unit. CinC crops are averaged into one row per recording."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.shape[0] != len(meta):
        raise ValueError(f"{len(meta)} windows but {probabilities.shape[0]} probability rows")
    if dataset != "cinc2017":
        return meta.reset_index(drop=True), probabilities
    codes, uniques = pd.factorize(meta.subject, sort=False)
    sums = np.zeros((len(uniques), probabilities.shape[1]))
    np.add.at(sums, codes, probabilities)
    counts = np.bincount(codes, minlength=len(uniques))
    first = pd.DataFrame({"code": codes, "label": meta.label.to_numpy()}).groupby("code").label
    if (first.nunique() != 1).any():
        raise ValueError("Crops of one recording carry different labels")
    units = pd.DataFrame({"subject": uniques, "record": meta.groupby(codes).record.first().to_numpy(),
                          "label": first.first().to_numpy(), "n_crops": counts})
    return units, sums / counts[:, None]


# --------------------------------------------------------------------------- confusion based
def confusion(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> np.ndarray:
    """k x k matrix, rows = true class, columns = predicted class."""
    return np.bincount(np.asarray(y_true) * k + np.asarray(y_pred), minlength=k * k).reshape(k, k)


def per_class_f1(matrix: np.ndarray) -> np.ndarray:
    """F1 of every class; works on one matrix (k, k) or a stack (..., k, k). 0 when undefined."""
    tp = np.diagonal(matrix, axis1=-2, axis2=-1).astype(np.float64)
    denominator = matrix.sum(axis=-1) + matrix.sum(axis=-2)
    return np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator > 0)


def per_class_recall(matrix: np.ndarray) -> np.ndarray:
    tp = np.diagonal(matrix, axis1=-2, axis2=-1).astype(np.float64)
    support = matrix.sum(axis=-1)
    return np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)


def validation_macro_f1(meta: pd.DataFrame, probabilities: np.ndarray, dataset: str) -> float:
    """The model-selection score: macro-F1 of argmax decisions on scored units."""
    units, p = scored_units(meta, probabilities, dataset)
    k = p.shape[1]
    return float(per_class_f1(confusion(units.label.to_numpy(), p.argmax(1), k)).mean())


# --------------------------------------------------------------------------- full summary
def summarize(y_true: np.ndarray, probabilities: np.ndarray, labels: list[str]) -> dict:
    """Every point estimate reported in the paper, for one model on one test set."""
    y_true = np.asarray(y_true, dtype=int)
    k = len(labels)
    y_pred = probabilities.argmax(1)
    matrix = confusion(y_true, y_pred, k)
    n = int(matrix.sum())
    f1 = per_class_f1(matrix)
    per_class = []
    for c, name in enumerate(labels):
        tp = int(matrix[c, c])
        fn = int(matrix[c].sum() - tp)
        fp = int(matrix[:, c].sum() - tp)
        tn = n - tp - fn - fp
        positive = y_true == c
        both = 0 < positive.sum() < n
        per_class.append(dict(
            label=name, support=tp + fn, predicted=tp + fp, tp=tp, fp=fp, fn=fn, tn=tn,
            precision=tp / (tp + fp) if tp + fp else 0.0,
            recall=tp / (tp + fn) if tp + fn else 0.0,
            specificity=tn / (tn + fp) if tn + fp else 0.0,
            f1=float(f1[c]),
            auroc=float(roc_auc_score(positive, probabilities[:, c])) if both else None,
            auprc=float(average_precision_score(positive, probabilities[:, c])) if both else None))
    aurocs = [c["auroc"] for c in per_class]
    auprcs = [c["auprc"] for c in per_class]
    out = dict(
        n=n, accuracy=float(np.trace(matrix) / n), macro_f1=float(f1.mean()),
        balanced_accuracy=float(per_class_recall(matrix).mean()),
        macro_auroc=None if None in aurocs else float(np.mean(aurocs)),
        macro_auprc=None if None in auprcs else float(np.mean(auprcs)),
        weighted_f1=float(np.sum(f1 * matrix.sum(1)) / n),
        labels=list(labels), confusion=matrix.tolist(), per_class=per_class)
    if labels == PROTOCOL["labels"]["cinc"]:
        out["cinc_f1_nao"] = float(f1[:3].mean())
    return out


# --------------------------------------------------------------------------- bootstrap
def bootstrap_counts(n_subjects: int, replicates: int | None = None, seed: int | None = None) -> np.ndarray:
    """How many times each subject is drawn in each replicate, shape (replicates, n_subjects)."""
    e = PROTOCOL["evaluation"]
    rng = np.random.default_rng(e["bootstrap_seed"] if seed is None else seed)
    return rng.multinomial(n_subjects, np.full(n_subjects, 1.0 / n_subjects), size=replicates or e["bootstrap_replicates"])


def subject_confusions(subject_index: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, k: int,
                       n_subjects: int) -> np.ndarray:
    """One confusion matrix per subject, shape (n_subjects, k, k)."""
    flat = np.bincount(subject_index * k * k + y_true * k + y_pred, minlength=n_subjects * k * k)
    return flat.reshape(n_subjects, k, k)


def bootstrap_confusion_metrics(confusions: np.ndarray, counts: np.ndarray) -> dict[str, np.ndarray]:
    """Accuracy, macro-F1 and balanced accuracy in every replicate (each a vector)."""
    n_subjects, k, _ = confusions.shape
    pooled = (counts @ confusions.reshape(n_subjects, k * k)).reshape(-1, k, k).astype(np.float64)
    total = pooled.sum(axis=(1, 2))
    return dict(accuracy=np.trace(pooled, axis1=1, axis2=2) / total,
                macro_f1=per_class_f1(pooled).mean(axis=1),
                balanced_accuracy=per_class_recall(pooled).mean(axis=1),
                missing_class=(pooled.sum(axis=2) == 0).any(axis=1))


def bootstrap_macro_auroc(subject_index: np.ndarray, y_true: np.ndarray, probabilities: np.ndarray,
                          counts: np.ndarray, chunk: int = 50) -> np.ndarray:
    """Macro AUROC in every replicate, with each unit weighted by its subject's draw count.

    Weighted Mann-Whitney statistic (ties count one half), computed exactly for
    all replicates from one sort per class. NaN when a replicate lacks a class.
    """
    replicates, k = counts.shape[0], probabilities.shape[1]
    result = np.zeros((replicates, k))
    for c in range(k):
        scores = probabilities[:, c]
        order = np.argsort(scores, kind="stable")
        sorted_scores = scores[order]
        positive = (y_true[order] == c)
        subjects = subject_index[order]
        starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]      # groups of tied scores
        for begin in range(0, replicates, chunk):
            w = counts[begin:begin + chunk][:, subjects].astype(np.float64)   # (chunk, units)
            w_pos = np.where(positive, w, 0.0)
            w_neg = w - w_pos
            pos_group = np.add.reduceat(w_pos, starts, axis=1)
            neg_group = np.add.reduceat(w_neg, starts, axis=1)
            neg_below = np.cumsum(neg_group, axis=1) - neg_group
            numerator = (pos_group * (neg_below + 0.5 * neg_group)).sum(axis=1)
            denominator = pos_group.sum(axis=1) * neg_group.sum(axis=1)
            result[begin:begin + chunk, c] = np.divide(numerator, denominator,
                                                       out=np.full(len(w), np.nan), where=denominator > 0)
    return result.mean(axis=1)


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    """Percentile interval over the finite replicates; (nan, nan) if no replicate is finite."""
    level = PROTOCOL["evaluation"]["confidence_level"]
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    low, high = np.quantile(values, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(low), float(high)


def paired_p_value(differences: np.ndarray) -> float:
    """Two-sided bootstrap p-value for 'no difference' (share of replicates on the other side of 0, x2).

    NaN if no replicate is finite.
    """
    d = differences[np.isfinite(differences)]
    if d.size == 0:
        return float("nan")
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
