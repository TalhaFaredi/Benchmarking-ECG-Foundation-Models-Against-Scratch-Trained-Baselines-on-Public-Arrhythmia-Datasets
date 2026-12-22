"""The single test evaluation of one selected fit.

Called once per fit, after ``selected.json`` exists. Nothing computed here feeds
back into training or selection. Writes, next to the weights:

    test_probabilities.npy   softmax output for every test window (in windows.csv order)
    test_predictions.csv.gz  one row per scored unit: subject, label, prediction, probabilities
    test_metrics.json        every point estimate (metrics.summarize) plus provenance hashes
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import PROTOCOL, labels_of, read_json, sha256_bytes, sha256_file, utc_now, write_json
from .metrics import scored_units, summarize
from .models import input_hz, load_trained_model
from .training import GpuSplit, Job, configure_torch, load_windows, predict


def test_set_fingerprint(meta) -> str:
    """Hash of which windows are in the test set and their labels (equal for all models of a dataset)."""
    columns = meta[["row", "subject", "record", "start", "label"]].to_csv(index=False, lineterminator="\n")
    return sha256_bytes(columns.encode("utf-8"))


def evaluate_fit(job: Job, stage_dir: Path, pilot: bool, report) -> dict:
    folder = job.folder(stage_dir)
    selected = read_json(folder / "selected.json")
    best_sha = sha256_file(folder / "best.pt")
    if best_sha != selected["best_sha256"]:
        raise RuntimeError(f"{folder / 'best.pt'} changed after selection")
    metrics_path = folder / "test_metrics.json"
    if metrics_path.exists():
        done = read_json(metrics_path)
        if done["best_sha256"] != best_sha:
            raise RuntimeError(f"{metrics_path} was computed from different weights")
        return done

    report("test", epoch=selected["epochs_run"], max_epochs=selected["epochs_run"])
    configure_torch(PROTOCOL["training"]["deterministic"])
    labels = labels_of(job.dataset)
    model = load_trained_model(folder / "best.pt", "cuda")
    frame = load_windows(job.dataset)
    limit = PROTOCOL["pilot"]["max_eval_windows"] if pilot else None
    test = GpuSplit(job.dataset, frame, "test", input_hz(job.model), limit=limit)
    probabilities = predict(model, test)
    np.save(folder / "test_probabilities.npy", probabilities)

    units, unit_probabilities = scored_units(test.meta, probabilities, job.dataset)
    metrics = summarize(units.label.to_numpy(), unit_probabilities, labels)
    table = units[[c for c in ("subject", "record", "start", "label", "n_crops") if c in units]].copy()
    table["prediction"] = unit_probabilities.argmax(1)
    for c, name in enumerate(labels):
        table[f"p_{name}"] = unit_probabilities[:, c].round(6)
    table.to_csv(folder / "test_predictions.csv.gz", index=False, lineterminator="\n",
                 compression={"method": "gzip", "compresslevel": 6, "mtime": 0})

    result = dict(job=job.key, seed=job.seed, dataset=job.dataset, model=job.model, pilot=pilot,
                  scored_unit="recording" if job.dataset == "cinc2017" else "window",
                  test_windows=len(test), test_units=len(units), test_subjects=int(units.subject.nunique()),
                  test_set_sha256=test_set_fingerprint(test.meta), best_sha256=best_sha,
                  probabilities_sha256=sha256_file(folder / "test_probabilities.npy"),
                  best_epoch=selected["best_epoch"], evaluated_utc=utc_now(), **metrics)
    write_json(metrics_path, result)
    del model, test
    return result
