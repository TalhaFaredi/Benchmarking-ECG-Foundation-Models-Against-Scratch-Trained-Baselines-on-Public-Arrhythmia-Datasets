"""The single test evaluation of one shared fit: one set of weights, six test sets.

Runs once per fit, after ``selected.json`` exists. Writes the same files as the separate models,
in ``runs/shared/seed<S>/<model>/<dataset>/``. The test windows are those of the separate models
(``test_set_sha256`` must be equal; checked by the report).
"""
from __future__ import annotations

import numpy as np

from study.common import PROTOCOL, labels_of, read_json, sha256_file, utc_now, write_json
from study.evaluate import test_set_fingerprint
from study.metrics import scored_units, summarize
from study.models import input_hz
from study.training import GpuSplit, configure_torch, load_windows

from .common import DATASETS, PILOT, SharedJob
from .models import load_shared_model
from .training import predict


def evaluate_fit(job: SharedJob, stage: str, report) -> dict[str, dict]:
    folder, pilot = job.folder(stage), stage == PILOT
    selected = read_json(folder / "selected.json")
    best_sha = sha256_file(folder / "best.pt")
    if best_sha != selected["best_sha256"]:
        raise RuntimeError(f"{folder / 'best.pt'} changed after selection")
    configure_torch(PROTOCOL["training"]["deterministic"])
    limit = PROTOCOL["pilot"]["max_eval_windows"] if pilot else None
    model, results = load_shared_model(folder / "best.pt", "cuda"), {}
    for dataset in DATASETS:
        out = folder / dataset
        if (out / "test_metrics.json").exists():            # finished before an interruption
            results[dataset] = read_json(out / "test_metrics.json")
            if results[dataset]["best_sha256"] != best_sha:
                raise RuntimeError(f"{out / 'test_metrics.json'} was computed from different weights")
            continue
        report("test", epoch=selected["epochs_run"], max_epochs=selected["epochs_run"], testing=dataset)
        test = GpuSplit(dataset, load_windows(dataset), "test", input_hz(job.model), limit=limit)
        probabilities = predict(model, dataset, test)
        np.save(out / "test_probabilities.npy", probabilities)
        units, unit_probabilities = scored_units(test.meta, probabilities, dataset)
        labels = labels_of(dataset)
        table = units[[c for c in ("subject", "record", "start", "label", "n_crops") if c in units]].copy()
        table["prediction"] = unit_probabilities.argmax(1)
        for c, name in enumerate(labels):
            table[f"p_{name}"] = unit_probabilities[:, c].round(6)
        table.to_csv(out / "test_predictions.csv.gz", index=False, lineterminator="\n",
                     compression={"method": "gzip", "compresslevel": 6, "mtime": 0})
        results[dataset] = dict(
            job=job.key, seed=job.seed, dataset=dataset, model=job.model, pilot=pilot,
            scored_unit="recording" if dataset == "cinc2017" else "window", test_windows=len(test),
            test_units=len(units), test_subjects=int(units.subject.nunique()),
            test_set_sha256=test_set_fingerprint(test.meta), best_sha256=best_sha,
            probabilities_sha256=sha256_file(out / "test_probabilities.npy"), best_epoch=selected["best_epoch"],
            evaluated_utc=utc_now(), **summarize(units.label.to_numpy(), unit_probabilities, labels))
        write_json(out / "test_metrics.json", results[dataset])
        del test
    return results
