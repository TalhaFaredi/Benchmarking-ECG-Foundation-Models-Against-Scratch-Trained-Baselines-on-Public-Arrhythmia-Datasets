"""Build the preprocessed 10 s window cache for every dataset.

    .venv\\Scripts\\python.exe -m study.prepare            # all datasets
    .venv\\Scripts\\python.exe -m study.prepare mitdb svdb # some datasets

For each dataset this writes ``cache/<dataset>/``:

    windows.csv    one row per model input: subject, split, record, start sample,
                   label, and the facts behind the label (beat symbol, AF fraction ...)
    x250.npy       float16 (windows, channels, 2500): inputs of the 250 Hz models
    x500.npy       float16 (windows, channels, 5000): inputs of the 500 Hz models
    records.csv    every recording used, its leads, length and the SHA-256 of its files
    excluded.csv   every candidate window that was removed, with the reason
    manifest.json  counts per split and class, preprocessing settings, file hashes

Row i of x250.npy and of x500.npy is the same 10 s of the same record, so every
model is trained and tested on exactly the same windows. Records are processed
in parallel on all CPU cores; each worker writes its rows straight into the
memory-mapped output arrays.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (CACHE_DIR, DATA_DIR, PROTOCOL, code_fingerprint, labels_of, read_json, sha256_file,
                     utc_now, write_json)
from .datasets import PARTS, SPECS, SPLIT_CORRECTIONS, cap_training_windows, index_unit, load_splits, unit_jobs

RATES = sorted(set(PROTOCOL["model_input_hz"].values()))          # [250, 500]
OPTIONAL_COLUMNS = {"beat_sample": -1, "beat_symbol": "", "af_fraction": -1.0, "annotated_fraction": -1.0,
                    "crop_index": -1, "n_crops": -1, "excluded": ""}


def log(*parts) -> None:
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def workers_for(dataset: str) -> int:
    """Use all cores, but fewer for very long records (a 26 h LTAFDB record needs ~1.2 GB)."""
    cores = os.cpu_count() or 8
    return max(1, min(cores - 2, 14 if dataset == "ltafdb" else 32))


# --------------------------------------------------------------------------- step 1: index
def build_index(dataset: str, splits: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Candidate windows -> (kept rows, excluded rows, counts before the training cap)."""
    jobs = unit_jobs(dataset, splits)
    with ProcessPoolExecutor(workers_for(dataset)) as pool:
        rows = [row for unit in pool.map(index_unit, jobs, chunksize=max(1, len(jobs) // 256)) for row in unit]
    frame = pd.DataFrame(rows)
    for column, default in OPTIONAL_COLUMNS.items():
        frame[column] = frame[column].fillna(default) if column in frame else default
    names = labels_of(dataset)
    frame["label_name"] = [names[i] for i in frame.label]

    excluded = frame[frame.excluded != ""].copy()
    frame = frame[frame.excluded == ""].copy()
    before_cap = frame.groupby(["split", "label_name"]).size().to_dict()

    cap = PROTOCOL["training_window_cap_per_subject"].get(dataset)
    if cap:
        train = frame[frame.split == "train"]
        kept = [pd.DataFrame(cap_training_windows(group.to_dict("records"), cap, dataset, subject))
                for subject, group in train.groupby("subject", sort=True)]
        frame = pd.concat([*kept, frame[frame.split != "train"]], ignore_index=True)

    order = {p: i for i, p in enumerate(PARTS)}
    frame["_part"] = frame.split.map(order)
    frame = frame.sort_values(["_part", "subject", "record", "start"], kind="stable").drop(columns="_part")
    frame = frame.reset_index(drop=True)
    return frame, excluded, {f"{s}/{l}": int(n) for (s, l), n in before_cap.items()}


# --------------------------------------------------------------------------- step 2: signals
def _record_files(record_path: Path) -> dict[str, str]:
    files = sorted(p for p in record_path.parent.glob(record_path.name + ".*")
                   if p.suffix in (".hea", ".dat", ".mat", ".atr"))
    return {p.name: sha256_file(p) for p in files}


def _process_record(args) -> dict:
    """Filter one record, compute all its windows at every rate, write them in place."""
    from .signals import bandpass, process_windows, read_record
    dataset, record, rows, starts, lengths, outputs = args
    path = DATA_DIR / record
    signal, missing, fs, leads = read_record(str(path), dataset)
    filtered = bandpass(signal, fs)
    del signal
    values, zeroed, reasons = process_windows(filtered, missing, fs, starts, lengths, RATES)
    for rate in RATES:
        array = np.load(outputs[rate], mmap_mode="r+")
        array[rows] = values[rate].astype(np.float16)
        array.flush()
        del array
    return dict(record=record, rows=rows, zeroed=zeroed, reasons=reasons, fs=fs, leads=leads,
                n_samples=int(len(filtered)), missing_samples=int(missing.sum()), files=_record_files(path))


def compute_signals(dataset: str, frame: pd.DataFrame, folder: Path) -> tuple[list[dict], dict[int, Path]]:
    channels = SPECS[dataset].channels
    seconds = PROTOCOL["window_seconds"]
    outputs = {}
    for rate in RATES:
        outputs[rate] = folder / f"x{rate}.partial.npy"
        np.lib.format.open_memmap(outputs[rate], mode="w+", dtype=np.float16,
                                  shape=(len(frame), channels, rate * seconds)).flush()
    jobs = [(dataset, record, group.index.to_numpy(), group.start.to_numpy(), group.length.to_numpy(), outputs)
            for record, group in frame.groupby("record", sort=True)]
    results = []
    with ProcessPoolExecutor(workers_for(dataset)) as pool:
        for i, result in enumerate(pool.map(_process_record, jobs, chunksize=max(1, len(jobs) // 400)), 1):
            results.append(result)
            if i % max(1, len(jobs) // 10) == 0 or i == len(jobs):
                log(f"  {dataset}: signals {i}/{len(jobs)} records")
    return results, outputs


# --------------------------------------------------------------------------- step 3: finalize
def _compact(source: Path, target: Path, keep: np.ndarray) -> None:
    """Copy the kept rows into the final array (only needed if a window was excluded)."""
    data = np.load(source, mmap_mode="r")
    if keep.all():
        del data
        os.replace(source, target)
        return
    out = np.lib.format.open_memmap(target, mode="w+", dtype=data.dtype, shape=(int(keep.sum()), *data.shape[1:]))
    position = 0
    for begin in range(0, len(keep), 8192):
        block = data[begin:begin + 8192][keep[begin:begin + 8192]]
        out[position:position + len(block)] = block
        position += len(block)
    out.flush()
    del out, data
    source.unlink()


def counts_table(frame: pd.DataFrame, dataset: str) -> list[dict]:
    """Windows, subjects and records per split and class (the denominators of every metric)."""
    out = []
    for part in PARTS:
        subset = frame[frame.split == part]
        for name in [*labels_of(dataset), "ALL"]:
            rows = subset if name == "ALL" else subset[subset.label_name == name]
            out.append(dict(dataset=dataset, split=part, label=name, windows=len(rows),
                            subjects=int(rows.subject.nunique()), records=int(rows.record.nunique()),
                            scored_units=int(rows.subject.nunique()) if dataset == "cinc2017" else len(rows)))
    return out


def prepare_dataset(dataset: str, splits: dict) -> None:
    folder = CACHE_DIR / dataset
    manifest_path = folder / "manifest.json"
    if manifest_path.exists():
        verify_cache(dataset)
        log(f"{dataset}: cache already complete and verified")
        return
    folder.mkdir(parents=True, exist_ok=True)
    started = time.time()
    log(f"{dataset}: indexing windows")
    frame, annotation_excluded, before_cap = build_index(dataset, splits)
    log(f"{dataset}: {len(frame):,} windows to compute ({len(annotation_excluded):,} excluded by the annotation rule)")

    results, partial = compute_signals(dataset, frame, folder)
    zeroed = np.zeros((len(frame), SPECS[dataset].channels), dtype=bool)
    reason = np.array([""] * len(frame), dtype=object)
    records = []
    for r in results:
        zeroed[r["rows"]] = r["zeroed"]
        reason[r["rows"]] = r["reasons"]
        records.append(r)
    frame["zeroed_channels"] = [";".join(str(c) for c in np.flatnonzero(z)) for z in zeroed]
    split_of = frame.groupby("record").split.first()
    subject_of = frame.groupby("record").subject.first()
    keep = reason == ""
    quality_excluded = frame[~keep].assign(excluded=reason[~keep])
    for rate in RATES:
        _compact(partial[rate], folder / f"x{rate}.npy", keep)
    frame = frame[keep].reset_index(drop=True)
    frame.insert(0, "row", np.arange(len(frame)))

    # ---- write tables
    columns = ["row", "dataset", "split", "subject", "record", "start", "length", "native_hz", "label",
               "label_name", "beat_sample", "beat_symbol", "af_fraction", "annotated_fraction",
               "crop_index", "n_crops", "zeroed_channels"]
    frame[columns].to_csv(folder / "windows.csv", index=False, lineterminator="\n")
    excluded = pd.concat([annotation_excluded, quality_excluded], ignore_index=True)
    excluded[["dataset", "split", "subject", "record", "start", "length", "label_name", "excluded"]].to_csv(
        folder / "excluded.csv", index=False, lineterminator="\n")
    kept_per_record = frame.groupby("record").size()
    record_rows = []
    for r in sorted(records, key=lambda r: r["record"]):
        record_rows.append(dict(record=r["record"], subject=subject_of.get(r["record"], ""),
                                split=split_of.get(r["record"], ""), fs=r["fs"], n_samples=r["n_samples"],
                                hours=round(r["n_samples"] / r["fs"] / 3600, 4), leads="|".join(r["leads"]),
                                windows=int(kept_per_record.get(r["record"], 0)),
                                missing_samples=r["missing_samples"],
                                files=";".join(f"{name}={digest}" for name, digest in r["files"].items())))
    pd.DataFrame(record_rows).to_csv(folder / "records.csv", index=False, lineterminator="\n")

    # ---- manifest
    spec = SPECS[dataset]
    shapes = {f"x{rate}.npy": list(np.load(folder / f"x{rate}.npy", mmap_mode="r").shape) for rate in RATES}
    manifest = dict(
        dataset=dataset, title=spec.title, physionet=spec.physionet, task=spec.task,
        labels=labels_of(dataset), channels=spec.channels, native_hz=spec.native_hz, leads=spec.leads,
        subject_unit=spec.subject_unit, split_rule=spec.split_rule, notes=list(spec.notes),
        split_corrections=SPLIT_CORRECTIONS.get(dataset, {}),
        subjects={p: sorted(frame[frame.split == p].subject.unique().tolist()) for p in PARTS},
        counts=counts_table(frame, dataset),
        candidate_windows_before_training_cap=before_cap,
        training_cap_per_subject=PROTOCOL["training_window_cap_per_subject"].get(dataset),
        excluded=dict(Counter(excluded.excluded)),
        windows_with_a_zeroed_channel=int((frame.zeroed_channels != "").sum()),
        preprocessing=PROTOCOL["preprocessing"], window_seconds=PROTOCOL["window_seconds"],
        rates=RATES, shapes=shapes,
        files={name: sha256_file(folder / name) for name in
               ["windows.csv", "records.csv", "excluded.csv", *[f"x{rate}.npy" for rate in RATES]]},
        code=code_fingerprint(), created_utc=utc_now(), seconds=round(time.time() - started, 1),
    )
    write_json(manifest_path, manifest)
    log(f"{dataset}: done in {manifest['seconds']:.0f}s -> {len(frame):,} windows, excluded {manifest['excluded']}")


def verify_cache(dataset: str) -> dict:
    """Re-hash every cache file against its manifest. Raises on any difference."""
    folder = CACHE_DIR / dataset
    manifest = read_json(folder / "manifest.json")
    for name, digest in manifest["files"].items():
        if sha256_file(folder / name) != digest:
            raise ValueError(f"{folder / name} differs from its manifest; delete {folder} and prepare again")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="*", default=PROTOCOL["datasets"])
    args = parser.parse_args()
    splits = load_splits()
    for dataset in args.datasets:
        if dataset not in SPECS:
            sys.exit(f"Unknown dataset {dataset}")
        prepare_dataset(dataset, splits)
    summary = {d: read_json(CACHE_DIR / d / "manifest.json")["counts"]
               for d in PROTOCOL["datasets"] if (CACHE_DIR / d / "manifest.json").exists()}
    write_json(CACHE_DIR / "summary.json", summary)
    log("all requested datasets are prepared")


if __name__ == "__main__":
    main()
