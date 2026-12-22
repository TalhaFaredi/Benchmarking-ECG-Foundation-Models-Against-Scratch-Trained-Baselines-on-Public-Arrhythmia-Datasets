"""CPU verification of the published study, without reading ECG waveforms or loading PyTorch."""

from __future__ import annotations

import argparse
import csv
from collections import Counter

import numpy as np
import pandas as pd

from shared.common import shared_code_fingerprint
from study.common import PROTOCOL, ROOT, code_fingerprint, labels_of, read_json, sha256_bytes, sha256_file
from study.metrics import scored_units, summarize


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_locks() -> dict[str, pd.DataFrame]:
    separate = read_json(ROOT / "runs/full/protocol_lock.json")
    shared = read_json(ROOT / "runs/shared/protocol_lock.json")
    require(separate["code"] == code_fingerprint(), "Separate code lock mismatch")
    require(shared["code"] == shared_code_fingerprint(), "Shared code lock mismatch")
    require(shared["data"] == separate["data"], "Experiment data locks differ")
    test_meta = {}
    for dataset in PROTOCOL["datasets"]:
        folder = ROOT / "cache" / dataset
        manifest_path = folder / "manifest.json"
        key = manifest_path.relative_to(ROOT).as_posix()
        require(sha256_file(manifest_path) == separate["data"][key], f"{dataset}: manifest mismatch")
        manifest = read_json(manifest_path)
        for name in ("windows.csv", "records.csv", "excluded.csv"):
            require(sha256_file(folder / name) == manifest["files"][name], f"{dataset}/{name}: hash mismatch")
        frame = pd.read_csv(folder / "windows.csv", dtype={"subject": str, "record": str}, keep_default_na=False)
        test_meta[dataset] = frame[frame.split == "test"].reset_index(drop=True)
        require(frame.groupby("subject").split.nunique().max() == 1, f"{dataset}: subject appears in multiple splits")
    print("Verified locked source and six dataset manifests.")
    return test_meta


def verify_checkpoints(verify_weights: bool) -> dict[str, str]:
    with (ROOT / "checkpoint_manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    counts = Counter(row["experiment"] for row in rows)
    require(counts == {"released": 2, "separate": 90, "shared": 15, "pilot": 30, "shared_pilot": 5},
            f"Unexpected checkpoint inventory: {counts}")
    inventory = {}
    for row in rows:
        relative = row["path"]
        path = ROOT / relative
        require(relative not in inventory and path.is_file(), f"Missing or repeated checkpoint: {relative}")
        expected = row["sha256"]
        if row["experiment"] == "released":
            key = "ecgfounder" if path.suffix == ".pth" else "clef"
            source = read_json(path.parent / f"{key}.json")
            require(source["sha256"] == expected, f"{relative}: upstream hash mismatch")
        else:
            selected = read_json(path.parent / "selected.json")
            require(selected["best_sha256"] == expected, f"{relative}: selection hash mismatch")
        if verify_weights:
            require(path.stat().st_size == int(row["bytes"]), f"{relative}: size mismatch; download with Git LFS")
            require(sha256_file(path) == expected, f"{relative}: binary hash mismatch")
        inventory[relative] = expected
    print(f"Verified {len(inventory)} checkpoint references" +
          (" and binary hashes." if verify_weights else ". Use --weights to check binary hashes."))
    return inventory


def verify_predictions(test_meta: dict[str, pd.DataFrame], inventory: dict[str, str]) -> None:
    count = 0
    for dataset, meta in test_meta.items():
        columns = meta[["row", "subject", "record", "start", "label"]].to_csv(index=False, lineterminator="\n")
        fingerprint = sha256_bytes(columns.encode("utf-8"))
        labels = labels_of(dataset)
        for seed in PROTOCOL["seeds"]:
            for model in PROTOCOL["models"]:
                separate = ROOT / "runs/full" / f"seed{seed}" / dataset / model
                shared = ROOT / "runs/shared" / f"seed{seed}" / model
                for folder, checkpoint in ((separate, separate / "best.pt"), (shared / dataset, shared / "best.pt")):
                    metrics = read_json(folder / "test_metrics.json")
                    require(metrics["test_set_sha256"] == fingerprint, f"{folder}: different test windows")
                    require(metrics["best_sha256"] == inventory[checkpoint.relative_to(ROOT).as_posix()],
                            f"{folder}: evaluation checkpoint mismatch")
                    probability_path = folder / "test_probabilities.npy"
                    require(sha256_file(probability_path) == metrics["probabilities_sha256"],
                            f"{folder}: probability hash mismatch")
                    p = np.load(probability_path, allow_pickle=False)
                    require(p.shape == (len(meta), len(labels)) and np.isfinite(p).all()
                            and np.allclose(p.sum(1), 1, atol=1e-6), f"{folder}: invalid probabilities")
                    units, probabilities = scored_units(meta, p, dataset)
                    recomputed = summarize(units.label.to_numpy(), probabilities, labels)
                    require(recomputed["confusion"] == metrics["confusion"], f"{folder}: confusion matrix mismatch")
                    for name in ("accuracy", "macro_f1", "balanced_accuracy", "macro_auroc", "macro_auprc"):
                        expected, actual = metrics[name], recomputed[name]
                        require((actual is None and expected is None) or
                                (actual is not None and expected is not None and abs(actual - expected) < 1e-9),
                                f"{folder}: {name} mismatch (recorded {expected}, recomputed {actual})")
                    count += 1
        print(f"Verified {dataset}: 30 final evaluations.")
    require(count == 180, f"Expected 180 final evaluations, found {count}")
    print("All 180 final evaluations match saved probabilities and locked test sets.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", action="store_true", help="Also hash all 142 downloaded weight files")
    args = parser.parse_args()
    test_meta = verify_locks()
    inventory = verify_checkpoints(args.weights)
    verify_predictions(test_meta, inventory)


if __name__ == "__main__":
    main()
