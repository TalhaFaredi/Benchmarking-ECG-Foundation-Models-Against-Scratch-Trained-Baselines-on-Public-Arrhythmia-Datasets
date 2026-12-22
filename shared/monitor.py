"""Progress window of the shared-model run (read-only).

    .venv\\Scripts\\python.exe -m shared.monitor [--once] [--every 5]
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import time

from study.common import PROTOCOL, RUNS_DIR, read_json

from .common import DATASETS, FULL, MODELS, PRETRAINED_MODELS, SHARED, all_jobs, job_done, job_failed

MODEL_NAMES = {"resnet": "ResNet", "resnet_transformer": "ResNet+Transf.", "cnn_bigru": "CNN+BiGRU",
               "ecgfounder": "ECGFounder", "clef": "CLEF"}
DATASET_NAMES = {"mitdb": "MITDB", "svdb": "SVDB", "afdb": "AFDB", "ltafdb": "LTAFDB", "icentia11k": "Icentia11k",
                 "cinc2017": "CinC2017"}


def load(path):
    try:
        return read_json(path)
    except (OSError, ValueError):
        return None


def age(utc: str) -> float:
    return (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(utc)).total_seconds()


def gpu_line() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        use, used, total, celsius = (float(v) for v in out.split(","))
        return f"GPU {use:.0f}% busy, memory {used / 1024:.1f}/{total / 1024:.0f} GiB, {celsius:.0f} C"
    except (OSError, ValueError, subprocess.SubprocessError):
        return "GPU: n/a"


def time_left(jobs) -> str:
    """Upper bound from the measured minutes per epoch: all fits run to 30 epochs, workers in parallel."""
    minutes: dict[str, float] = {}
    for job in jobs:
        history = [h for h in load(job.folder(FULL) / "history.json") or [] if not h["backbone_frozen"]]
        if history:
            minutes[job.model] = sum(h["train_seconds"] + h["val_seconds"] for h in history) / len(history) / 60
    if set(minutes) != set(MODELS):
        return "Time left: shown once every model has finished an epoch"
    total = 0.0
    for job in jobs:
        if not job_done(job, FULL) and not (job.folder(FULL) / "selected.json").exists():
            total += minutes[job.model] * (SHARED["max_epochs"] - len(load(job.folder(FULL) / "history.json") or []))
    return f"Time left: at most about {total / 60 / SHARED['workers']:.1f} h if no fit stops early"


def view() -> str:
    folder, jobs = RUNS_DIR / FULL, all_jobs(FULL)
    done, failed = [j for j in jobs if job_done(j, FULL)], [j for j in jobs if job_failed(j, FULL)]
    runner = load(folder / "status" / "runner.json")
    if runner is None:
        state = "NOT STARTED (7_run_shared_training.cmd)"
    elif len(done) == len(jobs) and not runner["alive"]:
        state = "FINISHED - results: results_shared\\RESULTS_SHARED.md"
    elif runner["alive"] and age(runner["utc"]) < 60:
        state = "RUNNING"
    else:
        state = "STOPPED - start 7_run_shared_training.cmd again to resume"
    lines = [f"SHARED MODELS (one model for all 6 datasets)    {time.strftime('%Y-%m-%d %H:%M:%S')}",
             f"Training: {state}", f"Fits: {len(done)}/{len(jobs)} done, {len(failed)} failed    {gpu_line()}",
             time_left(jobs), "", "Now running"]
    running = {}
    for path in sorted((folder / "status").glob("worker*.json")):
        s = load(path)
        if s is None:
            continue
        if s.get("job"):
            running[s["job"]] = s
        detail = f"epoch {s['epoch']}/{s.get('max_epochs', '?')}" if s.get("epoch") else ""
        if s["phase"] == "train":
            detail += f"  step {s['step']}/{s['steps']}  loss {s['loss']:.4f}  best mean val F1 {s.get('best_val_f1')}"
        lines.append(f"  w{s['worker']}  {s['phase']:<10} {s.get('job') or s.get('reason') or '':<36} {detail}"
                     f"  {s.get('loading') or s.get('testing') or ''}  ({age(s['utc']):.0f} s ago)")
    lines += ["", "Test macro-F1 of finished fits (validation macro-F1 of the best epoch so far in brackets)",
              f"  {'seed':<5}{'model':<16}" + "".join(f"{DATASET_NAMES[d]:>12}" for d in DATASETS) + f"{'mean':>9}  state"]
    for job in jobs:
        out, selected = job.folder(FULL), None
        if job in done:
            f1 = [read_json(out / d / "test_metrics.json")["macro_f1"] for d in DATASETS]
            cells, mean, status = [f"{v:.3f}" for v in f1], f"{sum(f1) / len(f1):.3f}", "done"
        else:
            history = load(out / "history.json")
            status = "FAILED" if job in failed else "queued"
            cells, mean = ["."] * len(DATASETS), "."
            if history:
                best = history[history[-1]["best_epoch"] - 1]
                cells = [f"({best['val_macro_f1_per_dataset'][d]:.3f})" for d in DATASETS]
                mean, status = f"({best['val_macro_f1']:.3f})", f"epoch {len(history)} finished"
            if job.key in running and job not in failed:
                status = "running, " + status if history else "running"
        lines.append(f"  {job.seed:<5}{MODEL_NAMES[job.model]:<16}" + "".join(f"{c:>12}" for c in cells)
                     + f"{mean:>9}  {status}")
    return "\n".join(lines + ["", "Closing this window does NOT stop training. Logs: runs\\shared\\logs"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--every", type=float, default=5.0)
    args = parser.parse_args()
    while True:
        text = view()
        if args.once:
            print(text)
            return
        os.system("cls" if os.name == "nt" else "clear")
        print(text, flush=True)
        time.sleep(args.every)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
