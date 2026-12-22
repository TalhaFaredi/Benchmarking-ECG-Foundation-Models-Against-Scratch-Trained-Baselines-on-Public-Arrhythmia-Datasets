"""Live progress of the study in a console window (read-only: open and close it any time).

    .venv\\Scripts\\python.exe -m study.monitor             # the full study (the pilot if no full run exists)
    .venv\\Scripts\\python.exe -m study.monitor pilot
    .venv\\Scripts\\python.exe -m study.monitor --once      # print one snapshot and exit

What it shows (refreshed every few seconds):
  * whether the runner is alive, how many of the jobs are done or failed, and a rough time estimate;
  * GPU utilization / memory / temperature (nvidia-smi) and system RAM;
  * what every worker is doing right now: job, phase, epoch, step, loss, best validation macro-F1;
  * a grid per seed: dataset x model, with the test macro-F1 of every finished fit;
  * the most recent events (epoch ends, selections, test results, failures).

The monitor only reads files under ``runs/<stage>/``. It never imports torch and
never touches the GPU, so it cannot slow down or change the training.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import psutil

from .common import CACHE_DIR, PROTOCOL, ROOT, RUNS_DIR, max_epochs_for, read_json

MODEL_SHORT = {"resnet": "ResNet", "resnet_transformer": "ResNet+Trf", "cnn_bigru": "CNN+BiGRU",
               "ecgfounder": "ECGFounder", "clef": "CLEF"}
DATASET_SHORT = {"mitdb": "MITDB", "svdb": "SVDB", "afdb": "AFDB", "ltafdb": "LTAFDB",
                 "icentia11k": "Icentia11k", "cinc2017": "CinC 2017"}
STALE_AFTER_SECONDS = 15 * 60           # no event for this long while "running" -> warning
COLORS = dict(green="\x1b[32m", yellow="\x1b[33m", red="\x1b[31m", dim="\x1b[90m", bold="\x1b[1m",
              cyan="\x1b[36m", reset="\x1b[0m")
USE_COLOR = True


def paint(text: str, color: str) -> str:
    return f"{COLORS[color]}{text}{COLORS['reset']}" if USE_COLOR else text


# --------------------------------------------------------------------------- reading run files
def job_keys(stage: str) -> list[tuple[int, str, str]]:
    # Same order and naming as study.training.Job / study.run.all_jobs (not imported: they import torch).
    seeds = [PROTOCOL["pilot"]["seed"]] if stage == "pilot" else PROTOCOL["seeds"]
    return [(s, d, m) for s in seeds for d in PROTOCOL["datasets"] for m in PROTOCOL["models"]]


def key_of(seed: int, dataset: str, model: str) -> str:
    return f"seed{seed}_{dataset}_{model}"


def folder_of(stage: str, seed: int, dataset: str, model: str) -> Path:
    return RUNS_DIR / stage / f"seed{seed}" / dataset / model


def safe_json(path: Path):
    try:
        return read_json(path)
    except (OSError, ValueError):
        return None


def epoch_caps(stage: str) -> dict[str, int]:
    """Maximum epochs of a fit per dataset (same rule as training.fit, from the cache manifests)."""
    if stage == "pilot":
        return {d: PROTOCOL["pilot"]["epochs"] for d in PROTOCOL["datasets"]}
    caps = {}
    for dataset in PROTOCOL["datasets"]:
        counts = read_json(CACHE_DIR / dataset / "manifest.json")["counts"]
        caps[dataset] = max_epochs_for(next(c["windows"] for c in counts if c["split"] == "train" and c["label"] == "ALL"))
    return caps


def age_seconds(utc_text: str | None) -> float | None:
    if not utc_text:
        return None
    return (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(utc_text)).total_seconds()


def duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    seconds = int(seconds)
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m" if seconds >= 3600 else f"{seconds // 60}m{seconds % 60:02d}s"


def tail_lines(path: Path, n: int, max_bytes: int = 131072) -> list[str]:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - max_bytes))
            text = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    lines = text.splitlines()
    return (lines[1:] if size > max_bytes else lines)[-n:]


def gpu_line() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,"
                              "temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        name, util, used, total, temp, power = [v.strip() for v in out.split(",")]
        return (f"GPU {name}: {util}% busy, memory {float(used) / 1024:.1f}/{float(total) / 1024:.1f} GiB, "
                f"{temp} C, {float(power):.0f} W")
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return "GPU: nvidia-smi not available"


def ram_line() -> str:
    m = psutil.virtual_memory()
    return f"RAM {(m.total - m.available) / 2**30:.1f}/{m.total / 2**30:.1f} GiB ({m.percent:.0f}%)"


# --------------------------------------------------------------------------- job states
@dataclass
class State:
    kind: str                       # done | failed | running | paused | queued
    cell: str                       # text for the grid
    epochs_done: int = 0
    test_macro_f1: float | None = None


def live_workers(stage: str) -> dict[str, dict]:
    """Status of every worker process that is still alive, keyed by the job it works on."""
    out = {}
    for path in (RUNS_DIR / stage / "status").glob("worker*.json"):
        status = safe_json(path)
        if status and status.get("job") and psutil.pid_exists(status["pid"]) and \
                status["phase"] not in ("done", "failed", "idle", "stopped"):
            out[status["job"]] = status
    return out


def job_state(stage: str, seed: int, dataset: str, model: str, running: dict[str, dict], max_epochs: int) -> State:
    folder = folder_of(stage, seed, dataset, model)
    metrics = safe_json(folder / "test_metrics.json")
    if metrics:
        return State("done", f"ok {metrics['macro_f1']:.3f}", max_epochs, metrics["macro_f1"])
    history = safe_json(folder / "history.json") or []
    status = running.get(key_of(seed, dataset, model))
    if status:
        phase, epoch = status["phase"], status.get("epoch") or 0
        if phase == "train" and status.get("steps"):
            cell = f"> e{epoch:02d}/{max_epochs} {100 * status['step'] // status['steps']:2d}%"
        elif phase in ("validate", "epoch_done"):
            cell = f"> e{epoch:02d}/{max_epochs} val"
        elif phase in ("test", "selected"):
            cell = "> testing"
        else:
            cell = f"> {phase[:9]}"
        return State("running", cell, len(history))
    if (folder / "FAILED.json").exists():
        return State("failed", "FAILED", len(history))
    if history:
        return State("paused", f"|| e{len(history):02d}/{max_epochs}", len(history))
    return State("queued", ".")


# --------------------------------------------------------------------------- screen sections
def header(stage: str, states: dict[str, State]) -> list[str]:
    folder = RUNS_DIR / stage
    runner = safe_json(folder / "status" / "runner.json")
    runner_age = age_seconds(runner["utc"]) if runner else None
    alive = bool(runner and runner_age is not None and runner_age < 90 and psutil.pid_exists(runner["pid"]))
    lock = safe_json(folder / "protocol_lock.json") if stage == "full" else None
    started = lock["created_utc"] if lock else None
    kinds = [s.kind for s in states.values()]
    done, failed, running = kinds.count("done"), kinds.count("failed"), kinds.count("running")
    if alive:
        state = paint("RUNNING", "green") + f" (runner pid {runner['pid']})"
    elif done == len(kinds):
        state = paint("FINISHED", "green")
    else:
        state = paint("NOT RUNNING", "red") + " (start 4_run_full_training.cmd to continue)" if stage == "full" \
            else paint("NOT RUNNING", "red")
    lines = [paint(f"ECG study progress: {stage} run", "bold") + "    " + time.strftime("%Y-%m-%d %H:%M:%S")
             + paint("    (refreshes automatically; closing this window does not stop training)", "dim"),
             f"Runner: {state}" + (f"   first started {started[:16].replace('T', ' ')} UTC" if started else ""),
             f"Jobs: {paint(f'{done}/{len(kinds)} done', 'green')}, {running} running, "
             + (paint(f"{failed} FAILED", "red") if failed else "0 failed")
             + f", {kinds.count('paused')} paused, {kinds.count('queued')} queued",
             gpu_line() + "    " + ram_line()]
    eta = estimate(stage, states)
    if eta:
        lines.append(eta)
    if (folder / "STOP").exists():
        lines.append(paint("STOP file present: workers stop after their current fit.", "yellow"))
    return lines


def estimate(stage: str, states: dict[str, State]) -> str | None:
    """Rough time left: pilot benchmark speeds, corrected by how long the finished fits really took."""
    benchmark = safe_json(RUNS_DIR / "pilot" / "benchmark.json")
    if stage != "full" or not benchmark:
        return None
    minutes = benchmark["estimate"]["minutes_per_epoch"]
    caps = epoch_caps(stage)
    done_actual = done_bound = left_bound = 0.0
    for seed, dataset, model in job_keys(stage):
        bound = minutes[f"{dataset}/{model}"] * 60 * caps[dataset]       # seconds, alone on the GPU, all epochs
        state = states[key_of(seed, dataset, model)]
        if state.kind == "done":
            selected = safe_json(folder_of(stage, seed, dataset, model) / "selected.json")
            if selected:
                done_actual += selected["train_seconds"] + selected["val_seconds"]
                done_bound += bound
        else:
            left_bound += bound * (1 - state.epochs_done / caps[dataset])
    if left_bound == 0:
        return None
    text = f"Time left: at most {left_bound / 3600:.1f} h if no fit stopped early"
    finished = sum(s.kind == "done" for s in states.values())
    if finished >= 3 and done_bound > 0:
        guess = done_actual / done_bound * left_bound / PROTOCOL["workers"]
        text += f"; rough estimate {guess / 3600:.1f} h (from {finished} finished fits)"
    return text


def worker_lines(stage: str) -> list[str]:
    lines = [paint("Workers", "bold")]
    for path in sorted((RUNS_DIR / stage / "status").glob("worker*.json")):
        s = safe_json(path)
        if not s:
            continue
        alive = psutil.pid_exists(s["pid"])
        age = age_seconds(s["utc"])
        parts = [f" w{s['worker']}", f"{s['phase']:<10}", f"{s.get('job') or '':<34}"]
        if s.get("epoch") is not None and s.get("max_epochs"):
            parts.append(f"epoch {s['epoch']}/{s['max_epochs']}")
        if s.get("steps"):
            parts.append(f"step {s['step']}/{s['steps']}")
        if s.get("loss") is not None:
            parts.append(f"loss {s['loss']:.4f}")
        if s.get("val_f1") is not None:
            parts.append(f"val F1 {s['val_f1']:.4f}")
        if s.get("best_val_f1") is not None:
            parts.append(f"best val F1 {s['best_val_f1']:.4f} (e{s.get('best_epoch')})")
        if s.get("test_macro_f1") is not None:
            parts.append(f"TEST macro-F1 {s['test_macro_f1']:.4f}")
        if s.get("reason"):
            parts.append(str(s["reason"])[:70])
        if s.get("job_elapsed_s") is not None and s["phase"] not in ("idle", "stopped"):
            parts.append(f"job {duration(s['job_elapsed_s'])}")
        line = "  ".join(parts)
        if not alive:
            line += paint("  [process ended]", "dim")
        elif age is not None and age > STALE_AFTER_SECONDS and s["phase"] not in ("idle", "stopped"):
            line += paint(f"  [no update for {duration(age)}]", "red")
        else:
            line += paint(f"  ({int(age or 0)} s ago)", "dim")
        lines.append(paint(line, "red") if s["phase"] == "failed" else line)
    if len(lines) == 1:
        lines.append(" (no worker has started yet)")
    return lines


def grid_lines(stage: str, states: dict[str, State]) -> list[str]:
    color = {"done": "green", "running": "yellow", "failed": "red", "paused": "cyan", "queued": "dim"}
    width = 13
    lines = []
    seeds = [PROTOCOL["pilot"]["seed"]] if stage == "pilot" else PROTOCOL["seeds"]
    for seed in seeds:
        lines.append(paint(f"seed {seed:<8}", "bold") + "".join(f"{MODEL_SHORT[m]:<{width}}" for m in PROTOCOL["models"]))
        for dataset in PROTOCOL["datasets"]:
            cells = []
            for model in PROTOCOL["models"]:
                state = states[key_of(seed, dataset, model)]
                cells.append(paint(f"{state.cell:<{width}}", color[state.kind]))
            lines.append(f"  {DATASET_SHORT[dataset]:<11}" + "".join(cells))
    lines.append(paint("ok x.xxx = finished, test macro-F1 | > = running (epoch, % of epoch) | || = paused, "
                       "resumes on restart | . = queued", "dim"))
    if stage == "pilot":
        lines.append(paint("Pilot numbers are not results (3 epochs of 8 steps, subsets of val/test).", "dim"))
    return lines


def event_lines(stage: str, n: int = 9) -> list[str]:
    events = []
    for path in (RUNS_DIR / stage / "events").glob("worker*.jsonl"):
        for line in tail_lines(path, 40):
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("phase") not in ("train", "loading", "validate"):
                events.append(event)
    events.sort(key=lambda e: e["utc"])
    out = [paint("Recent events", "bold")]
    skip = {"utc", "pid", "worker", "phase", "job", "seed", "dataset", "model", "job_elapsed_s", "max_epochs"}
    for e in events[-n:]:
        local = dt.datetime.fromisoformat(e["utc"]).astimezone().strftime("%H:%M:%S")
        detail = " ".join(f"{k}={v}" for k, v in e.items() if k not in skip and v is not None)
        line = f" {local} w{e['worker']} {e['phase']:<10} {e.get('job') or '':<34} {detail}"[:150]
        out.append(paint(line, "red") if e["phase"] == "failed" else line)
    if len(out) == 1:
        out.append(" (none yet)")
    return out


def render(stage: str) -> str:
    folder = RUNS_DIR / stage
    if not folder.exists():
        return f"No {stage} run has been started yet ({folder})."
    caps = epoch_caps(stage)
    running = live_workers(stage)
    states = {key_of(s, d, m): job_state(stage, s, d, m, running, caps[d]) for s, d, m in job_keys(stage)}
    logs = (folder / "logs").relative_to(ROOT)
    footer = [paint(f"Logs: {logs}\\worker*.log    Stop after the current fits: create "
                    f"{folder.relative_to(ROOT)}\\STOP    Close this window: Ctrl+C", "dim")]
    blocks = [header(stage, states), worker_lines(stage), grid_lines(stage, states), event_lines(stage), footer]
    return "\n\n".join("\n".join(block) for block in blocks)


def main() -> None:
    global USE_COLOR
    parser = argparse.ArgumentParser(description="Live progress of the ECG study (read-only).")
    parser.add_argument("stage", nargs="?", choices=("full", "pilot"), help="default: full, or pilot if no full run")
    parser.add_argument("--once", action="store_true", help="print one snapshot and exit")
    parser.add_argument("--every", type=float, default=5.0, help="refresh interval in seconds")
    parser.add_argument("--no-color", action="store_true")
    args = parser.parse_args()
    stage = args.stage or ("full" if (RUNS_DIR / "full").exists() else "pilot")
    USE_COLOR = not args.no_color and not args.once
    if args.once:
        print(render(stage))
        return
    os.system("")                       # enables ANSI escape sequences in the Windows console
    try:
        while True:
            screen = render(stage)
            print("\x1b[H\x1b[J" + screen, flush=True)
            time.sleep(args.every)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
