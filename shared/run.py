"""Run the shared-model pilot and the full run on the GPU.

    .venv\\Scripts\\python.exe -m shared.run pilot   # every model for 3 tiny epochs, with output checks
    .venv\\Scripts\\python.exe -m shared.run full    # 5 models x 3 seeds; resumes unfinished fits

Same organization as ``study/run.py``: two GPU workers claim jobs, the full run starts only after a
pilot with exactly the current code and data, the code is locked by SHA-256, and an interrupted fit
resumes from its last completed epoch. The full run also requires the code and data to be those of the
finished separate-model study, so that both can be compared.
To stop after the current fits, create the file ``runs/shared/STOP``.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import traceback

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")     # required for deterministic cuBLAS

import numpy as np

from study.common import ROOT, RUNS_DIR, exit_process, read_json, sha256_file, utc_now, write_json
from study.models import is_pretrained
from study.run import (MAX_WORKER_RESTARTS, STATUS_LINE_EVERY_SECONDS, Reporter, Tee, claim, data_fingerprint,
                       environment, keep_computer_awake, preferred_order, single_runner)

from .common import DATASETS, FULL, PILOT, SHARED, all_jobs, job_done, job_failed, shared_code_fingerprint


def say(*text) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *text, flush=True)


# =========================================================================== worker side
def next_job(stage: str, worker: int):
    for job in preferred_order(all_jobs(stage), worker):          # worker 0: foundation models first
        if not job_done(job, stage):
            handle = claim(job, stage, worker)
            if handle is not None:
                return job, handle
    return None, None


def worker_main(stage: str, worker: int) -> int:
    """Exit codes: 0 = nothing left (or STOP), 1 = a job failed, 2 = locked code changed."""
    from .evaluate import evaluate_fit
    from .training import fit
    folder = RUNS_DIR / stage
    lock = read_json(folder / "protocol_lock.json") if stage == FULL else None
    report = Reporter(stage, worker)
    while True:
        report.job = None
        if (folder / "STOP").exists():
            report("stopped", reason="STOP file present")
            return 0
        if lock is not None and shared_code_fingerprint() != lock["code"]:
            (folder / "STOP").write_text(f"worker {worker}: a locked code file changed\n", encoding="utf-8")
            report("failed", reason="a locked code file changed during the run; restore it or start a new run")
            return 2
        job, handle = next_job(stage, worker)
        if job is None:
            report("idle", reason="no job left to claim")
            return 0
        report.job, report.started = job, time.time()
        try:
            (job.folder(stage) / "FAILED.json").unlink(missing_ok=True)
            report("start")
            selected = fit(job, stage, report)
            report("selected", best_epoch=selected["best_epoch"], best_val_f1=round(selected["best_val_macro_f1"], 4),
                   epochs_run=selected["epochs_run"])
            results = evaluate_fit(job, stage, report)
            report("done", best_epoch=selected["best_epoch"],
                   mean_test_macro_f1=round(float(np.mean([r["macro_f1"] for r in results.values()])), 4))
        except Exception as error:  # noqa: BLE001 - record the failure; the runner restarts this worker
            text = traceback.format_exc()
            write_json(job.folder(stage) / "FAILED.json", dict(utc=utc_now(), worker=worker, error=repr(error),
                                                               traceback=text))
            report("failed", reason=f"{type(error).__name__}: {error}")
            print(text, flush=True)
            return 1
        finally:
            os.close(handle)


# =========================================================================== runner side
def release_stale_claims(stage: str) -> None:
    finished = {j.key for j in all_jobs(stage) if job_done(j, stage)}
    for path in (RUNS_DIR / stage / "claims").glob("*.claim"):
        if path.stem not in finished:
            try:
                path.unlink()
            except PermissionError:
                sys.exit(f"{path} is held by a worker that is still running. Stop it before starting a new runner.")


def start_worker(stage: str, worker: int):
    path = RUNS_DIR / stage / "logs" / f"worker{worker}.log"
    log = path.open("a", encoding="utf-8")
    log.write(f"\n===== {utc_now()} worker {worker} started =====\n")
    log.flush()
    env = dict(os.environ, PYTHONUTF8="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    process = subprocess.Popen([sys.executable, "-u", "-m", "shared.run", "worker", "--stage", stage, "--worker",
                                str(worker)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    say(f"worker {worker} started (pid {process.pid}), log: {path.relative_to(ROOT)}")
    return process, log


def status_line(stage: str) -> str:
    jobs = all_jobs(stage)
    parts = [f"{sum(job_done(j, stage) for j in jobs)}/{len(jobs)} fits done"]
    failed = [j.key for j in jobs if job_failed(j, stage)]
    if failed:
        parts.append(f"FAILED: {failed}")
    for path in sorted((RUNS_DIR / stage / "status").glob("worker*.json")):
        try:
            s = read_json(path)
        except (OSError, ValueError):
            continue
        where = f"epoch {s['epoch']}/{s.get('max_epochs', '?')}" if s.get("epoch") is not None else ""
        parts.append(f"w{s['worker']}: {s['phase']} {s.get('job') or ''} {where}".strip())
    return " | ".join(parts)


def run_workers(stage: str) -> None:
    folder, count = RUNS_DIR / stage, SHARED["workers"]
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    release_stale_claims(stage)
    processes, restarts, last_line = [], [0] * count, 0.0
    for worker in range(count):
        processes.append(start_worker(stage, worker))
        if worker < count - 1:
            time.sleep(20)
    while True:
        alive = False
        for worker, (process, log) in enumerate(processes):
            code = process.poll()
            if code is None:
                alive = True
                continue
            left = [j for j in all_jobs(stage) if not job_done(j, stage)
                    and not (folder / "claims" / f"{j.key}.claim").exists()]
            if left and code != 2 and restarts[worker] < MAX_WORKER_RESTARTS and not (folder / "STOP").exists():
                restarts[worker] += 1
                log.close()
                say(f"worker {worker} ended (exit code {code}), {len(left)} unclaimed fits left; "
                    f"restart {restarts[worker]}/{MAX_WORKER_RESTARTS}")
                processes[worker] = start_worker(stage, worker)
                alive = True
        write_json(folder / "status" / "runner.json", dict(utc=utc_now(), pid=os.getpid(), stage=stage, alive=alive))
        if not alive:
            break
        if time.time() - last_line >= STATUS_LINE_EVERY_SECONDS:
            say(status_line(stage))
            last_line = time.time()
        time.sleep(10)
    for _, log in processes:
        log.close()
    say("all workers finished:", status_line(stage))


# --------------------------------------------------------------------------- pilot
def check_pilot() -> list[str]:
    """Problems in the pilot outputs (an empty list means the pilot passed)."""
    from study.datasets import SPECS
    problems, test_sets = [], {}
    for job in all_jobs(PILOT):
        folder = job.folder(PILOT)
        if not job_done(job, PILOT):
            failed = folder / "FAILED.json"
            problems.append(f"{job.key}: {read_json(failed)['error'] if failed.exists() else 'not run'}")
            continue
        config, history = read_json(folder / "config.json"), read_json(folder / "history.json")
        if [h["backbone_frozen"] for h in history] != [is_pretrained(job.model) and e == 1 for e in (1, 2, 3)]:
            problems.append(f"{job.key}: unexpected backbone freezing schedule")
        if any(not np.isfinite([h["train_loss"], h["val_macro_f1"], h["max_grad_norm"]]).all() for h in history):
            problems.append(f"{job.key}: non-finite loss, score or gradient")
        if config["leads"] != {d: SPECS[d].channels for d in DATASETS}:
            problems.append(f"{job.key}: wrong leads {config['leads']}")
        if read_json(folder / "selected.json")["best_sha256"] != sha256_file(folder / "best.pt"):
            problems.append(f"{job.key}: best.pt does not match selected.json")
        for d in DATASETS:
            test_sets.setdefault(d, set()).add(read_json(folder / d / "test_metrics.json")["test_set_sha256"])
    return problems + [f"{d}: different test windows" for d, s in test_sets.items() if len(s) != 1]


def run_pilot() -> int:
    folder = RUNS_DIR / PILOT
    for path in folder.iterdir():                                 # a pilot always starts from nothing
        if path.name != "runner.lock":
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    fingerprint = dict(code=shared_code_fingerprint(), data=data_fingerprint())
    run_workers(PILOT)
    problems = check_pilot()
    if problems:
        say("SHARED PILOT FAILED:\n  " + "\n  ".join(problems))
        return 1
    write_json(folder / "PASSED.json", dict(utc=utc_now(), fits=len(all_jobs(PILOT)), **fingerprint))
    say("SHARED PILOT PASSED")
    return 0


# --------------------------------------------------------------------------- full run
def run_full() -> int:
    folder, passed = RUNS_DIR / FULL, RUNS_DIR / PILOT / "PASSED.json"
    if not passed.exists():
        sys.exit("The shared pilot has not passed. Run it first: python -m shared.run pilot")
    fingerprint = dict(code=shared_code_fingerprint(), data=data_fingerprint())
    receipt, separate = read_json(passed), read_json(RUNS_DIR / "full" / "protocol_lock.json")
    if any(fingerprint[part] != receipt[part] for part in ("code", "data")):
        sys.exit("Code or data changed since the shared pilot passed. Run the pilot again.")
    if separate["data"] != fingerprint["data"] or not separate["code"].items() <= fingerprint["code"].items():
        sys.exit("The code or data of study/ differ from those of the finished separate-model run.")
    lock_path = folder / "protocol_lock.json"
    if lock_path.exists():
        previous = read_json(lock_path)
        if any(previous[part] != fingerprint[part] for part in ("code", "data")):
            sys.exit(f"{lock_path} was written by different code or data. Rename runs/shared and start again.")
    else:
        write_json(lock_path, dict(created_utc=utc_now(), **fingerprint, protocol=SHARED, environment=environment()))
    (folder / "STOP").unlink(missing_ok=True)
    run_workers(FULL)
    jobs = all_jobs(FULL)
    done = sum(job_done(j, FULL) for j in jobs)
    if done:
        try:
            from .report import build_report
            build_report()
        except Exception:  # noqa: BLE001 - can be rebuilt any time: python -m shared.report
            traceback.print_exc()
    say(f"shared models: {done}/{len(jobs)} fits done")
    return 0 if done == len(jobs) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("pilot", "full", "worker"))
    parser.add_argument("--stage", choices=(PILOT, FULL), help="worker only")
    parser.add_argument("--worker", type=int, default=0, help="worker only")
    args = parser.parse_args()
    try:
        if args.command == "worker":
            code = worker_main(args.stage, args.worker)
        else:
            stage = PILOT if args.command == "pilot" else FULL
            (ROOT / "logs").mkdir(exist_ok=True)
            log = (ROOT / "logs" / f"{stage}_runner.log").open("a", encoding="utf-8")
            sys.stdout, sys.stderr = Tee(sys.__stdout__, log), Tee(sys.__stderr__, log)
            print(f"\n===== {utc_now()} {stage} runner started (pid {os.getpid()}) =====", flush=True)
            with single_runner(RUNS_DIR / stage):
                keep_computer_awake()
                code = run_pilot() if stage == PILOT else run_full()
    except SystemExit as refused:
        if isinstance(refused.code, str):
            print(refused.code, file=sys.stderr, flush=True)
        code = refused.code if isinstance(refused.code, int) else 1
    except Exception:  # noqa: BLE001 - show the error, then end with a proper exit code
        traceback.print_exc()
        code = 1
    exit_process(code)


if __name__ == "__main__":
    main()
