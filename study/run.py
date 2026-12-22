"""Run the pilot and the locked full study on the GPU.

    .venv\\Scripts\\python.exe -m study.run pilot   # every dataset x model: 3 tiny epochs, then a GPU benchmark
    .venv\\Scripts\\python.exe -m study.run full    # the study: every seed x dataset x model

How a run is organized
----------------------
* A *job* is one (seed, dataset, model). It trains, selects the epoch with the
  best validation macro-F1, then evaluates the test split once. Everything of a
  job, including its weights (``best.pt``), is in
  ``runs/<stage>/seed<S>/<dataset>/<model>/``.
* ``full`` starts ``workers`` GPU processes (protocol.json: 2). A worker takes a
  job by creating ``claims/<job>.claim`` atomically and keeps that file open
  until the job ends, so no job can ever run twice at the same time. Worker 0
  prefers the two 30 M-parameter foundation models and worker 1 the three small
  models, so the GPU normally holds one large and one small job; a worker whose
  group is finished takes jobs of the other group. Jobs are ordered seed by
  seed, so seed 42 is complete for every model first.
* ``full`` only starts if the pilot passed with exactly the current code and data
  (``runs/pilot/PASSED.json``). It then writes ``runs/full/protocol_lock.json``
  (SHA-256 of every code file, the data caches and the pre-trained weights). A
  worker refuses to start a new job if a locked file has changed.
* Interrupting is safe: start ``full`` again and every unfinished fit resumes
  from its last completed epoch, with results identical to an uninterrupted run
  (deterministic GPU kernels, per-epoch seeds). To stop cleanly after the
  current fits, create the file ``runs/full/STOP``.
* A job that raises an error writes ``FAILED.json`` (with the traceback) into its
  folder; its worker process is restarted and continues with other jobs. A
  failed job is retried the next time ``full`` is started.
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")     # required for deterministic cuBLAS

from .common import (CACHE_DIR, PROTOCOL, ROOT, RUNS_DIR, append_jsonl, code_fingerprint, exit_process,
                     max_epochs_for, read_json, sha256_file, utc_now, write_json)
from .datasets import SPECS
from .models import PRETRAINED_FILES, input_hz, is_pretrained
from .training import Job

STAGES = ("pilot", "full")
MAX_WORKER_RESTARTS = 5            # per worker and run; a restart follows a failed job
STATUS_LINE_EVERY_SECONDS = 300    # how often the runner window prints a progress line


def stage_dir(stage: str) -> Path:
    return RUNS_DIR / stage


def all_jobs(stage: str) -> list[Job]:
    """Every job of a stage, seed by seed, then dataset, then model (protocol order)."""
    seeds = [PROTOCOL["pilot"]["seed"]] if stage == "pilot" else PROTOCOL["seeds"]
    return [Job(s, d, m) for s in seeds for d in PROTOCOL["datasets"] for m in PROTOCOL["models"]]


def job_done(job: Job, stage: str) -> bool:
    return (job.folder(stage_dir(stage)) / "test_metrics.json").exists()


def job_failed(job: Job, stage: str) -> bool:
    return (job.folder(stage_dir(stage)) / "FAILED.json").exists() and not job_done(job, stage)


def data_fingerprint() -> dict[str, str]:
    """SHA-256 of every cache manifest (each manifest pins its arrays) and of the released weights."""
    out = {f"cache/{d}/manifest.json": sha256_file(CACHE_DIR / d / "manifest.json") for d in PROTOCOL["datasets"]}
    out.update({f"pretrained/{f}": digest for f, digest in PRETRAINED_FILES.values()})
    return out


def environment() -> dict:
    """Hardware and software of the run (written next to the results)."""
    import psutil
    import torch
    info = torch.cuda.get_device_properties(0)
    versions = {}
    for package in ("numpy", "scipy", "pandas", "sklearn", "wfdb", "matplotlib", "psutil"):
        try:
            versions[package] = __import__(package).__version__
        except ImportError:
            versions[package] = None
    try:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        driver = None
    return dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), gpu=info.name, gpu_memory_gib=round(info.total_memory / 2**30, 1),
                gpu_driver=driver, cpu=platform.processor(), logical_cpus=os.cpu_count(),
                ram_gib=round(psutil.virtual_memory().total / 2**30, 1), os=platform.platform(),
                packages=versions, cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))


# =========================================================================== worker side
class Reporter:
    """Receives progress events from fit()/evaluate_fit().

    Each event overwrites ``status/worker<k>.json`` (read by the progress window),
    is appended to ``events/worker<k>.jsonl`` (except routine training steps), and
    is printed as one line into ``logs/worker<k>.log``.
    """

    def __init__(self, stage: str, worker: int):
        self.folder = stage_dir(stage)
        self.worker = worker
        self.job: Job | None = None
        self.started = time.time()

    def __call__(self, phase: str, /, **fields) -> None:
        job = self.job
        event = dict(utc=utc_now(), pid=os.getpid(), worker=self.worker, phase=phase,
                     job=job.key if job else None, seed=job.seed if job else None,
                     dataset=job.dataset if job else None, model=job.model if job else None,
                     job_elapsed_s=round(time.time() - self.started) if job else None, **fields)
        write_json(self.folder / "status" / f"worker{self.worker}.json", event)
        if phase != "train" or fields.get("step") == 1:
            append_jsonl(self.folder / "events" / f"worker{self.worker}.jsonl", event)
        detail = " ".join(f"{k}={v}" for k, v in fields.items() if v is not None)
        print(time.strftime("%Y-%m-%d %H:%M:%S"), f"[worker {self.worker}]", phase, job.key if job else "",
              detail, flush=True)


def claim(job: Job, stage: str, worker: int) -> int | None:
    """Atomically create the job's claim file; return its open handle, or None if taken.

    The handle stays open while the job runs. On Windows an open file cannot be
    deleted by another process, which is how a new runner recognizes live claims.
    """
    path = stage_dir(stage) / "claims" / f"{job.key}.claim"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return None
    os.write(handle, f"worker={worker} pid={os.getpid()} utc={utc_now()}\n".encode())
    os.fsync(handle)
    return handle


def preferred_order(jobs: list[Job], worker: int) -> list[Job]:
    """Even workers: foundation models first; odd workers: the small models first."""
    big = [j for j in jobs if is_pretrained(j.model)]
    small = [j for j in jobs if not is_pretrained(j.model)]
    return big + small if worker % 2 == 0 else small + big


def next_job(stage: str, worker: int) -> tuple[Job | None, int | None]:
    for job in preferred_order(all_jobs(stage), worker):
        if not job_done(job, stage):
            handle = claim(job, stage, worker)
            if handle is not None:
                return job, handle
    return None, None


def worker_main(stage: str, worker: int) -> int:
    """Exit codes: 0 = nothing left (or STOP), 1 = a job failed, 2 = locked code changed."""
    folder = stage_dir(stage)
    pilot = stage == "pilot"
    lock = None if pilot else read_json(folder / "protocol_lock.json")
    report = Reporter(stage, worker)
    from .evaluate import evaluate_fit
    from .training import fit
    while True:
        report.job = None
        if (folder / "STOP").exists():
            report("stopped", reason="STOP file present")
            return 0
        if lock is not None and code_fingerprint() != lock["code"]:
            (folder / "STOP").write_text(f"worker {worker}: a locked code file changed\n", encoding="utf-8")
            report("failed", reason="a locked code file changed during the run; restore it or start a new run")
            return 2
        job, handle = next_job(stage, worker)
        if job is None:
            report("idle", reason="no job left to claim")
            return 0
        report.job, report.started = job, time.time()
        job_folder = job.folder(folder)
        try:
            (job_folder / "FAILED.json").unlink(missing_ok=True)       # left over from an earlier run
            report("start")
            selected = fit(job, folder, pilot, report)
            report("selected", best_epoch=selected["best_epoch"], best_val_f1=round(selected["best_val_macro_f1"], 4),
                   epochs_run=selected["epochs_run"])
            result = evaluate_fit(job, folder, pilot, report)
            report("done", test_accuracy=round(result["accuracy"], 4), test_macro_f1=round(result["macro_f1"], 4),
                   best_epoch=result["best_epoch"])
        except Exception as error:  # noqa: BLE001 - record the failure; the runner restarts this worker
            text = traceback.format_exc()
            write_json(job_folder / "FAILED.json", dict(utc=utc_now(), worker=worker, error=repr(error),
                                                        traceback=text))
            report("failed", reason=f"{type(error).__name__}: {error}")
            print(text, flush=True)
            return 1            # a fresh process also gets a fresh CUDA context
        finally:
            os.close(handle)


# =========================================================================== runner side
@contextmanager
def single_runner(folder: Path):
    """Refuse a second runner on the same stage (the OS releases the lock on exit or crash)."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "runner.lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            sys.exit(f"Another runner is already using {folder}")
        yield


def keep_computer_awake() -> None:
    """Ask Windows not to sleep while this process runs (reset automatically when it exits)."""
    if os.name == "nt":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def release_stale_claims(stage: str) -> None:
    """Delete claims of unfinished jobs left by an interrupted run (so they are resumed)."""
    claims = stage_dir(stage) / "claims"
    if not claims.exists():
        return
    finished = {j.key for j in all_jobs(stage) if job_done(j, stage)}
    for path in claims.glob("*.claim"):
        if path.stem in finished:
            continue
        try:
            path.unlink()
        except PermissionError:
            sys.exit(f"{path} is held by a worker that is still running. Stop it before starting a new runner.")


def start_worker(stage: str, worker: int) -> tuple[subprocess.Popen, object]:
    folder = stage_dir(stage)
    log = (folder / "logs" / f"worker{worker}.log").open("a", encoding="utf-8")
    log.write(f"\n===== {utc_now()} worker {worker} started =====\n")
    log.flush()
    env = dict(os.environ, PYTHONUTF8="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    process = subprocess.Popen([sys.executable, "-u", "-m", "study.run", "worker", "--stage", stage,
                                "--worker", str(worker)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    print(time.strftime("%Y-%m-%d %H:%M:%S"), f"worker {worker} started (pid {process.pid}), log: "
          f"{(folder / 'logs' / f'worker{worker}.log').relative_to(ROOT)}", flush=True)
    return process, log


def status_line(stage: str) -> str:
    jobs = all_jobs(stage)
    parts = [f"{sum(job_done(j, stage) for j in jobs)}/{len(jobs)} jobs done"]
    failed = sum(job_failed(j, stage) for j in jobs)
    if failed:
        parts.append(f"{failed} FAILED")
    for path in sorted((stage_dir(stage) / "status").glob("worker*.json")):
        try:
            s = read_json(path)
        except (OSError, ValueError):
            continue
        where = f"epoch {s['epoch']}/{s.get('max_epochs', '?')}" if s.get("epoch") is not None else ""
        parts.append(f"w{s['worker']}: {s['phase']} {s.get('job') or ''} {where}".strip())
    return " | ".join(parts)


def run_workers(stage: str, count: int) -> None:
    folder = stage_dir(stage)
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    release_stale_claims(stage)
    processes, restarts = [], [0] * count
    for worker in range(count):
        processes.append(start_worker(stage, worker))
        if worker < count - 1:
            time.sleep(20)          # the first worker loads its data before the next one starts
    last_line = 0.0
    while True:
        alive = False
        for worker, (process, log) in enumerate(processes):
            code = process.poll()
            if code is None:
                alive = True
                continue
            # A worker ends when nothing is left to claim, after a failed job, or if it crashed. The
            # decision to restart depends on the remaining work, not on the exit code, because CUDA
            # processes on this system sometimes crash during interpreter shutdown (0xC0000409).
            left = [j for j in all_jobs(stage) if not job_done(j, stage)
                    and not (folder / "claims" / f"{j.key}.claim").exists()]
            if left and code != 2 and restarts[worker] < MAX_WORKER_RESTARTS and not (folder / "STOP").exists():
                restarts[worker] += 1
                log.close()
                print(time.strftime("%Y-%m-%d %H:%M:%S"), f"worker {worker} ended (exit code {code}) with "
                      f"{len(left)} unclaimed jobs left; restart {restarts[worker]}/{MAX_WORKER_RESTARTS}", flush=True)
                processes[worker] = start_worker(stage, worker)
                alive = True
        write_json(folder / "status" / "runner.json", dict(
            utc=utc_now(), pid=os.getpid(), stage=stage, alive=alive,
            jobs_done=sum(job_done(j, stage) for j in all_jobs(stage)), jobs_total=len(all_jobs(stage)),
            jobs_failed=[j.key for j in all_jobs(stage) if job_failed(j, stage)],
            workers=[dict(worker=i, pid=p.pid, running=p.poll() is None, exit_code=p.poll(), restarts=restarts[i])
                     for i, (p, _) in enumerate(processes)]))
        if not alive:
            break
        if time.time() - last_line >= STATUS_LINE_EVERY_SECONDS:
            print(time.strftime("%Y-%m-%d %H:%M:%S"), status_line(stage), flush=True)
            last_line = time.time()
        time.sleep(10)
    for _, log in processes:
        log.close()
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "all workers finished:", status_line(stage), flush=True)


# --------------------------------------------------------------------------- pilot
def clear_pilot() -> None:
    """A pilot always starts from nothing, so no output of older code can be reused."""
    for path in stage_dir("pilot").iterdir():
        if path.name == "runner.lock":
            continue
        shutil.rmtree(path) if path.is_dir() else path.unlink()


def check_pilot_outputs() -> list[str]:
    """Problems found in the pilot outputs (an empty list means the pilot passed)."""
    import numpy as np
    p = PROTOCOL["pilot"]
    problems: list[str] = []
    test_sets: dict[str, set] = {}
    for job in all_jobs("pilot"):
        folder = job.folder(stage_dir("pilot"))
        if not job_done(job, "pilot"):
            reason = read_json(folder / "FAILED.json")["error"] if (folder / "FAILED.json").exists() else "not run"
            problems.append(f"{job.key}: {reason}")
            continue
        config, history = read_json(folder / "config.json"), read_json(folder / "history.json")
        metrics, selected = read_json(folder / "test_metrics.json"), read_json(folder / "selected.json")
        warmup = p["pretrained_head_warmup_epochs"] if is_pretrained(job.model) else 0
        if [h["backbone_frozen"] for h in history] != [e <= warmup for e in range(1, p["epochs"] + 1)]:
            problems.append(f"{job.key}: unexpected backbone freezing schedule")
        if any(not np.isfinite([h["train_loss"], h["val_macro_f1"], h["max_grad_norm"]]).all() for h in history):
            problems.append(f"{job.key}: non-finite loss, score or gradient")
        if config["channels"] != SPECS[job.dataset].channels or config["input_hz"] != input_hz(job.model):
            problems.append(f"{job.key}: wrong input configuration {config['channels']} ch at {config['input_hz']} Hz")
        if selected["best_sha256"] != sha256_file(folder / "best.pt"):
            problems.append(f"{job.key}: best.pt does not match selected.json")
        if not 0.0 <= metrics["accuracy"] <= 1.0 or metrics["n"] != metrics["test_units"]:
            problems.append(f"{job.key}: inconsistent test metrics")
        test_sets.setdefault(job.dataset, set()).add(metrics["test_set_sha256"])
    problems += [f"{d}: the models were tested on different windows" for d, s in test_sets.items() if len(s) != 1]
    return problems


def benchmark() -> dict:
    """Training and inference speed and peak memory of every model, each measured alone on the GPU."""
    import torch
    from .models import build_model
    from .training import configure_torch, make_optimizer
    configure_torch(PROTOCOL["training"]["deterministic"])
    p, t = PROTOCOL["pilot"], PROTOCOL["training"]
    out = {}
    for name in PROTOCOL["models"]:
        for channels in sorted({spec.channels for spec in SPECS.values()}):
            torch.manual_seed(0)
            model = build_model(name, channels, "af", 2).cuda()
            optimizer = make_optimizer(model)
            x = torch.randn(t["batch_size"], channels, input_hz(name) * PROTOCOL["window_seconds"], device="cuda")
            y = torch.randint(0, 2, (t["batch_size"],), device="cuda")
            torch.cuda.reset_peak_memory_stats()
            model.train()
            for step in range(p["benchmark_warmup_steps"] + p["benchmark_steps"]):
                if step == p["benchmark_warmup_steps"]:
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = torch.nn.functional.cross_entropy(model(x).float(), y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            torch.cuda.synchronize()
            train_rate = p["benchmark_steps"] * t["batch_size"] / (time.perf_counter() - started)
            train_peak = torch.cuda.max_memory_allocated() / 2**30
            model.eval()
            xe = torch.randn(t["eval_batch_size"], *x.shape[1:], device="cuda")
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                model(xe)
                torch.cuda.synchronize()
                started = time.perf_counter()
                for _ in range(5):
                    model(xe)
                torch.cuda.synchronize()
                infer_rate = 5 * t["eval_batch_size"] / (time.perf_counter() - started)
            out[f"{name}/{channels}ch"] = dict(model=name, channels=channels, train_windows_per_s=round(train_rate),
                                               infer_windows_per_s=round(infer_rate),
                                               train_peak_gib=round(train_peak, 2))
            print(time.strftime("%Y-%m-%d %H:%M:%S"), "benchmark", out[f"{name}/{channels}ch"], flush=True)
            del model, optimizer, x, xe
            torch.cuda.empty_cache()
    return out


def estimate_hours(speeds: dict) -> dict:
    """Minutes per epoch of every fit, and the run time if no fit stopped early (one job at a time)."""
    import pandas as pd
    minutes, hours, caps = {}, {}, {}
    for dataset in PROTOCOL["datasets"]:
        n = pd.read_csv(CACHE_DIR / dataset / "windows.csv", usecols=["split"]).split.value_counts()
        caps[dataset] = max_epochs_for(int(n["train"]))
        for model in PROTOCOL["models"]:
            s = speeds[f"{model}/{SPECS[dataset].channels}ch"]
            seconds = n["train"] / s["train_windows_per_s"] + n["val"] / s["infer_windows_per_s"]
            minutes[f"{dataset}/{model}"] = round(seconds / 60, 2)
            hours[f"{dataset}/{model}"] = seconds * caps[dataset] * len(PROTOCOL["seeds"]) / 3600
    big = sum(v for k, v in hours.items() if is_pretrained(k.split("/")[1]))
    return dict(minutes_per_epoch=minutes, max_epochs=caps, seeds=len(PROTOCOL["seeds"]),
                total_hours_if_never_stopped_early=round(sum(hours.values()), 1),
                foundation_model_hours=round(big, 1), small_model_hours=round(sum(hours.values()) - big, 1))


# --------------------------------------------------------------------------- entry points
def run_pilot() -> int:
    folder = stage_dir("pilot")
    clear_pilot()
    fingerprint = dict(code=code_fingerprint(), data=data_fingerprint())
    env = environment()
    write_json(folder / "environment.json", env)
    write_json(folder / "protocol.json", PROTOCOL)
    run_workers("pilot", PROTOCOL["workers"])
    problems = check_pilot_outputs()
    if problems:
        write_json(folder / "FAILED.json", dict(utc=utc_now(), problems=problems))
        print("PILOT FAILED:\n  " + "\n  ".join(problems), flush=True)
        return 1
    speeds = benchmark()
    estimate = estimate_hours(speeds)
    write_json(folder / "benchmark.json", dict(utc=utc_now(), environment=env, speeds=speeds, estimate=estimate))
    write_json(folder / "PASSED.json", dict(utc=utc_now(), jobs=len(all_jobs("pilot")), **fingerprint))
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "PILOT PASSED. Upper bound of the full run (one job at a time, "
          f"no early stopping): {estimate['total_hours_if_never_stopped_early']} h", flush=True)
    return 0


def run_full() -> int:
    folder = stage_dir("full")
    passed = stage_dir("pilot") / "PASSED.json"
    if not passed.exists():
        sys.exit("The pilot has not passed. Run it first: 3_run_pilot.cmd (python -m study.run pilot)")
    fingerprint = dict(code=code_fingerprint(), data=data_fingerprint())
    receipt = read_json(passed)
    changed = sorted(k for part in ("code", "data") for k in {**fingerprint[part], **receipt[part]}
                     if fingerprint[part].get(k) != receipt[part].get(k))
    if changed:
        sys.exit(f"Changed since the pilot passed: {changed}. Run the pilot again.")
    lock_path = folder / "protocol_lock.json"
    if lock_path.exists():
        previous = read_json(lock_path)
        if previous["code"] != fingerprint["code"] or previous["data"] != fingerprint["data"]:
            sys.exit(f"{lock_path} was written by different code or data. Keep that run: rename runs/full "
                     "and start again.")
    else:
        write_json(lock_path, dict(created_utc=utc_now(), **fingerprint, protocol=PROTOCOL, environment=environment()))
    (folder / "STOP").unlink(missing_ok=True)
    run_workers("full", PROTOCOL["workers"])
    try:
        from .report import build_report
        build_report()
    except Exception:  # noqa: BLE001 - the report can be rebuilt any time: python -m study.report
        traceback.print_exc()
    jobs = all_jobs("full")
    done, failed = sum(job_done(j, "full") for j in jobs), [j.key for j in jobs if job_failed(j, "full")]
    print(time.strftime("%Y-%m-%d %H:%M:%S"), f"full study: {done}/{len(jobs)} jobs done; failed: {failed or 'none'}",
          flush=True)
    return 0 if done == len(jobs) else 1


class Tee:
    """Send the runner's console output to the console and to logs/<stage>_runner.log."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=(*STAGES, "worker"))
    parser.add_argument("--stage", choices=STAGES, help="worker only: the stage to work on")
    parser.add_argument("--worker", type=int, default=0, help="worker only: worker number")
    args = parser.parse_args()
    try:
        if args.command == "worker":
            code = worker_main(args.stage, args.worker)
        else:
            (ROOT / "logs").mkdir(exist_ok=True)
            log = (ROOT / "logs" / f"{args.command}_runner.log").open("a", encoding="utf-8")
            sys.stdout, sys.stderr = Tee(sys.__stdout__, log), Tee(sys.__stderr__, log)
            print(f"\n===== {utc_now()} {args.command} runner started (pid {os.getpid()}) =====", flush=True)
            with single_runner(stage_dir(args.command)):
                keep_computer_awake()
                code = run_pilot() if args.command == "pilot" else run_full()
    except SystemExit as refused:                 # sys.exit("reason") when a start is refused
        if isinstance(refused.code, str):
            print(refused.code, file=sys.stderr, flush=True)
        code = refused.code if isinstance(refused.code, int) else 1
    # Every output file is written and closed here; see common.exit_process for why it is needed.
    exit_process(code)


if __name__ == "__main__":
    main()
