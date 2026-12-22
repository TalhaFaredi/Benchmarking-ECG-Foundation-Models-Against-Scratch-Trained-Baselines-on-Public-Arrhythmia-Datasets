"""Paths, the protocol, and small crash-safe file helpers shared by every module.

Nothing in this module touches ECG data or the GPU. Every other module takes its
paths and settings from here, so there is exactly one place where they are defined.

* ``PROTOCOL`` is read from ``study/protocol.json``: every setting of the study
  (seeds, labels, preprocessing, training and evaluation parameters) lives there.
* ``write_json`` / ``write_text`` write to a temporary file and rename it, so a
  crash or a reader (the progress window) never sees a half-written file.
* ``sha256_file`` is used to pin every input (raw records, caches, weights, code).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------- paths
STUDY_DIR = Path(__file__).resolve().parent      # kicks/study   (the code)
ROOT = STUDY_DIR.parent                          # kicks         (the project root)
DATA_DIR = ROOT / "datasets"                     # raw PhysioNet downloads (read-only)
PRETRAINED_DIR = ROOT / "pretrained"             # released foundation-model weights
CACHE_DIR = ROOT / "cache"                       # preprocessed 10 s windows (generated)
RUNS_DIR = ROOT / "runs"                         # one folder per fit, incl. weights (generated)
RESULTS_DIR = ROOT / "results"                   # paper-ready tables and figures (generated)
SPLITS_FILE = ROOT / "splits.json"               # frozen subject-level splits (seed 42)
PROTOCOL_FILE = STUDY_DIR / "protocol.json"


# --------------------------------------------------------------------------- JSON / text
def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _replace_with_retry(temporary: Path, target: Path) -> None:
    """Atomic rename. On Windows a reader can hold the target open for a moment."""
    for attempt in range(50):
        try:
            os.replace(temporary, target)
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.1)


def write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    _replace_with_retry(temporary, path)


def write_json(path: Path, value: Any) -> None:
    # allow_nan=False: a NaN metric is a bug and must never be written silently.
    write_text(path, json.dumps(value, indent=2, allow_nan=False, default=_json_default) + "\n")


def _json_default(value: Any):
    """Let numpy scalars and paths be written without manual conversion."""
    import numpy as np
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"Not JSON serializable: {type(value)}")


def append_jsonl(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, allow_nan=False, default=_json_default) + "\n")


# --------------------------------------------------------------------------- hashing / time
def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def exit_process(code: int) -> None:
    """End the process with ``code`` without running the libraries' unload code.

    On this system (Windows, CUDA 13) a process that has used the GPU crashes while
    the CUDA libraries unload (status 0xC0000409), even with os._exit, after all
    work is done; the crash would replace the real exit code. TerminateProcess
    skips that step. Call it only after every output file is written and closed;
    standard output and error are flushed here.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == "nt":
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        kernel32.TerminateProcess(kernel32.GetCurrentProcess(), code)
    os._exit(code)


def stable_seed(*parts: object) -> int:
    """A seed derived from text, identical on every machine and Python version.

    (Python's built-in hash() is randomized per process, so it is never used.)
    """
    text = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little")


# --------------------------------------------------------------------------- protocol
PROTOCOL: dict = read_json(PROTOCOL_FILE)

TASK_OF_DATASET = {
    "mitdb": "beat", "svdb": "beat",
    "afdb": "af", "ltafdb": "af", "icentia11k": "af",
    "cinc2017": "cinc",
}


def labels_of(dataset: str) -> list[str]:
    return list(PROTOCOL["labels"][TASK_OF_DATASET[dataset]])


def max_epochs_for(train_windows: int) -> int:
    """Epoch cap of a full-run fit: max(30, ceil(6000 / steps per epoch)) -> MITDB 42, CinC 2017 77, others 30.

    Steps per epoch = train_windows // batch_size (the last incomplete batch is dropped).
    """
    t = PROTOCOL["training"]
    steps = train_windows // t["batch_size"]
    return max(t["max_epochs"], -(-t["max_epochs_min_steps"] // steps))


# Display-only modules. They read saved outputs and cannot change a trained model or
# a test prediction, so editing them must not invalidate a running study.
_NOT_LOCKED = {"monitor.py", "report.py"}


def code_fingerprint() -> dict[str, str]:
    """SHA-256 of every file that can change a trained model or a test prediction.

    Used to lock the full run: if any of these files changes while the study is
    running, the runner stops instead of silently mixing two protocols.
    """
    files = sorted(STUDY_DIR.rglob("*.py")) + sorted(STUDY_DIR.rglob("*.json"))
    files = [f for f in files if "__pycache__" not in f.parts and f.name not in _NOT_LOCKED]
    files += [SPLITS_FILE]
    return {f.relative_to(ROOT).as_posix(): sha256_file(f) for f in files}
