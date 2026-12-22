"""Jobs, folders and the code lock of the shared-model runs (no GPU code, no torch import)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from study.common import PROTOCOL, ROOT, RUNS_DIR, code_fingerprint, read_json, sha256_file

SHARED_DIR = Path(__file__).resolve().parent
SHARED: dict = read_json(SHARED_DIR / "protocol.json")
DATASETS: list[str] = PROTOCOL["datasets"]
MODELS: list[str] = PROTOCOL["models"]
PRETRAINED_MODELS = ("ecgfounder", "clef")

# Stage name = folder below runs/.
PILOT, FULL = "shared_pilot", "shared"


@dataclass(frozen=True)
class SharedJob:
    """One fit: one architecture, one seed, all six datasets."""
    seed: int
    model: str
    dataset: str = "all"           # shown in logs and status files

    @property
    def key(self) -> str:
        return f"shared_seed{self.seed}_{self.model}"

    def folder(self, stage: str) -> Path:
        return RUNS_DIR / stage / f"seed{self.seed}" / self.model


def all_jobs(stage: str) -> list[SharedJob]:
    seeds = [SHARED["pilot"]["seed"]] if stage == PILOT else PROTOCOL["seeds"]
    return [SharedJob(s, m) for s in seeds for m in MODELS]


def job_done(job: SharedJob, stage: str) -> bool:
    return all((job.folder(stage) / d / "test_metrics.json").exists() for d in DATASETS)


def job_failed(job: SharedJob, stage: str) -> bool:
    return (job.folder(stage) / "FAILED.json").exists() and not job_done(job, stage)


def shared_code_fingerprint() -> dict[str, str]:
    """SHA-256 of every file that can change a shared model or its test predictions."""
    files = [f for f in (*SHARED_DIR.glob("*.py"), *SHARED_DIR.glob("*.json"))
             if f.name not in ("monitor.py", "report.py")]
    own = {f.relative_to(ROOT).as_posix(): sha256_file(f) for f in sorted(files)}
    return {**code_fingerprint(), **own}
