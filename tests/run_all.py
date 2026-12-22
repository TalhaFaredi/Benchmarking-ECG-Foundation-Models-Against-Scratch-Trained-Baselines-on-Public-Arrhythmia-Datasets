"""Run every test, print to the console and to logs/tests.log, exit 0 only if all passed.

    .venv\\Scripts\\python.exe tests\\run_all.py

(The process ends with study.common.exit_process: on this system a process that
used the GPU crashes while the CUDA libraries unload, which would otherwise hide
the real exit code.)
"""
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def main() -> int:
    (ROOT / "logs").mkdir(exist_ok=True)
    with (ROOT / "logs" / "tests.log").open("w", encoding="utf-8") as log:
        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT / "tests"))
        result = unittest.TextTestRunner(stream=Tee(sys.stderr, log), verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    from study.common import exit_process
    exit_process(main())
