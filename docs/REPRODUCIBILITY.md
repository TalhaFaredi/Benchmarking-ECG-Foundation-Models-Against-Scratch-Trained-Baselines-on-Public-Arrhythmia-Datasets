# Reproducing and checking the experiments

## 1. Check the publication artifacts on CPU

After cloning with Git LFS smudging disabled, install NumPy, pandas and scikit-learn into a Python environment:

```bash
python -m pip install numpy pandas scikit-learn
python -m tools.verify_artifacts
```

This checks the locked source and published data manifests, verifies the test-set fingerprints and probability hashes, and recomputes the 180 final evaluations (90 separate and 90 shared dataset evaluations). It verifies checkpoint references against the inventory and selection records. Use `--weights` after downloading all 142 weight files to check the actual model binary hashes.

The saved CSV and Markdown tables in [results](../results/) and [results_shared](../results_shared/) provide the complete scores and statistical intervals. These are usable without a GPU or waveform downloads.

## 2. Rebuild the tables from published predictions

Install the full recorded environment, including PyTorch, and download the final weights:

```bash
git lfs pull --include="runs/full/**,runs/shared/**" --exclude=""
python -m study.report
python -m shared.report
```

The report modules check selected checkpoint hashes and test-set identity before recalculating their tables. Each uses a paired subject bootstrap with 2,000 replicates. Rebuilding tables is CPU work, and the module imports require the study's Python dependencies.

## 3. Repeat training from the raw ECG data

Use a fresh reproduction checkout. The published folders `cache/`, `runs/`, `results/` and `results_shared/` contain the original evidence. Move them to a separate directory in the reproduction checkout before preparing new data and running pilots. A regenerated cache has a new manifest timestamp, so the original run lock will refuse to mix it with the published experiment.

The original hardware and environment were Windows 11, Python 3.14, PyTorch 2.14.1 + CUDA 13.0, and one NVIDIA RTX A6000 with 48 GB VRAM. Exact dependency versions are provided in [requirements-study.lock](../requirements-study.lock). Each full runner uses two worker processes on the GPU.

In PowerShell, from the reproduction checkout:

```powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements-study.lock --extra-index-url https://download.pytorch.org/whl/cu130
git lfs pull --include="pretrained/**" --exclude=""

# Preserve the published output directories before generating a fresh run.
# Choose a new archive directory in this disposable reproduction checkout.
New-Item -ItemType Directory -Path original_artifacts
foreach ($folder in @("cache", "runs", "results", "results_shared")) {
    Move-Item -LiteralPath $folder -Destination original_artifacts
}

& $python download_datasets.py
& $python -m study.prepare
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
& $python tests\run_all.py
& $python -m study.run pilot
& $python -m study.run full
& $python -m shared.run pilot
& $python -m shared.run full
```

Download and extract LTAFDB using [extract_ltafdb.py](../extract_ltafdb.py) if starting with its archive. The [data guide](DATA.md) describes the dataset sources. The original study used approximately 14 GB of source files and 23 GB of preprocessed arrays, in addition to checkpoint storage and temporary processing files.

The original pipeline gates full training on a successful pilot using the exact code and cache manifests. After per-epoch validation, only the checkpoint with the highest validation macro-F1 is selected, and the held-out test set is evaluated after selection.

## Windows launchers

The numbered `.cmd` files provide equivalent task wrappers. For a fresh cache, prepare data before running tests.

| File | Operation |
|---|---|
| [2_prepare_data.cmd](../2_prepare_data.cmd) | Prepare the ECG windows |
| [1_run_tests.cmd](../1_run_tests.cmd) | Run the correctness and CUDA integration tests |
| [3_run_pilot.cmd](../3_run_pilot.cmd) | Separate-model pilot and runtime benchmark |
| [4_run_full_training.cmd](../4_run_full_training.cmd) | Full 90-fit experiment |
| [5_show_progress.cmd](../5_show_progress.cmd) | Inspect separate-run progress |
| [6_build_report.cmd](../6_build_report.cmd) | Regenerate separate results |
| [7_run_shared_training.cmd](../7_run_shared_training.cmd) | Shared pilot and 15-fit full experiment |
| [8_show_shared_progress.cmd](../8_show_shared_progress.cmd) | Inspect shared-run progress |

The run files contain the selected seed, dataset, architecture, epoch, and model weights. Interrupted fits resume from their last completed epoch. Determinism tests compare repeated and resumed runs on the original GPU environment.

## 4. Inspect the provenance

- [Separate protocol lock](../runs/full/protocol_lock.json) and [shared protocol lock](../runs/shared/protocol_lock.json) record every training-relevant code hash, the dataset manifests, and released checkpoint hashes.
- [Separate pilot receipt](../runs/pilot/PASSED.json) and [shared pilot receipt](../runs/shared_pilot/PASSED.json) record successful pilot checks.
- [Original environment](../runs/pilot/environment.json) records the hardware and software versions.
- [Checkpoint inventory](../checkpoint_manifest.csv) records released, pilot and final weight hashes.
- [Separate results](../results/RESULTS.md), [shared results](../results_shared/RESULTS_SHARED.md) and [full report](../FULL_REPORT.md) provide the reported methodology and analysis.

The original lightweight supplementary ZIP can be regenerated after the final results and actual final weight files are present by running `python build_package.py`. The ZIP's documented exclusions differ from the Git LFS checkpoint collection in this repository.
