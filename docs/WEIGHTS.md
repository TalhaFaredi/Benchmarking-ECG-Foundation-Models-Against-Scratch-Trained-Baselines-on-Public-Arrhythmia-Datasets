# Model checkpoints

All 142 weight files are tracked by Git LFS (approximately 8.0 GB total). [checkpoint_manifest.csv](../checkpoint_manifest.csv) provides each relative path, byte size and SHA-256.

| Category | Files | Path |
|---|---:|---|
| Released foundation weights | 2 | `pretrained/<name>.pth` or `.ckpt` |
| Separate full fits | 90 | `runs/full/seed<S>/<dataset>/<model>/best.pt` |
| Shared full fits | 15 | `runs/shared/seed<S>/<model>/best.pt` |
| Separate pilot fits | 30 | `runs/pilot/seed42/<dataset>/<model>/best.pt` |
| Shared pilot fits | 5 | `runs/shared_pilot/seed42/<model>/best.pt` |

Seeds are 42, 43 and 44. Dataset keys are `mitdb`, `svdb`, `afdb`, `ltafdb`, `icentia11k`, `cinc2017`. Model keys are `resnet`, `resnet_transformer`, `cnn_bigru`, `ecgfounder`, `clef`.

## Download weights

Clone with LFS smudging disabled to inspect code, documentation and final predictions first.

PowerShell:

```powershell
git lfs install
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone https://github.com/TalhaFaredi/Benchmarking-ECG-Foundation-Models-Against-Scratch-Trained-Baselines-on-Public-Arrhythmia-Datasets.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
cd Benchmarking-ECG-Foundation-Models-Against-Scratch-Trained-Baselines-on-Public-Arrhythmia-Datasets
```

Download a specific checkpoint from inside the checkout:

```bash
git lfs pull --include="runs/full/seed42/mitdb/ecgfounder/best.pt" --exclude=""
git lfs pull --include="runs/shared/seed42/ecgfounder/best.pt" --exclude=""
```

Download all final models, the original released weights, or the full collection as needed:

```bash
git lfs pull --include="runs/full/**,runs/shared/**" --exclude=""
git lfs pull --include="pretrained/**" --exclude=""
git lfs pull --include="*" --exclude=""
```

The 105 final checkpoint hashes are recorded in [trained_weights.csv](../results/tables/trained_weights.csv). The original foundation weights have upstream source metadata in [pretrained](../pretrained/). The pilot checkpoints are preserved for implementation review and have separate configuration, history and selection artifacts.

## Load a separate trained model

```python
import torch
from study.models import load_trained_model

model = load_trained_model("runs/full/seed42/mitdb/ecgfounder/best.pt", "cpu")
x = torch.zeros(1, 2, 5000)  # Example shape only. Supply a preprocessed ECG window.
with torch.inference_mode():
    probabilities = model(x).softmax(dim=1)
```

The loader builds the saved architecture and restores the selected state dictionary. The checkpoint contains its model name, dataset, input rate, channel count, class labels, task, training seed, selected epoch and validation macro-F1.

## Load a shared model

```python
import torch
from shared.models import load_shared_model

model = load_shared_model("runs/shared/seed42/ecgfounder/best.pt", "cpu")
x = torch.zeros(1, 2, 5000)  # Supply a preprocessed MITDB window.
with torch.inference_mode():
    probabilities = model({"mitdb": x})["mitdb"].softmax(dim=1)
```

Each dataset input uses its native lead count and the selected architecture's input sampling rate. The dictionary key selects the task-specific head. For a full-record CinC prediction, average the probabilities over its crops.

## Fit artifacts

In every final fit folder, `config.json` records the training settings, `history.json` and `history.csv` hold per-epoch statistics, and `selected.json` records the selected epoch and weight hash. Evaluation artifacts are `test_metrics.json`, `test_probabilities.npy`, `test_predictions.csv.gz` and `val_probabilities.npy`. Shared evaluation artifacts are stored in a subfolder for each dataset.

`python -m tools.verify_artifacts --weights` checks every downloaded checkpoint against the inventory and selection metadata.
