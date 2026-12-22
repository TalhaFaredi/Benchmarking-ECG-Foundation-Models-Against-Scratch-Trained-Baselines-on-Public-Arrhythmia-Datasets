"""The five classifiers of ``study/models.py`` as shared models for all six datasets.

    one-lead windows  -> first convolution A \\
                                               > all other backbone layers (shared) -> beat head | AF head | CinC head
    two-lead windows  -> first convolution B /

* The backbones, their released weights and the readout (time average; for beats also the central
  +/-0.2 s) are those of the separate models. Only the first convolution exists twice, because its
  size depends on the number of leads.
* ECGFounder and CLEF: both first convolutions start from the released one-lead kernel, adapted to
  two leads exactly as in the separate models (repeated and divided by 2).
* One batch holds windows of all datasets. The first convolutions run separately, their outputs are
  joined, and every later layer (including batch normalization) sees the mixed batch.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from study.common import PROTOCOL, TASK_OF_DATASET
from study.datasets import SPECS
from study.models import build_model, centre_mean, input_hz, is_pretrained

LEAD_COUNTS = sorted({spec.channels for spec in SPECS.values()})        # [1, 2]


class FirstConvolutions(nn.Module):
    """Takes {lead count: windows}; returns one batch, ordered by lead count."""

    def __init__(self, by_leads: dict[int, nn.Module]):
        super().__init__()
        self.by_leads = nn.ModuleDict({str(c): conv for c, conv in by_leads.items()})

    def forward(self, windows: dict[int, torch.Tensor]) -> torch.Tensor:
        return torch.cat([self.by_leads[str(c)](windows[c]) for c in sorted(windows)])


def first_convolution_slot(name: str, base: nn.Module) -> tuple[nn.Module, str]:
    """(parent module, attribute name) of the backbone's first convolution."""
    if name == "resnet":
        return base.encoder, "first_conv"
    if name == "resnet_transformer":
        return base.encoder.resnet, "first_conv"
    if name == "cnn_bigru":
        return base.encoder.cnn[0].net, "0"
    return base.backbone, "first_conv"


class SharedClassifier(nn.Module):
    def __init__(self, name: str, pretrained: bool = True):
        super().__init__()
        self.name = name
        self.samples = input_hz(name) * PROTOCOL["window_seconds"]
        # Build the study's own model once per lead count; keep one backbone and both first convolutions.
        variants = {c: build_model(name, c, "beat", 3, pretrained=pretrained) for c in LEAD_COUNTS}
        self.base = variants[LEAD_COUNTS[0]]
        convolutions = {c: getattr(*first_convolution_slot(name, m)) for c, m in variants.items()}
        parent, attribute = first_convolution_slot(name, self.base)
        setattr(parent, attribute, FirstConvolutions(convolutions))
        both = self.base.head_inputs                                     # centre features + time average
        self.base.head = nn.Identity()                                   # replaced by the task heads below
        average_only = build_model(name, 1, "af", 2, pretrained=False).head_inputs
        self.heads = nn.ModuleDict({
            "beat": nn.Linear(both, len(PROTOCOL["labels"]["beat"])),
            "af": nn.Linear(average_only, len(PROTOCOL["labels"]["af"])),
            "cinc": nn.Linear(average_only, len(PROTOCOL["labels"]["cinc"]))})

    def forward(self, windows: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """{dataset: (batch, leads, samples)} -> {dataset: class logits}."""
        by_leads: dict[int, list[str]] = {}
        for dataset, x in windows.items():
            leads = SPECS[dataset].channels
            if x.ndim != 3 or x.shape[1:] != (leads, self.samples):
                raise ValueError(f"{dataset}: expected (batch, {leads}, {self.samples}), got {tuple(x.shape)}")
            by_leads.setdefault(leads, []).append(dataset)
        joined = {c: torch.cat([windows[d] for d in names]) for c, names in by_leads.items()}
        local, last = self.base.sequences(joined)
        average = last.mean(-1)
        logits, begin = {}, 0
        for c in sorted(by_leads):                                       # the order used by FirstConvolutions
            for dataset in by_leads[c]:
                rows = slice(begin, begin + len(windows[dataset]))
                begin = rows.stop
                task = TASK_OF_DATASET[dataset]
                features = average[rows]
                if task == "beat":
                    features = torch.cat([centre_mean(local[rows]), features], dim=1)
                logits[dataset] = self.heads[task](features)
        return logits

    # ---- optimizer groups (same rule as for the separate models)
    def pretrained_parameters(self) -> list[nn.Parameter]:
        return list(self.base.backbone.parameters()) if is_pretrained(self.name) else []

    def new_parameters(self) -> list[nn.Parameter]:
        taken = {id(p) for p in self.pretrained_parameters()}
        return [p for p in self.parameters() if id(p) not in taken]


def load_shared_model(path: Path, device: str = "cpu") -> SharedClassifier:
    """Rebuild a saved shared fit (``runs/shared/seed<S>/<model>/best.pt``).

    Example::

        model = load_shared_model("runs/shared/seed42/ecgfounder/best.pt", "cuda")
        probabilities = model({"mitdb": x})["mitdb"].softmax(1)
    """
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = SharedClassifier(saved["model"], pretrained=False)
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.to(device).eval()
