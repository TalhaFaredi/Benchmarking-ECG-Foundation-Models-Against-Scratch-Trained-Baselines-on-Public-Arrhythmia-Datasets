"""The five classifiers of ECG_Report_v2, with native-lead inputs and one shared readout.

Backbones (unchanged architecture code in ``study/vendor``, see ``vendor/SOURCES.json``):

=====================  =========================================  ========  =================
name                   backbone                                   input     initial weights
=====================  =========================================  ========  =================
resnet                 Net1D residual CNN, 7 stages (1.6 M)       250 Hz    random
resnet_transformer     3-stage Net1D + 4-layer Transformer (1.0M) 250 Hz    random
cnn_bigru              3 conv blocks + 2-layer BiGRU (0.5 M)      250 Hz    random
ecgfounder             Net1D, 7 stages, 1024 features (30.6 M)    500 Hz    ECGFounder 1-lead
clef                   same Net1D layout (30.6 M)                 500 Hz    CLEF-Medium 1-lead
=====================  =========================================  ========  =================

Every model takes ``x`` of shape (batch, channels, 10 s x input rate), where
``channels`` is the dataset's native number of leads (2 for MITDB, SVDB, AFDB,
LTAFDB; 1 for Icentia11k and CinC 2017), and returns class logits.

Shared readout (the same rule for all five models, so that the comparison is
about the backbone and its initial weights, not about the classifier design):

* AF and CinC tasks: mean over time of the backbone's last feature sequence ->
  one linear layer.
* Beat task (the annotated beat is at the window centre): the linear layer also
  receives the mean of a 31.25 frames-per-second feature sequence over the
  central +/-0.2 s (13 frames). Every backbone has such a sequence: ResNet after
  stage 2, ECGFounder and CLEF after stage 3, and the output sequences of the
  Transformer and the BiGRU. Without it, a model that averages over the whole
  10 s window cannot tell which of its ~12 beats is the one being classified.

Native leads with single-lead pre-training: both foundation models were released
as one-lead networks (first kernel 64 x 1 x 16). For C > 1 leads the first kernel
is repeated C times and divided by C; for C identical leads this reproduces the
released one-lead response exactly. During fine-tuning every lead's kernel is
updated independently. Every other pre-trained tensor is loaded unchanged with a
strict state-dict match, after the SHA-256 of the released file is verified.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .common import PRETRAINED_DIR, PROTOCOL, sha256_file
from .vendor.cnn_bigru import CnnBiGRUEncoder
from .vendor.foundation_net1d import Net1D as FoundationNet1D
from .vendor.long_transformer import LongFrameEncoder
from .vendor.scratch_net1d import Net1D as ScratchNet1D

MODEL_NAMES = list(PROTOCOL["models"])
DISPLAY_NAMES = {
    "resnet": "ResNet",
    "resnet_transformer": "ResNet + Transformer",
    "cnn_bigru": "CNN + BiGRU",
    "ecgfounder": "ECGFounder",
    "clef": "CLEF",
}
PRETRAINED_FILES = {   # file in kicks/pretrained, SHA-256 of the released file
    "ecgfounder": ("1_lead_ECGFounder.pth", "f863a38897fb49a27fec7e44008ea3c7bdbd29c77fa4a02ecbb8c56df4f37603"),
    "clef": ("clef_medium.ckpt", "51aa5ca6a0d98393ee6ce5acbb24e2c376d79fa8747892ecaf6a0fef61a01917"),
}
LOCAL_HALF_WIDTH_SECONDS = 0.2


def input_hz(name: str) -> int:
    return int(PROTOCOL["model_input_hz"][name])


def centre_mean(sequence: torch.Tensor) -> torch.Tensor:
    """Mean of a (batch, features, frames) sequence over the central +/-0.2 s."""
    frames = sequence.shape[-1]
    centre = frames // 2
    radius = max(1, round(LOCAL_HALF_WIDTH_SECONDS * frames / PROTOCOL["window_seconds"]))
    return sequence[..., centre - radius:centre + radius + 1].mean(-1)


class Classifier(nn.Module):
    """Common part of all five models: input check, shared readout, linear head."""

    def __init__(self, name: str, channels: int, task: str, n_classes: int, local_dim: int, global_dim: int):
        super().__init__()
        self.name, self.channels, self.task, self.n_classes = name, channels, task, n_classes
        self.samples = input_hz(name) * PROTOCOL["window_seconds"]
        self.uses_centre = task == "beat"
        self.head_inputs = (local_dim if self.uses_centre else 0) + global_dim

    def make_head(self) -> None:
        # Created after the backbone, so the head's random initialization does not
        # depend on whether the backbone weights are later replaced.
        self.head = nn.Linear(self.head_inputs, self.n_classes)

    def sequences(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(31.25 frames/s sequence for the centre readout, last feature sequence)."""
        raise NotImplementedError

    def features(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.channels or x.shape[2] != self.samples:
            raise ValueError(f"{self.name} expects (batch, {self.channels}, {self.samples}), got {tuple(x.shape)}")
        local, last = self.sequences(x)
        pooled = last.mean(-1)
        return torch.cat([centre_mean(local), pooled], dim=1) if self.uses_centre else pooled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


# --------------------------------------------------------------------------- scratch models
class ResNet(Classifier):
    def __init__(self, channels: int, task: str, n_classes: int):
        super().__init__("resnet", channels, task, n_classes, local_dim=64, global_dim=256)
        self.encoder = ScratchNet1D(in_channels=channels)        # widths 32-64-64-160-160-256-256
        self.make_head()

    def sequences(self, x):
        e = self.encoder
        x = e.act(e.first_bn(e.first_conv(x)))                    # same order as Net1D.encode
        local = None
        for index, stage in enumerate(e.stages):
            x = stage(x)
            if index == 1:
                local = x                                         # 64 features, 313 frames
        return local, x                                           # last: 256 features, 10 frames


class ResNetTransformer(Classifier):
    def __init__(self, channels: int, task: str, n_classes: int):
        super().__init__("resnet_transformer", channels, task, n_classes, local_dim=128, global_dim=128)
        self.encoder = LongFrameEncoder(in_channels=channels)
        self.make_head()

    def sequences(self, x):
        e = self.encoder                                          # same steps as LongFrameEncoder.forward
        frames = e.resnet.encode(x).transpose(1, 2)               # (batch, 313, 128)
        frames = e.transformer(frames + e.pos[:, :frames.shape[1]])
        sequence = e.norm(frames).transpose(1, 2)                 # (batch, 128, 313)
        return sequence, sequence


class CNNBiGRU(Classifier):
    def __init__(self, channels: int, task: str, n_classes: int):
        super().__init__("cnn_bigru", channels, task, n_classes, local_dim=256, global_dim=256)
        self.encoder = CnnBiGRUEncoder(in_channels=channels)
        self.make_head()

    def sequences(self, x):
        e = self.encoder                                          # same steps as CnnBiGRUEncoder.forward
        frames = e.cnn(x).transpose(1, 2)                         # (batch, 312, 128)
        sequence, _ = e.gru(frames)                               # (batch, 312, 256)
        sequence = sequence.transpose(1, 2)
        return sequence, sequence


# --------------------------------------------------------------------------- foundation models
def load_pretrained_backbone(name: str, channels: int) -> dict[str, torch.Tensor]:
    """Released backbone weights, SHA-256 verified, with the first kernel adapted to C leads."""
    filename, expected = PRETRAINED_FILES[name]
    path = PRETRAINED_DIR / filename
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"{path} has SHA-256 {actual}, expected {expected}")
    if name == "ecgfounder":
        # The released archive stores one NumPy scalar next to the weights. The
        # weights-only loader is allowed to rebuild that scalar type and nothing else.
        allowed = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
                   np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType]
        with torch.serialization.safe_globals(allowed):
            raw = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
        # Drop the 150-label pre-training classifier; the downstream head is new.
        state = {k: v for k, v in raw.items() if not k.startswith("dense.")}
    else:
        raw = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
        if not all(k.startswith("backbone.") for k in raw):
            raise ValueError(f"Unexpected tensor names in {filename}")
        state = {k.removeprefix("backbone."): v for k, v in raw.items()}
    kernel = state["first_conv.conv.weight"]
    if tuple(kernel.shape) != (64, 1, 16):
        raise ValueError(f"{filename} is not the one-lead checkpoint: first kernel {tuple(kernel.shape)}")
    if channels > 1:
        state["first_conv.conv.weight"] = kernel.repeat(1, channels, 1) / channels
    return state


class FoundationModel(Classifier):
    """ECGFounder and CLEF-Medium share the Net1D layout; only their weights differ."""

    def __init__(self, name: str, channels: int, task: str, n_classes: int, pretrained: bool = True):
        super().__init__(name, channels, task, n_classes, local_dim=160, global_dim=1024)
        self.backbone = FoundationNet1D(
            in_channels=channels, base_filters=64, ratio=1,
            filter_list=[64, 160, 160, 400, 400, 1024, 1024], m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
            kernel_size=16, stride=2, groups_width=16, n_classes=150, use_bn=False, use_do=False)
        self.backbone.dense = nn.Identity()                       # pre-training classifier is not used
        if pretrained:
            self.backbone.load_state_dict(load_pretrained_backbone(name, channels), strict=True)
        self.make_head()

    def sequences(self, x):
        b = self.backbone                                         # same steps as Net1D.forward (use_bn=False)
        x = b.first_activation(b.first_conv(x))
        local = None
        for index, stage in enumerate(b.stage_list):
            x = stage(x)
            if index == 2:
                local = x                                         # 160 features, 313 frames
        return local, x                                           # last: 1024 features, 20 frames


# --------------------------------------------------------------------------- public API
def build_model(name: str, channels: int, task: str, n_classes: int, pretrained: bool = True) -> Classifier:
    """Create one classifier. ``pretrained=False`` gives the architecture only (to load a saved fit)."""
    if name not in DISPLAY_NAMES or channels < 1 or task not in ("beat", "af", "cinc"):
        raise ValueError(f"Invalid model configuration: {name=} {channels=} {task=}")
    if name == "resnet":
        return ResNet(channels, task, n_classes)
    if name == "resnet_transformer":
        return ResNetTransformer(channels, task, n_classes)
    if name == "cnn_bigru":
        return CNNBiGRU(channels, task, n_classes)
    return FoundationModel(name, channels, task, n_classes, pretrained=pretrained)


def is_pretrained(name: str) -> bool:
    return name in PRETRAINED_FILES


def pretrained_parameters(model: Classifier) -> list[nn.Parameter]:
    """Parameters that start from released weights (learning rate 1e-5); empty for scratch models."""
    return list(model.backbone.parameters()) if isinstance(model, FoundationModel) else []


def new_parameters(model: Classifier) -> list[nn.Parameter]:
    """Randomly initialized parameters (learning rate 3e-4): the head, or a whole scratch model."""
    taken = {id(p) for p in pretrained_parameters(model)}
    return [p for p in model.parameters() if id(p) not in taken]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def load_trained_model(path: Path, device: str = "cpu") -> Classifier:
    """Rebuild a saved fit (``runs/.../best.pt``) without the pre-training files.

    Example::

        model = load_trained_model("runs/full/seed42/mitdb/ecgfounder/best.pt", "cuda")
        probabilities = model(x).softmax(1)     # x: (batch, channels, samples), z-scored
    """
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(saved["model"], saved["channels"], saved["task"], len(saved["labels"]), pretrained=False)
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.to(device).eval()
