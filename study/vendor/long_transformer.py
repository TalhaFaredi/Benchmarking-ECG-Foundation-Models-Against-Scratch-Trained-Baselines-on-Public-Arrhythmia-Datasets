"""Same Net1D ResNet as the first baseline, plus a Transformer over its frames.

No pretrained weights. The ResNet still builds the local features. The
Transformer mixes those frames before they are averaged into one vector.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .scratch_net1d import Net1D


class LongFrameEncoder(nn.Module):
    """ResNet stops at 8x downsampling, so a 10 s strip stays about 300 frames.

    The earlier Transformer saw 10 frames. Attention cannot use time that the
    ResNet has already pooled away.
    """

    def __init__(self, in_channels: int = 1):
        super().__init__()
        self.resnet = Net1D(
            in_channels=in_channels,
            base_filters=64,
            filter_list=(64, 128, 128),
            m_blocks_list=(2, 2, 2),
            kernel_size=16,
            stride=2,
            groups_width=16,
            stage_strides=(2, 2, 1),
        )
        dim = self.resnet.feature_dim
        self.max_frames = 512
        self.pos = nn.Parameter(torch.zeros(1, self.max_frames, dim))
        nn.init.normal_(self.pos, std=0.02)
        block = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=4,
            dim_feedforward=dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(block, num_layers=4, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        frames = self.resnet.encode(x).transpose(1, 2)
        if frames.shape[1] > self.max_frames:
            raise RuntimeError(f"got {frames.shape[1]} frames, pos embed holds {self.max_frames}")
        frames = frames + self.pos[:, : frames.shape[1]]
        frames = self.transformer(frames)
        return self.norm(frames).mean(1)
