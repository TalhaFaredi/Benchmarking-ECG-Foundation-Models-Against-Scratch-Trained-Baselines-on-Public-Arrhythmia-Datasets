"""CNN stem plus a bidirectional GRU. No pretrained weights.

The CNN reduces a 10-second, 2500-sample strip by 8x, to about 312 frames.
The BiGRU reads that frame sequence forward and backward. A mean over time
feeds the class head. Input shape is (batch, channels, 2500).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel: int):
        super().__init__()
        padding = kernel // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel, padding=padding, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CnnBiGRUEncoder(nn.Module):
    def __init__(self, hidden: int = 128, layers: int = 2, dropout: float = 0.1, in_channels: int = 1):
        super().__init__()
        self.cnn = nn.Sequential(
            ConvBlock(in_channels, 32, 7),
            ConvBlock(32, 64, 5),
            ConvBlock(64, 128, 3),
        )
        self.gru = nn.GRU(
            input_size=128,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.feature_dim = hidden * 2
        self.hidden = hidden
        self.layers = layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        frames = self.cnn(x).transpose(1, 2)
        sequence, _hidden = self.gru(frames)
        return sequence.mean(dim=1)
