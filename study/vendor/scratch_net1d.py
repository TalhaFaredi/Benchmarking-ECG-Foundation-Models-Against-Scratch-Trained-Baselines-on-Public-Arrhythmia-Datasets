"""ECG Founder Net1D (1D residual network), from PKUDigitalHealth/ECGFounder.

The block layout matches their net1d.py: same-padded conv, Swish, squeeze-and-excitation,
and a residual path. Width is the smaller published variant so a from-scratch baseline
fits this machine. Their public checkpoint turns batch-norm off; we leave it on because
this run trains from random weights.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MyConv1dPadSame(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, groups=1):
        super().__init__()
        self.stride = stride
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, groups=groups)

    def forward(self, x):
        in_dim = x.shape[-1]
        out_dim = (in_dim + self.stride - 1) // self.stride
        pad = max(0, (out_dim - 1) * self.stride + self.kernel_size - in_dim)
        x = F.pad(x, (pad // 2, pad - pad // 2))
        return self.conv(x)


class MyMaxPool1dPadSame(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.pool = nn.MaxPool1d(kernel_size)

    def forward(self, x):
        pad = max(0, self.kernel_size - 1)
        x = F.pad(x, (pad // 2, pad - pad // 2))
        return self.pool(x)


class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, ratio, kernel_size, stride, groups, downsample, is_first_block=False, use_bn=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.downsample = downsample
        self.stride = stride if downsample else 1
        self.is_first_block = is_first_block
        self.use_bn = use_bn
        middle = int(out_channels * ratio)

        self.bn1 = nn.BatchNorm1d(in_channels)
        self.conv1 = MyConv1dPadSame(in_channels, middle, 1, 1)
        self.bn2 = nn.BatchNorm1d(middle)
        self.conv2 = MyConv1dPadSame(middle, middle, kernel_size, self.stride, groups=groups)
        self.bn3 = nn.BatchNorm1d(middle)
        self.conv3 = MyConv1dPadSame(middle, out_channels, 1, 1)
        self.act = Swish()
        reduced = max(1, out_channels // 2)
        self.se_fc1 = nn.Linear(out_channels, reduced)
        self.se_fc2 = nn.Linear(reduced, out_channels)
        if downsample:
            self.max_pool = MyMaxPool1dPadSame(self.stride)

    def forward(self, x):
        identity = x
        out = x
        if not self.is_first_block:
            if self.use_bn:
                out = self.bn1(out)
            out = self.conv1(self.act(out))
        if self.use_bn:
            out = self.bn2(out)
        out = self.conv2(self.act(out))
        if self.use_bn:
            out = self.bn3(out)
        out = self.conv3(self.act(out))

        se = out.mean(-1)
        se = torch.sigmoid(self.se_fc2(self.act(self.se_fc1(se))))
        out = out * se.unsqueeze(-1)

        if self.downsample:
            identity = self.max_pool(identity)
        if self.out_channels != self.in_channels:
            identity = identity.transpose(-1, -2)
            extra = self.out_channels - self.in_channels
            identity = F.pad(identity, (extra // 2, extra - extra // 2))
            identity = identity.transpose(-1, -2)
        return out + identity


class BasicStage(nn.Module):
    def __init__(self, in_channels, out_channels, ratio, kernel_size, stride, groups, i_stage, m_blocks, use_bn=True):
        super().__init__()
        blocks = []
        for i_block in range(m_blocks):
            first = i_stage == 0 and i_block == 0
            down = i_block == 0
            blocks.append(
                BasicBlock(
                    in_channels if down else out_channels,
                    out_channels,
                    ratio,
                    kernel_size,
                    stride if down else 1,
                    groups,
                    down,
                    is_first_block=first,
                    use_bn=use_bn,
                )
            )
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class Net1D(nn.Module):
    """Trunk only. Heads are attached outside so one trunk can serve every dataset."""

    def __init__(
        self,
        in_channels=1,
        base_filters=32,
        ratio=1,
        filter_list=(32, 64, 64, 160, 160, 256, 256),
        m_blocks_list=(2, 2, 2, 2, 2, 2, 2),
        kernel_size=16,
        stride=2,
        groups_width=16,
        use_bn=True,
        stage_strides=None,
    ):
        super().__init__()
        self.feature_dim = filter_list[-1]
        self.first_conv = MyConv1dPadSame(in_channels, base_filters, kernel_size, stride=2)
        self.first_bn = nn.BatchNorm1d(base_filters)
        self.act = Swish()
        stages = []
        channels = base_filters
        for i, (out_channels, n_blocks) in enumerate(zip(filter_list, m_blocks_list)):
            groups = max(1, out_channels // groups_width)
            this_stride = stride if stage_strides is None else stage_strides[i]
            stages.append(
                BasicStage(channels, out_channels, ratio, kernel_size, this_stride, groups, i, n_blocks, use_bn=use_bn)
            )
            channels = out_channels
        self.stages = nn.ModuleList(stages)

    def encode(self, x):
        """Frame sequence before pooling. Shape is (batch, channels, frames)."""
        x = self.act(self.first_bn(self.first_conv(x)))
        for stage in self.stages:
            x = stage(x)
        return x

    def forward(self, x):
        return self.encode(x).mean(-1)
