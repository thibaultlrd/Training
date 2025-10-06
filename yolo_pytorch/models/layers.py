from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


def conv_bn_act(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 1,
    stride: int = 1,
    padding: int | None = None,
    groups: int = 1,
    activation: str = "silu",
) -> nn.Sequential:
    if padding is None:
        padding = (kernel_size - 1) // 2
    act: nn.Module
    if activation == "silu":
        act = nn.SiLU(inplace=True)
    elif activation == "relu":
        act = nn.ReLU(inplace=True)
    else:
        act = nn.Identity()
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False),
        nn.BatchNorm2d(out_channels),
        act,
    )


class CSPBottleneckTiny(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        hidden = channels // 2
        self.conv1 = conv_bn_act(channels, hidden, 1)
        self.conv2 = conv_bn_act(hidden, channels, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(x)
        y = self.conv2(y)
        return x + y


class Downsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = conv_bn_act(in_channels, out_channels, 3, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


