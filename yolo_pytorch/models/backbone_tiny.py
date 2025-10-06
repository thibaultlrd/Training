from __future__ import annotations

import torch
import torch.nn as nn

from .layers import conv_bn_act, CSPBottleneckTiny, Downsample


class TinyBackbone(nn.Module):
    """Lightweight CSP-like tiny backbone producing P3, P4, P5 feature maps."""

    def __init__(self, width_mul: float = 0.5):
        super().__init__()
        c1 = int(64 * width_mul)
        c2 = int(128 * width_mul)
        c3 = int(256 * width_mul)
        c4 = int(512 * width_mul)

        self.stem = conv_bn_act(3, c1, 3, 2)
        self.stage2_down = Downsample(c1, c2)
        self.stage2 = CSPBottleneckTiny(c2)
        self.stage3_down = Downsample(c2, c3)
        self.stage3 = CSPBottleneckTiny(c3)
        self.stage4_down = Downsample(c3, c4)
        self.stage4 = CSPBottleneckTiny(c4)

    def forward(self, x: torch.Tensor):
        x = self.stem(x)
        x = self.stage2_down(x)
        p3 = self.stage2(x)
        x = self.stage3_down(p3)
        p4 = self.stage3(x)
        x = self.stage4_down(p4)
        p5 = self.stage4(x)
        return p3, p4, p5


