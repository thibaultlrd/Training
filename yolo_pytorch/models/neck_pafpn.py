from __future__ import annotations

import torch
import torch.nn as nn

from .layers import conv_bn_act


class SimplePAFPN(nn.Module):
    def __init__(self, channels: tuple[int, int, int]):
        super().__init__()
        c3, c4, c5 = channels
        self.reduce_p5 = conv_bn_act(c5, c4, 1)
        self.fuse_p4 = conv_bn_act(c4, c4, 3)
        self.reduce_p4 = conv_bn_act(c4, c3, 1)
        self.fuse_p3 = conv_bn_act(c3, c3, 3)

        self.down_p3 = conv_bn_act(c3, c4, 3, stride=2)
        self.out_p4 = conv_bn_act(c4, c4, 3)
        self.down_p4 = conv_bn_act(c4, c5, 3, stride=2)
        self.out_p5 = conv_bn_act(c5, c5, 3)

    def forward(self, p3: torch.Tensor, p4: torch.Tensor, p5: torch.Tensor):
        up_p5 = torch.nn.functional.interpolate(self.reduce_p5(p5), scale_factor=2.0, mode="nearest")
        p4 = self.fuse_p4(p4 + up_p5)

        up_p4 = torch.nn.functional.interpolate(self.reduce_p4(p4), scale_factor=2.0, mode="nearest")
        p3 = self.fuse_p3(p3 + up_p4)

        n4 = self.out_p4(self.down_p3(p3) + p4)
        n5 = self.out_p5(self.down_p4(n4) + p5)
        return p3, n4, n5


