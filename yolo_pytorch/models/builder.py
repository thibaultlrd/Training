from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn as nn

from .backbone_tiny import TinyBackbone
from .neck_pafpn import SimplePAFPN
from .head import DecoupledDetectHead


class YOLOModel(nn.Module):
    def __init__(self, num_classes: int, width_multiple: float, anchors: List[List[List[int]]]):
        super().__init__()
        self.anchors = anchors
        self.num_anchors = len(anchors[0])

        self.backbone = TinyBackbone(width_mul=width_multiple)

        c3 = int(128 * width_multiple)
        c4 = int(256 * width_multiple)
        c5 = int(512 * width_multiple)
        self.neck = SimplePAFPN((c3, c4, c5))
        self.head = DecoupledDetectHead([c3, c4, c5], num_classes, self.num_anchors)

    def forward(self, x: torch.Tensor):
        p3, p4, p5 = self.backbone(x)
        f3, f4, f5 = self.neck(p3, p4, p5)
        out = self.head([f3, f4, f5])
        return out


def build_model(cfg: Dict[str, Any]) -> nn.Module:
    mcfg = cfg.get("model", {})
    num_classes = int(mcfg.get("num_classes", 80))
    width_multiple = float(mcfg.get("width_multiple", 0.5))
    anchors = mcfg.get("anchors")
    if anchors is None:
        anchors = [
            [[10, 13], [16, 30], [33, 23]],
            [[30, 61], [62, 45], [59, 119]],
            [[116, 90], [156, 198], [373, 326]],
        ]
    return YOLOModel(num_classes=num_classes, width_multiple=width_multiple, anchors=anchors)


