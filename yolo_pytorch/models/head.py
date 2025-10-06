from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

from .layers import conv_bn_act


class DecoupledDetectHead(nn.Module):
    def __init__(self, channels: List[int], num_classes: int, num_anchors: int):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors

        self.stems = nn.ModuleList([conv_bn_act(c, c, 1) for c in channels])
        self.cls_convs = nn.ModuleList([conv_bn_act(c, c, 3) for c in channels])
        self.reg_convs = nn.ModuleList([conv_bn_act(c, c, 3) for c in channels])

        self.cls_preds = nn.ModuleList([nn.Conv2d(c, num_anchors * num_classes, 1) for c in channels])
        self.obj_preds = nn.ModuleList([nn.Conv2d(c, num_anchors * 1, 1) for c in channels])
        self.reg_preds = nn.ModuleList([nn.Conv2d(c, num_anchors * 4, 1) for c in channels])

    def forward(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        outputs: List[torch.Tensor] = []
        for i, x in enumerate(feats):
            x = self.stems[i](x)
            cls_feat = self.cls_convs[i](x)
            reg_feat = self.reg_convs[i](x)
            cls_out = self.cls_preds[i](cls_feat)
            obj_out = self.obj_preds[i](reg_feat)
            reg_out = self.reg_preds[i](reg_feat)
            outputs.append(torch.cat([reg_out, obj_out, cls_out], dim=1))
        return outputs


