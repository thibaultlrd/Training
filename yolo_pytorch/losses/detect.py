from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from yolo_pytorch.utils.boxes import ciou_loss


class DetectionLoss(nn.Module):
    def __init__(self, num_classes: int, anchors: List[List[List[int]]], strides: List[int]):
        super().__init__()
        self.num_classes = num_classes
        self.strides = strides
        # anchors as tensors per level [A,2]
        self.anchors = [torch.tensor(a, dtype=torch.float32) for a in anchors]

    def forward(
        self,
        outputs: List[torch.Tensor],  # per level [B, A*(4+1+C), H, W]
        tgt_box: List[torch.Tensor],
        tgt_obj: List[torch.Tensor],
        tgt_cls: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        device = outputs[0].device
        total_box = torch.tensor(0.0, device=device)
        total_obj = torch.tensor(0.0, device=device)
        total_cls = torch.tensor(0.0, device=device)

        for level, out in enumerate(outputs):
            B, C, H, W = out.shape
            A = self.anchors[level].shape[0]
            C_per = 4 + 1 + self.num_classes
            assert C == A * C_per
            out = out.view(B, A, C_per, H, W)
            reg = out[:, :, 0:4].permute(0, 3, 4, 1, 2).reshape(B, H * W * A, 4)
            obj = out[:, :, 4:5].permute(0, 3, 4, 1, 2).reshape(B, H * W * A, 1)
            cls = out[:, :, 5:].permute(0, 3, 4, 1, 2).reshape(B, H * W * A, self.num_classes)

            tbox = tgt_box[level]
            tobj = tgt_obj[level]
            tcls = tgt_cls[level]

            # box loss only where object exists
            mask = tobj.squeeze(-1) > 0
            if mask.any():
                total_box = total_box + ciou_loss(reg[mask], tbox[mask]).mean()
            total_obj = total_obj + F.binary_cross_entropy_with_logits(obj, tobj)
            if self.num_classes > 1:
                total_cls = total_cls + F.binary_cross_entropy_with_logits(cls, tcls)

        loss = total_box + total_obj + total_cls
        return loss, {"lbox": total_box, "lobj": total_obj, "lcls": total_cls}


