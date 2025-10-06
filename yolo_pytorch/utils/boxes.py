from __future__ import annotations

import torch


def xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    # boxes [..., 4] in cx, cy, w, h
    c = boxes[..., :2]
    s = boxes[..., 2:4]
    top_left = c - s / 2
    bottom_right = c + s / 2
    return torch.cat([top_left, bottom_right], dim=-1)


def box_iou_xyxy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # a[N,4], b[M,4]
    tl = torch.max(a[:, None, :2], b[None, :, :2])
    br = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (br - tl).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    union = area_a[:, None] + area_b[None, :] - inter + 1e-7
    return inter / union


def ciou_loss(pred_xywh: torch.Tensor, target_xywh: torch.Tensor) -> torch.Tensor:
    # pred/target [...,4] in cx,cy,w,h normalized to feature cell units
    p_xyxy = xywh_to_xyxy(pred_xywh)
    t_xyxy = xywh_to_xyxy(target_xywh)
    iou = box_iou_xyxy(p_xyxy.view(-1, 4), t_xyxy.view(-1, 4)).diag().view_as(pred_xywh[..., 0])
    # distance between centers
    rho2 = ((pred_xywh[..., 0] - target_xywh[..., 0]) ** 2 + (pred_xywh[..., 1] - target_xywh[..., 1]) ** 2)
    # enclosing box diagonal
    enc_tl = torch.min(p_xyxy[..., :2], t_xyxy[..., :2])
    enc_br = torch.max(p_xyxy[..., 2:], t_xyxy[..., 2:])
    c2 = ((enc_br[..., 0] - enc_tl[..., 0]) ** 2 + (enc_br[..., 1] - enc_tl[..., 1]) ** 2) + 1e-7
    # aspect ratio consistency
    v = (4 / (torch.pi ** 2)) * (torch.atan(target_xywh[..., 2] / (target_xywh[..., 3] + 1e-7)) - torch.atan(pred_xywh[..., 2] / (pred_xywh[..., 3] + 1e-7))) ** 2
    with torch.no_grad():
        alpha = v / (1 - iou + v + 1e-7)
    ciou = iou - rho2 / c2 - alpha * v
    return 1 - ciou.clamp(0, 1)


