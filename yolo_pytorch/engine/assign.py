from __future__ import annotations

from typing import List, Tuple

import torch


def build_grids(feat_shapes: List[Tuple[int, int]], strides: List[int], device: torch.device) -> List[torch.Tensor]:
    grids: List[torch.Tensor] = []
    for (h, w), s in zip(feat_shapes, strides):
        y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
        grid = torch.stack([x, y], dim=-1).view(-1, 2)  # [HW,2]
        grids.append(grid)
    return grids


def assign_targets(
    targets: torch.Tensor,  # [B, N, 5] class, cx, cy, w, h in normalized image space (0..1)
    feat_shapes: List[Tuple[int, int]],
    strides: List[int],
    anchors: List[torch.Tensor],  # per level [A,2] in pixels
    img_size: int,
    num_classes: int,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    # Returns per-level: target_box [B, HW*A,4], target_obj [B, HW*A,1], target_cls [B, HW*A,C]
    device = targets.device
    batch_size = targets.shape[0]
    # use provided num_classes to keep consistent with model/head outputs

    grids = build_grids(feat_shapes, strides, device)
    tgt_boxes_levels: List[torch.Tensor] = []
    tgt_objs_levels: List[torch.Tensor] = []
    tgt_clss_levels: List[torch.Tensor] = []

    for level, ((h, w), s, anc) in enumerate(zip(feat_shapes, strides, anchors)):
        A = anc.shape[0]
        HW = h * w
        tot = HW * A
        tgt_box = torch.zeros((batch_size, tot, 4), device=device)
        tgt_obj = torch.zeros((batch_size, tot, 1), device=device)
        tgt_cls = torch.zeros((batch_size, tot, num_classes), device=device)

        anchors_wh = anc.to(device) / s  # to feature space
        # For each target, pick best anchor by IoU with anchor box sizes only
        for b in range(batch_size):
            t = targets[b]
            t = t[t[:, 1] > 0]  # filter empty
            if t.numel() == 0:
                continue
            # Convert normalized to pixels
            cx = t[:, 1] * img_size
            cy = t[:, 2] * img_size
            w_pix = t[:, 3] * img_size
            h_pix = t[:, 4] * img_size
            # To level space
            gx = cx / s
            gy = cy / s
            gw = w_pix / s
            gh = h_pix / s
            # choose anchor by ratio closeness
            ratios = torch.stack([gw[:, None] / anchors_wh[:, 0][None, :], gh[:, None] / anchors_wh[:, 1][None, :]], dim=-1)
            best_a = (ratios.clamp(min=1 / 3, max=3).prod(-1)).argmin(dim=1)
            gi = gx.long().clamp(0, w - 1)
            gj = gy.long().clamp(0, h - 1)
            idx = gj * w + gi  # [N]
            linear = idx * A + best_a  # [N]
            tgt_obj[b, linear, 0] = 1.0
            tgt_box[b, linear, 0] = gx - gi.float()  # cx in cell
            tgt_box[b, linear, 1] = gy - gj.float()  # cy in cell
            tgt_box[b, linear, 2] = gw
            tgt_box[b, linear, 3] = gh
            cls_ids = t[:, 0].long()
            tgt_cls[b, linear, cls_ids] = 1.0

        tgt_boxes_levels.append(tgt_box)
        tgt_objs_levels.append(tgt_obj)
        tgt_clss_levels.append(tgt_cls)

    return tgt_boxes_levels, tgt_objs_levels, tgt_clss_levels


