from __future__ import annotations

from typing import List, Tuple

import torch


def batched_nms(
    boxes: torch.Tensor,  # [N, 4] in xyxy format
    scores: torch.Tensor,  # [N]
    class_ids: torch.Tensor,  # [N]
    iou_threshold: float = 0.5,
    max_detections: int = 300,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched NMS across classes."""
    if boxes.numel() == 0:
        return torch.empty(0, 4, device=boxes.device), torch.empty(0, device=scores.device), torch.empty(0, dtype=torch.long, device=class_ids.device)
    
    # Sort by scores descending
    _, indices = scores.sort(descending=True)
    boxes = boxes[indices]
    scores = scores[indices]
    class_ids = class_ids[indices]
    
    keep_indices = []
    for class_id in class_ids.unique():
        mask = class_ids == class_id
        class_boxes = boxes[mask]
        class_scores = scores[mask]
        
        if class_boxes.numel() == 0:
            continue
            
        # Single-class NMS
        keep = nms_single_class(class_boxes, class_scores, iou_threshold)
        class_keep_indices = torch.where(mask)[0][keep]
        keep_indices.append(class_keep_indices)
    
    if not keep_indices:
        return torch.empty(0, 4, device=boxes.device), torch.empty(0, device=scores.device), torch.empty(0, dtype=torch.long, device=class_ids.device)
    
    keep_indices = torch.cat(keep_indices)
    keep_indices = keep_indices[:max_detections]
    
    return boxes[keep_indices], scores[keep_indices], class_ids[keep_indices]


def nms_single_class(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    """Single-class NMS."""
    if boxes.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=boxes.device)
    
    # Sort by scores descending
    _, indices = scores.sort(descending=True)
    boxes = boxes[indices]
    
    keep = []
    while boxes.numel() > 0:
        # Keep the box with highest score
        keep.append(indices[0].item())
        
        if boxes.shape[0] == 1:
            break
            
        # Compute IoU with remaining boxes
        ious = box_iou_xyxy(boxes[0:1], boxes[1:])
        
        # Remove boxes with IoU > threshold
        mask = ious.squeeze(0) <= iou_threshold
        boxes = boxes[1:][mask]
        indices = indices[1:][mask]
    
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def box_iou_xyxy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute IoU between boxes in xyxy format."""
    # a[N,4], b[M,4]
    tl = torch.max(a[:, None, :2], b[None, :, :2])
    br = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (br - tl).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    union = area_a[:, None] + area_b[None, :] - inter + 1e-7
    return inter / union
