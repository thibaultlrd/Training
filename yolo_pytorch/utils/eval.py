from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

from .boxes import xywh_to_xyxy
from .nms import batched_nms


def decode_predictions(
    outputs: List[torch.Tensor],  # per level [B, A*(4+1+C), H, W]
    anchors: List[List[List[int]]],
    strides: List[int],
    img_size: int,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
) -> List[Dict[str, torch.Tensor]]:
    """Decode model outputs to detections."""
    device = outputs[0].device
    batch_size = outputs[0].shape[0]
    num_classes = outputs[0].shape[1] // len(anchors[0]) - 5  # 4 box + 1 obj + C cls
    
    all_detections = []
    
    for b in range(batch_size):
        batch_boxes = []
        batch_scores = []
        batch_class_ids = []
        
        for level, out in enumerate(outputs):
            B, C, H, W = out.shape
            A = len(anchors[level])
            C_per = 4 + 1 + num_classes
            
            # Reshape to [B, A, C_per, H, W]
            out = out.view(B, A, C_per, H, W)
            
            # Extract predictions for this batch
            reg = out[b, :, 0:4].permute(1, 2, 0).reshape(-1, 4)  # [HW*A, 4]
            obj = out[b, :, 4:5].permute(1, 2, 0).reshape(-1, 1)  # [HW*A, 1]
            cls = out[b, :, 5:].permute(1, 2, 0).reshape(-1, num_classes)  # [HW*A, C]
            
            # Convert to probabilities
            obj_scores = torch.sigmoid(obj).squeeze(-1)  # [HW*A]
            cls_scores = torch.sigmoid(cls)  # [HW*A, C]
            
            # Combined scores
            scores = obj_scores.unsqueeze(-1) * cls_scores  # [HW*A, C]
            
            # Filter by confidence
            max_scores, class_ids = scores.max(dim=1)
            mask = max_scores > conf_threshold
            
            if not mask.any():
                continue
                
            reg = reg[mask]
            obj_scores = obj_scores[mask]
            class_ids = class_ids[mask]
            max_scores = max_scores[mask]
            
            # Convert to absolute coordinates
            stride = strides[level]
            grid_y, grid_x = torch.meshgrid(
                torch.arange(H, device=device), 
                torch.arange(W, device=device), 
                indexing="ij"
            )
            grid = torch.stack([grid_x, grid_y], dim=-1).view(-1, 2)  # [HW, 2]
            
            # Repeat grid for each anchor
            grid = grid.repeat_interleave(A, dim=0)  # [HW*A, 2]
            grid = grid[mask]
            
            # Decode box coordinates
            cx = (grid[:, 0] + reg[:, 0]) * stride
            cy = (grid[:, 1] + reg[:, 1]) * stride
            w = reg[:, 2] * stride
            h = reg[:, 3] * stride
            
            # Convert to xyxy
            boxes = torch.stack([cx - w/2, cy - h/2, cx + w/2, cy + h/2], dim=-1)
            
            batch_boxes.append(boxes)
            batch_scores.append(max_scores)
            batch_class_ids.append(class_ids)
        
        if batch_boxes:
            batch_boxes = torch.cat(batch_boxes, dim=0)
            batch_scores = torch.cat(batch_scores, dim=0)
            batch_class_ids = torch.cat(batch_class_ids, dim=0)
            
            # Apply NMS
            boxes, scores, class_ids = batched_nms(
                batch_boxes, batch_scores, batch_class_ids, 
                iou_threshold=iou_threshold
            )
            
            all_detections.append({
                'boxes': boxes,
                'scores': scores,
                'class_ids': class_ids,
            })
        else:
            all_detections.append({
                'boxes': torch.empty(0, 4, device=device),
                'scores': torch.empty(0, device=device),
                'class_ids': torch.empty(0, dtype=torch.long, device=device),
            })
    
    return all_detections


def compute_map(
    predictions: List[Dict[str, torch.Tensor]],
    targets: List[torch.Tensor],  # [B, N, 5] class, cx, cy, w, h normalized
    iou_thresholds: List[float] = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95],
    img_size: int = 256,
) -> Dict[str, float]:
    """Compute COCO-style mAP."""
    if not predictions or not targets:
        return {'mAP': 0.0, 'AP50': 0.0, 'AP75': 0.0}
    
    device = predictions[0]['boxes'].device
    num_classes = 1  # For foetus dataset
    
    # Convert targets to absolute coordinates
    all_targets = []
    for target in targets:
        if target.numel() == 0:
            all_targets.append(torch.empty(0, 5, device=device))
            continue
        target_abs = target.clone()
        target_abs[:, 1:] *= img_size  # Convert normalized to absolute
        # Convert cx,cy,w,h to xyxy
        cx, cy, w, h = target_abs[:, 1], target_abs[:, 2], target_abs[:, 3], target_abs[:, 4]
        x1, y1 = cx - w/2, cy - h/2
        x2, y2 = cx + w/2, cy + h/2
        target_xyxy = torch.stack([x1, y1, x2, y2], dim=-1)
        target_abs = torch.cat([target_abs[:, :1], target_xyxy], dim=-1)
        all_targets.append(target_abs)
    
    # Compute AP for each IoU threshold
    aps = []
    for iou_thresh in iou_thresholds:
        tp = torch.zeros(len(predictions), device=device)
        fp = torch.zeros(len(predictions), device=device)
        num_targets = sum(len(t) for t in all_targets)
        
        if num_targets == 0:
            aps.append(0.0)
            continue
        
        # For each prediction
        for i, (pred, target) in enumerate(zip(predictions, all_targets)):
            if pred['boxes'].numel() == 0:
                continue
                
            # Compute IoU with targets
            if target.numel() > 0:
                ious = box_iou_xyxy(pred['boxes'], target[:, 1:])
                max_ious, matched_targets = ious.max(dim=1)
                
                # Count TP/FP
                for j, (iou, matched_idx) in enumerate(zip(max_ious, matched_targets)):
                    if iou > iou_thresh:
                        tp[i] += 1
                    else:
                        fp[i] += 1
            else:
                fp[i] += len(pred['boxes'])
        
        # Compute precision and recall
        total_tp = tp.sum().item()
        total_fp = fp.sum().item()
        
        if total_tp + total_fp > 0:
            precision = total_tp / (total_tp + total_fp)
            recall = total_tp / num_targets if num_targets > 0 else 0
            ap = precision * recall  # Simplified AP calculation
        else:
            ap = 0.0
        
        aps.append(ap)
    
    # Compute mAP
    map_score = sum(aps) / len(aps) if aps else 0.0
    ap50 = aps[0] if aps else 0.0
    ap75 = aps[5] if len(aps) > 5 else 0.0
    
    return {
        'mAP': map_score,
        'AP50': ap50,
        'AP75': ap75,
    }
