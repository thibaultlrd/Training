from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import DataLoader

from .assign import assign_targets
from yolo_pytorch.losses.detect import DetectionLoss


def short_train(
    model: torch.nn.Module,
    dataloader: DataLoader,
    cfg: Dict[str, Any],
    device: torch.device,
    steps: int = 10,
) -> None:
    model.train()
    train_cfg = cfg.get("train", {})
    mcfg = cfg.get("model", {})
    anchors = mcfg.get("anchors")
    num_classes = int(mcfg.get("num_classes", 80))

    optimizer = torch.optim.SGD(model.parameters(), lr=float(train_cfg.get("lr", 0.01)), momentum=0.937, nesterov=True, weight_decay=float(train_cfg.get("weight_decay", 5e-4)))

    # strides for P3,P4,P5 typical are [8,16,32]
    strides = [8, 16, 32]
    criterion = DetectionLoss(num_classes, anchors, strides).to(device)

    it = iter(dataloader)
    for step in range(steps):
        try:
            images, labels = next(it)
        except StopIteration:
            it = iter(dataloader)
            images, labels = next(it)

        images = images.to(device)
        # labels: [B, N, 5] in normalized cx,cy,w,h
        labels = labels.to(device)
        B = images.shape[0]

        outputs = model(images)
        feat_shapes: List[Tuple[int, int]] = [(o.shape[2], o.shape[3]) for o in outputs]

        # prepare anchors per level as tensors
        anchors_t = [torch.tensor(a, dtype=torch.float32, device=device) for a in anchors]
        img_size = int(cfg.get("data", {}).get("img_size", 640))
        tgt_box, tgt_obj, tgt_cls = assign_targets(labels, feat_shapes, strides, anchors_t, img_size, num_classes)

        loss, parts = criterion(outputs, tgt_box, tgt_obj, tgt_cls)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        print(f"step {step+1}/{steps} - loss: {loss.item():.4f} (box {parts['lbox'].item():.4f}, obj {parts['lobj'].item():.4f}, cls {parts['lcls'].item():.4f})")


