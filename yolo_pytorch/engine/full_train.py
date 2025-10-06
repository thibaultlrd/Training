from __future__ import annotations

from typing import Any, Dict

import torch
from torch.utils.data import DataLoader

from .assign import assign_targets
from yolo_pytorch.losses.detect import DetectionLoss


def train_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: DetectionLoss,
    cfg: Dict[str, Any],
    device: torch.device,
    epoch: int,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_box = 0.0
    total_obj = 0.0
    total_cls = 0.0
    num_batches = 0

    anchors = cfg.get("model", {}).get("anchors")
    strides = [8, 16, 32]
    img_size = int(cfg.get("data", {}).get("img_size", 320))

    for batch_idx, (images, labels) in enumerate(dataloader):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        
        # Get feature shapes for assignment
        feat_shapes = [(o.shape[2], o.shape[3]) for o in outputs]
        anchors_t = [torch.tensor(a, dtype=torch.float32, device=device) for a in anchors]
        num_classes = cfg.get("model", {}).get("num_classes", 1)
        
        # Assign targets
        tgt_box, tgt_obj, tgt_cls = assign_targets(labels, feat_shapes, strides, anchors_t, img_size, num_classes)
        
        # Compute loss
        loss, parts = criterion(outputs, tgt_box, tgt_obj, tgt_cls)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_box += parts['lbox'].item()
        total_obj += parts['lobj'].item()
        total_cls += parts['lcls'].item()
        num_batches += 1

        if batch_idx % 10 == 0:
            print(f"Epoch {epoch}, Batch {batch_idx}/{len(dataloader)}: loss={loss.item():.4f} "
                  f"(box={parts['lbox'].item():.4f}, obj={parts['lobj'].item():.4f}, cls={parts['lcls'].item():.4f})")

    return {
        'loss': total_loss / num_batches,
        'box': total_box / num_batches,
        'obj': total_obj / num_batches,
        'cls': total_cls / num_batches,
    }


def full_train(
    model: torch.nn.Module,
    dataloader: DataLoader,
    cfg: Dict[str, Any],
    device: torch.device,
) -> None:
    train_cfg = cfg.get("train", {})
    mcfg = cfg.get("model", {})
    anchors = mcfg.get("anchors")
    num_classes = int(mcfg.get("num_classes", 1))

    # Setup optimizer
    lr = float(train_cfg.get("lr", 0.01))
    wd = float(train_cfg.get("weight_decay", 5e-4))
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.937, nesterov=True, weight_decay=wd)

    # Setup loss
    strides = [8, 16, 32]
    criterion = DetectionLoss(num_classes, anchors, strides).to(device)

    epochs = int(train_cfg.get("epochs", 10))
    
    print(f"Starting training for {epochs} epochs with {len(dataloader)} batches per epoch")
    print(f"Model input size: {cfg.get('data', {}).get('img_size', 320)}x{cfg.get('data', {}).get('img_size', 320)}")
    print(f"Batch size: {train_cfg.get('batch_size', 4)}")
    print(f"Learning rate: {lr}")

    for epoch in range(epochs):
        metrics = train_epoch(model, dataloader, optimizer, criterion, cfg, device, epoch + 1)
        print(f"Epoch {epoch + 1}/{epochs} completed - "
              f"Avg Loss: {metrics['loss']:.4f} "
              f"(Box: {metrics['box']:.4f}, Obj: {metrics['obj']:.4f}, Cls: {metrics['cls']:.4f})")
        print("-" * 80)
