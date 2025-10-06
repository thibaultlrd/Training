from __future__ import annotations

import os
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader

from .assign import assign_targets
from yolo_pytorch.losses.detect import DetectionLoss
from yolo_pytorch.utils.eval_fixed import decode_predictions, compute_map
from yolo_pytorch.utils.logging import CheckpointManager, Logger


def validate_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    criterion: DetectionLoss,
    cfg: Dict[str, Any],
    device: torch.device,
    max_batches: int = 5,  # Limit batches for testing
) -> Dict[str, float]:
    """Validate model for one epoch."""
    model.eval()
    total_loss = 0.0
    total_box = 0.0
    total_obj = 0.0
    total_cls = 0.0
    num_batches = 0
    
    all_predictions = []
    all_targets = []
    
    anchors = cfg.get("model", {}).get("anchors")
    strides = [8, 16, 32]
    img_size = int(cfg.get("data", {}).get("img_size", 256))
    num_classes = cfg.get("model", {}).get("num_classes", 1)
    
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(dataloader):
            if batch_idx >= max_batches:  # Limit batches for testing
                break
                
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            
            # Compute loss
            feat_shapes = [(o.shape[2], o.shape[3]) for o in outputs]
            anchors_t = [torch.tensor(a, dtype=torch.float32, device=device) for a in anchors]
            tgt_box, tgt_obj, tgt_cls = assign_targets(labels, feat_shapes, strides, anchors_t, img_size, num_classes)
            
            loss, parts = criterion(outputs, tgt_box, tgt_obj, tgt_cls)
            
            total_loss += loss.item()
            total_box += parts['lbox'].item()
            total_obj += parts['lobj'].item()
            total_cls += parts['lcls'].item()
            num_batches += 1
            
            print(f"Val Batch {batch_idx+1}/{max_batches}: loss={loss.item():.4f}")
            
            # Decode predictions for evaluation
            predictions = decode_predictions(outputs, anchors, strides, img_size)
            all_predictions.extend(predictions)
            all_targets.extend([labels[i] for i in range(labels.shape[0])])
    
    # Compute mAP
    map_metrics = compute_map(all_predictions, all_targets, img_size=img_size)
    
    return {
        'val_loss': total_loss / num_batches,
        'val_box': total_box / num_batches,
        'val_obj': total_obj / num_batches,
        'val_cls': total_cls / num_batches,
        'mAP': map_metrics['mAP'],
        'AP50': map_metrics['AP50'],
        'AP75': map_metrics['AP75'],
    }


def train_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: DetectionLoss,
    cfg: Dict[str, Any],
    device: torch.device,
    epoch: int,
    max_batches: int = 10,  # Limit batches for testing
) -> Dict[str, float]:
    """Train model for one epoch."""
    model.train()
    total_loss = 0.0
    total_box = 0.0
    total_obj = 0.0
    total_cls = 0.0
    num_batches = 0

    anchors = cfg.get("model", {}).get("anchors")
    strides = [8, 16, 32]
    img_size = int(cfg.get("data", {}).get("img_size", 256))
    num_classes = cfg.get("model", {}).get("num_classes", 1)

    for batch_idx, (images, labels) in enumerate(dataloader):
        if batch_idx >= max_batches:  # Limit batches for testing
            break
            
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        
        # Get feature shapes for assignment
        feat_shapes = [(o.shape[2], o.shape[3]) for o in outputs]
        anchors_t = [torch.tensor(a, dtype=torch.float32, device=device) for a in anchors]
        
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

        print(f"Epoch {epoch}, Batch {batch_idx+1}/{max_batches}: loss={loss.item():.4f} "
              f"(box={parts['lbox'].item():.4f}, obj={parts['lobj'].item():.4f}, cls={parts['lcls'].item():.4f})")

    return {
        'train_loss': total_loss / num_batches,
        'train_box': total_box / num_batches,
        'train_obj': total_obj / num_batches,
        'train_cls': total_cls / num_batches,
    }


def train_with_checkpointing(
    model: torch.nn.Module,
    train_dataloader: DataLoader,
    cfg: Dict[str, Any],
    device: torch.device,
    save_dir: str = "runs/train",
) -> None:
    """Training loop with checkpointing only (no validation)."""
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

    # Setup checkpointing and logging
    checkpoint_manager = CheckpointManager(os.path.join(save_dir, "checkpoints"))
    logger = Logger(os.path.join(save_dir, "logs"))

    epochs = int(train_cfg.get("epochs", 3))  # Reduced epochs for testing
    best_loss = float('inf')
    
    logger.log(f"Starting training for {epochs} epochs")
    logger.log(f"Model input size: {cfg.get('data', {}).get('img_size', 256)}x{cfg.get('data', {}).get('img_size', 256)}")
    logger.log(f"Batch size: {train_cfg.get('batch_size', 8)}")
    logger.log(f"Learning rate: {lr}")
    logger.log(f"Train samples: {len(train_dataloader.dataset)}")

    for epoch in range(epochs):
        # Training
        train_metrics = train_epoch(model, train_dataloader, optimizer, criterion, cfg, device, epoch + 1, max_batches=5)
        
        # Check if best model (based on training loss)
        current_loss = train_metrics['train_loss']
        is_best = current_loss < best_loss
        if is_best:
            best_loss = current_loss
        
        # Save checkpoint
        checkpoint_path = checkpoint_manager.save_checkpoint(
            model, optimizer, epoch + 1, train_metrics, is_best=is_best
        )
        
        # Log metrics
        logger.log_metrics(epoch + 1, train_metrics)
        logger.log(f"Best loss so far: {best_loss:.4f}")
        logger.log(f"Checkpoint saved: {checkpoint_path}")
        logger.log("-" * 80)

    logger.log(f"Training completed. Best loss: {best_loss:.4f}")
