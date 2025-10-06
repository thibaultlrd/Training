from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn


def run_minimal_training(
    model: nn.Module,
    cfg: Dict[str, Any],
    device: torch.device,
    steps: int = 3,
) -> None:
    model.train()
    train_cfg = cfg.get("train", {})
    data_cfg = cfg.get("data", {})

    img_size = int(data_cfg.get("img_size", 640))
    batch_size = int(train_cfg.get("batch_size", 2))

    lr = float(train_cfg.get("lr", 0.01))
    wd = float(train_cfg.get("weight_decay", 5e-4))
    optim_name = str(train_cfg.get("optimizer", "sgd")).lower()

    if optim_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    elif optim_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.937, nesterov=True, weight_decay=wd)

    scaler: torch.cuda.amp.GradScaler | None = None
    use_amp = bool(train_cfg.get("amp", True)) and (device.type == "cuda")
    if use_amp:
        scaler = torch.cuda.amp.GradScaler()

    for step in range(steps):
        dummy = torch.randn(batch_size, 3, img_size, img_size, device=device)
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            with torch.autocast(device_type=device.type, dtype=torch.float16):
                outputs = model(dummy)
                loss = _synthetic_detection_loss(outputs)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(dummy)
            loss = _synthetic_detection_loss(outputs)
            loss.backward()
            optimizer.step()
        print(f"step {step+1}/{steps} - synthetic loss: {loss.item():.4f}")


def _synthetic_detection_loss(outputs: list[torch.Tensor]) -> torch.Tensor:
    # Simple L2 loss over predictions to validate backward flow.
    # Each output shape: [B, A*(4+1+num_classes), H, W]
    loss = torch.tensor(0.0, device=outputs[0].device)
    for out in outputs:
        loss = loss + (out.float() ** 2).mean()
    return loss


