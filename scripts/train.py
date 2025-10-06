from __future__ import annotations

import argparse
import pathlib  # noqa: F401

import torch

from yolo_pytorch.config import build_argparser, load_yaml_config, apply_overrides
from yolo_pytorch.models.builder import build_model
from yolo_pytorch.utils.device import select_device
from yolo_pytorch.data.loader import build_dataloader
from yolo_pytorch.engine.minitrain import run_minimal_training
from yolo_pytorch.engine.train_loop import short_train
from yolo_pytorch.engine.train_with_eval import train_with_checkpointing
from yolo_pytorch.data.stats import infer_num_classes_from_labels
from yolo_pytorch.data.yolo_yaml import load_ultralytics_data_yaml


def parse_args() -> argparse.Namespace:
    return build_argparser().parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    if getattr(args, "data_yaml", None):
        uy = load_ultralytics_data_yaml(args.data_yaml)
        # shallow merge: model + data
        cfg.setdefault("model", {}).update(uy.get("model", {}))
        cfg.setdefault("data", {}).update(uy.get("data", {}))
    cfg = apply_overrides(cfg, args.override)

    device = select_device(getattr(args, "device", None))
    print(f"Using device: {device}")

    # Build model
    required_keys = ["model", "train", "data"]
    for k in required_keys:
        if k not in cfg:
            raise KeyError(f"Missing required config section: {k}")

    # Infer number of classes from labels directory if available
    inferred_nc = infer_num_classes_from_labels(cfg["data"].get("train_labels", ""))
    if inferred_nc is not None and inferred_nc != cfg["model"].get("num_classes", inferred_nc):
        cfg["model"]["num_classes"] = inferred_nc

    model = build_model(cfg).to(device)
    model_name = cfg["model"].get("name", "yolo-lite")
    num_classes = cfg["model"].get("num_classes", 80)
    print(f"Model built: {model_name}, num_classes={num_classes}")

    # Smoke test forward
    model.eval()
    img_size = int(cfg["data"].get("img_size", 640))
    dummy = torch.zeros(1, 3, img_size, img_size, device=device)
    with torch.no_grad():
        outputs = model(dummy)
    assert isinstance(outputs, list) and len(outputs) == 3, "Model should output 3 scale maps"
    print("Forward OK. Feature map shapes:")
    for i, o in enumerate(outputs):
        print(f"  P{i+3}: {tuple(o.shape)}")

    # Dataloader smoke test (if train paths exist)
    try:
        dl = build_dataloader(cfg, split="train")
        it = iter(dl)
        images, labels = next(it)
        print(f"Dataloader OK. Batch images: {tuple(images.shape)}, labels: {tuple(labels.shape)}")
    except Exception as e:
        print(f"Dataloader skipped or error: {e}")

    # Minimal synthetic training loop to validate backward and optimizer
    run_minimal_training(model, cfg, device, steps=1)

    # Training with checkpointing only (no validation)
    try:
        train_dl = build_dataloader(cfg, split="train")
        print(f"Dataset loaded: train={len(train_dl.dataset)} samples")
        
        # Run training with checkpointing
        train_with_checkpointing(model, train_dl, cfg, device, save_dir="runs/train")
        
    except Exception as e:
        print(f"Training skipped: {e}")


if __name__ == "__main__":
    main()


