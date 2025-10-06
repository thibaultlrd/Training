from __future__ import annotations

from typing import Any, Dict

from torch.utils.data import DataLoader

from .dataset import DetectionDataset, collate_fn


def build_dataloader(cfg: Dict[str, Any], split: str = "train") -> DataLoader:
    dcfg = cfg.get("data", {})
    if split == "train":
        image_dir = dcfg.get("train_images")
        label_dir = dcfg.get("train_labels")
        mosaic = bool(cfg.get("train", {}).get("mosaic", True))
        mixup = bool(cfg.get("train", {}).get("mixup", True))
    else:
        image_dir = dcfg.get("val_images")
        label_dir = dcfg.get("val_labels")
        mosaic = False
        mixup = False

    img_size = int(dcfg.get("img_size", 640))
    batch_size = int(cfg.get("train", {}).get("batch_size", 2))
    workers = int(cfg.get("train", {}).get("workers", 2))

    # Get valid classes from YAML names (class_id=0 for 'foetus' in this case)
    valid_classes = None
    if "class_names" in dcfg:
        # Use class indices 0, 1, 2, ... based on the number of classes
        num_classes = len(dcfg["class_names"])
        valid_classes = set(range(num_classes))

    ds = DetectionDataset(image_dir, label_dir, img_size=img_size, mosaic=mosaic, mixup_en=mixup, valid_classes=valid_classes)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"), num_workers=workers, pin_memory=False, collate_fn=collate_fn)
    return dl


