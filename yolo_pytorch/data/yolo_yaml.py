from __future__ import annotations

import os
from typing import Any, Dict

import yaml


def load_ultralytics_data_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        y = yaml.safe_load(f) or {}
    base = os.path.expanduser(os.path.expandvars(y.get("path", "")))
    # If base is relative, resolve relative to the YAML file's directory
    if base and not os.path.isabs(base):
        yaml_dir = os.path.dirname(path)
        base = os.path.normpath(os.path.join(yaml_dir, base))
    def _abs(p: str) -> str:
        if not p:
            return p
        p = os.path.expanduser(os.path.expandvars(p))
        if os.path.isabs(p):
            return p
        if base:
            return os.path.normpath(os.path.join(base, p))
        return p

    train = _abs(y.get("train", ""))
    val = _abs(y.get("val", ""))
    test = _abs(y.get("test", ""))
    names = y.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names.keys(), key=lambda k: int(k))]
    nc = y.get("nc", (len(names) if isinstance(names, (list, tuple)) else None))

    # Guess YOLOv5 folder layout: images/* and labels/*
    def _pair(imgs: str) -> Dict[str, str]:
        if not imgs:
            return {"images": "", "labels": ""}
        if os.path.basename(os.path.dirname(imgs)) == "images":
            labels = os.path.join(os.path.dirname(os.path.dirname(imgs)), "labels", os.path.basename(imgs))
        else:
            labels = os.path.join(os.path.dirname(imgs), "labels")
        return {"images": imgs, "labels": labels}

    train_pair = _pair(train)
    val_pair = _pair(val)

    out: Dict[str, Any] = {
        "data": {
            "train_images": train_pair["images"],
            "train_labels": train_pair["labels"],
            "val_images": val_pair["images"],
            "val_labels": val_pair["labels"],
        }
    }
    if nc is not None:
        out.setdefault("model", {})["num_classes"] = int(nc)
    if names is not None:
        out.setdefault("data", {})["class_names"] = list(names)
    return out


