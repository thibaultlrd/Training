from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass
class Label:
    class_id: int
    cx: float
    cy: float
    w: float
    h: float


def parse_yolo_txt(label_path: str, valid_classes: set[int] | None = None) -> List[Label]:
    labels: List[Label] = []
    if not os.path.exists(label_path):
        return labels
    with open(label_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                continue
            c, x, y, w, h = parts
            class_id = int(c)
            # Filter by valid classes if specified
            if valid_classes is not None and class_id not in valid_classes:
                continue
            labels.append(Label(class_id, float(x), float(y), float(w), float(h)))
    return labels


def parse_coco_json(annotations_json: str) -> Dict[str, List[Label]]:
    with open(annotations_json, "r") as f:
        js = json.load(f)
    id_to_file: Dict[int, str] = {img["id"]: img["file_name"] for img in js.get("images", [])}
    file_to_labels: Dict[str, List[Label]] = {}
    for ann in js.get("annotations", []):
        img_id = ann["image_id"]
        file_name = id_to_file.get(img_id)
        if not file_name:
            continue
        x, y, w, h = ann["bbox"]
        cx = (x + w / 2.0)
        cy = (y + h / 2.0)
        # Note: COCO is absolute pixels; conversion to normalized handled in dataset using image size
        lab = Label(int(ann["category_id"]), cx, cy, w, h)
        file_to_labels.setdefault(file_name, []).append(lab)
    return file_to_labels


