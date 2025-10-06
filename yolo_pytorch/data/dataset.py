from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .parsers import parse_yolo_txt, Label
from .transforms import letterbox, hsv_augment, mixup


@dataclass
class Sample:
    image_path: str
    label_path: str


class DetectionDataset(Dataset):
    def __init__(self, image_dir: str, label_dir: str, img_size: int = 640, mosaic: bool = True, mixup_en: bool = True, valid_classes: set[int] | None = None):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.img_size = img_size
        self.mosaic = mosaic
        self.mixup_en = mixup_en
        self.valid_classes = valid_classes

        if os.path.isfile(image_dir) and image_dir.endswith('.txt'):
            with open(image_dir, 'r') as fh:
                lines = [ln.strip() for ln in fh if ln.strip()]
            image_paths = lines
            samples = []
            for ip in image_paths:
                # derive label path by replacing '/images/' with '/labels/' and ext to .txt
                base, fname = os.path.split(ip)
                lbl_base = base.replace('/images', '/labels')
                name_no_ext, _ = os.path.splitext(fname)
                lp = os.path.join(lbl_base, name_no_ext + '.txt')
                samples.append(Sample(ip, lp))
            self.samples = samples
        else:
            self.images = sorted([f for f in os.listdir(image_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
            self.samples = [Sample(os.path.join(image_dir, f), os.path.join(label_dir, os.path.splitext(f)[0] + ".txt")) for f in self.images]

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image_labels(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        s = self.samples[idx]
        img = cv2.imread(s.image_path)
        if img is None:
            raise FileNotFoundError(s.image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        labels = parse_yolo_txt(s.label_path, self.valid_classes)
        if len(labels) == 0:
            labs = np.zeros((0, 5), dtype=np.float32)
        else:
            labs = np.array([[l.class_id, l.cx, l.cy, l.w, l.h] for l in labels], dtype=np.float32)
        return img, labs

    def __getitem__(self, idx: int):
        if self.mosaic and random.random() < 0.5 and len(self) >= 4:
            idxs = [idx] + random.sample(range(len(self)), 3)
            imgs, labs_list = [], []
            for i in idxs:
                img, labs = self._load_image_labels(i)
                img, _, _ = letterbox(img, self.img_size)
                imgs.append(img)
                labs_list.append(labs)
            # simple 2x2 mosaic
            s = self.img_size
            canvas = np.full((s, s, 3), 114, dtype=np.uint8)
            canvas[: s // 2, : s // 2] = cv2.resize(imgs[0], (s // 2, s // 2))
            canvas[: s // 2, s // 2 :] = cv2.resize(imgs[1], (s // 2, s // 2))
            canvas[s // 2 :, : s // 2] = cv2.resize(imgs[2], (s // 2, s // 2))
            canvas[s // 2 :, s // 2 :] = cv2.resize(imgs[3], (s // 2, s // 2))
            labels = np.concatenate(labs_list, axis=0) if len(labs_list) else np.zeros((0, 5), dtype=np.float32)
            image = hsv_augment(canvas)
        else:
            image, labels = self._load_image_labels(idx)
            image, _, _ = letterbox(image, self.img_size)
            image = hsv_augment(image)

        if self.mixup_en and random.random() < 0.3 and len(self) > 1:
            j = random.randrange(0, len(self))
            image2, labels2 = self._load_image_labels(j)
            image2, _, _ = letterbox(image2, self.img_size)
            image, labels = mixup(image, labels, image2, labels2)

        image = image.astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))
        return torch.from_numpy(image), torch.from_numpy(labels)


def collate_fn(batch):
    images, labels = zip(*batch)
    images = torch.stack(images, dim=0)
    # pad variable-length labels
    max_n = max(l.shape[0] for l in labels)
    if max_n == 0:
        padded = torch.zeros((len(labels), 0, 5), dtype=torch.float32)
    else:
        padded = torch.zeros((len(labels), max_n, 5), dtype=torch.float32)
        for i, l in enumerate(labels):
            if l.numel():
                padded[i, : l.shape[0]] = l
    return images, padded


