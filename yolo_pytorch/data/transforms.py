from __future__ import annotations

import random
from typing import List, Tuple

import cv2
import numpy as np


def letterbox(image: np.ndarray, new_size: int = 640, color=(114, 114, 114)) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    h, w = image.shape[:2]
    scale = min(new_size / h, new_size / w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new_size, new_size, 3), color, dtype=np.uint8)
    top = (new_size - nh) // 2
    left = (new_size - nw) // 2
    canvas[top:top+nh, left:left+nw] = resized
    return canvas, scale, (left, top)


def hsv_augment(image: np.ndarray, hgain=0.015, sgain=0.7, vgain=0.4) -> np.ndarray:
    r = np.random.uniform(-1, 1, 3) * [hgain, sgain, vgain] + 1
    hue, sat, val = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    x = np.arange(0, 256, dtype=np.int16)
    lut_hue = ((x * r[0]) % 180).astype(image.dtype)
    lut_sat = np.clip(x * r[1], 0, 255).astype(image.dtype)
    lut_val = np.clip(x * r[2], 0, 255).astype(image.dtype)
    image_hsv = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
    return cv2.cvtColor(image_hsv, cv2.COLOR_HSV2BGR)


def random_affine_points(bboxes: np.ndarray, M: np.ndarray, img_size: int) -> np.ndarray:
    # bboxes: (N, 4) in normalized cx,cy,w,h relative to img_size
    if bboxes.size == 0:
        return bboxes
    b = bboxes.copy()
    cx = b[:, 0] * img_size
    cy = b[:, 1] * img_size
    w = b[:, 2] * img_size
    h = b[:, 3] * img_size
    # convert to corners
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    corners = np.stack([x1, y1, x2, y2], axis=1).reshape(-1, 2)
    ones = np.ones((corners.shape[0], 1))
    corners_h = np.concatenate([corners, ones], axis=1)
    transformed = corners_h @ M.T
    transformed = transformed.reshape(-1, 4)
    # back to cx,cy,w,h
    x1, y1, x2, y2 = transformed[:, 0], transformed[:, 1], transformed[:, 2], transformed[:, 3]
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    w = np.maximum(0, x2 - x1)
    h = np.maximum(0, y2 - y1)
    b[:, 0] = cx / img_size
    b[:, 1] = cy / img_size
    b[:, 2] = w / img_size
    b[:, 3] = h / img_size
    return b


def mixup(image1: np.ndarray, labels1: np.ndarray, image2: np.ndarray, labels2: np.ndarray, alpha: float = 0.2):
    lam = np.random.beta(alpha, alpha)
    image = (lam * image1 + (1 - lam) * image2).astype(np.uint8)
    labels = np.concatenate([labels1, labels2], axis=0)
    return image, labels


