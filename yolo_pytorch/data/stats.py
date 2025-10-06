from __future__ import annotations

import os
from typing import Optional


def infer_num_classes_from_labels(label_dir: str) -> Optional[int]:
    if not label_dir or not os.path.isdir(label_dir):
        return None
    max_c = -1
    for root, _, files in os.walk(label_dir):
        for f in files:
            if not f.endswith('.txt'):
                continue
            p = os.path.join(root, f)
            try:
                with open(p, 'r') as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        parts = line.split()
                        if len(parts) < 5:
                            continue
                        c = int(parts[0])
                        if c > max_c:
                            max_c = c
            except Exception:
                continue
    if max_c >= 0:
        return max_c + 1
    return None


