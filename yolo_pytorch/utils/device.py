from __future__ import annotations

import torch


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def select_device(preference: str | None) -> torch.device:
    pref = (preference or "auto").lower()
    if pref in ("cpu", "none"):
        return torch.device("cpu")
    if pref in ("cuda", "gpu", "auto") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


