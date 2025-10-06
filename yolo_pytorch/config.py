from __future__ import annotations

import argparse
import pathlib
from typing import Any, Dict

import yaml


def load_yaml_config(config_path: str | pathlib.Path) -> Dict[str, Any]:
    path = pathlib.Path(config_path)
    with path.open("r") as f:
        return yaml.safe_load(f) or {}


def apply_overrides(cfg: Dict[str, Any], overrides: list[str]) -> Dict[str, Any]:
    for item in overrides:
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        set_by_dotted_key(cfg, key, yaml.safe_load(value))
    return cfg


def set_by_dotted_key(cfg: Dict[str, Any], dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    cur = cfg
    for k in keys[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="YOLO PyTorch Training")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--data_yaml", type=str, default=None, help="dataset YAML (optional)")
    parser.add_argument(
        "--override",
        type=str,
        nargs="*",
        default=[],
        help="Override config values, e.g., train.batch_size=16 model.num_classes=80",
    )
    parser.add_argument("--device", type=str, default=None, help="Force device: cpu or cuda")
    return parser


