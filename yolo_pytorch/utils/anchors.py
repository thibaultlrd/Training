from __future__ import annotations

from typing import Any, Dict, List


def get_static_anchors(cfg: Dict[str, Any]) -> List[List[List[int]]]:
    mcfg = cfg.get("model", {})
    anchors = mcfg.get("anchors")
    if anchors is None:
        anchors = [
            [[10, 13], [16, 30], [33, 23]],
            [[30, 61], [62, 45], [59, 119]],
            [[116, 90], [156, 198], [373, 326]],
        ]
    return anchors


