"""Segmentation metrics built on top of common.IoUMeter (which already handles ignore_index)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.meters import IoUMeter

__all__ = ["IoUMeter", "summarize"]


def summarize(meter: IoUMeter, class_names: list[str]) -> dict:
    iou = meter.per_class_iou()
    return {
        "mIoU": float(np.nanmean(iou)),
        "mean_acc": meter.mean_acc(),
        "pixel_acc": meter.pixel_acc(),
        "fw_iou": meter.freq_weighted_iou(),
        "per_class_iou": {class_names[c]: float(iou[c]) if not np.isnan(iou[c]) else None
                          for c in range(len(class_names))},
    }
