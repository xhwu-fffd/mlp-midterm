"""Scatter: per-class pixel frequency (train) vs per-class IoU under each loss.

If `report/figs/task3_boundary_iou.json` exists, plots a 2-panel figure:
  left: full IoU vs class frequency (val set, from metrics.jsonl)
  right: boundary IoU vs class frequency (test set, from boundary_iou.json)

Usage:
  python task3_segmentation/plot_freq_vs_iou.py \
    --root outputs/task3 --data_root data/iccv09Data \
    --out report/figs/task3_freq_vs_iou.png
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from task3_segmentation.data.stanford_bg import (
    CLASS_NAMES,
    NUM_CLASSES,
    class_frequency,
    deterministic_split,
    list_stems,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="outputs/task3")
    p.add_argument("--data_root", default="data/iccv09Data")
    p.add_argument("--out", default="report/figs/task3_freq_vs_iou.png")
    p.add_argument("--boundary_json", default="report/figs/task3_boundary_iou.json")
    return p.parse_args()


def collect_val_per_class_iou(root: str) -> dict[str, np.ndarray]:
    """Returns {loss: ndarray (NUM_CLASSES,) of mean per-class val IoU over 3 seeds, in %}."""
    runs: dict[str, list[list[float]]] = defaultdict(list)
    for d in sorted(glob.glob(f"{root}/unet_*")):
        name = os.path.basename(d)
        if "ce_dice" in name:
            loss = "ce_dice"
        elif name.startswith("unet_ce_"):
            loss = "ce"
        elif name.startswith("unet_dice_"):
            loss = "dice"
        else:
            continue
        last = None
        with open(os.path.join(d, "metrics.jsonl")) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if any(k.startswith("val/iou_class_") for k in r):
                    last = r
        if last:
            runs[loss].append(
                [last.get(f"val/iou_class_{c}", float("nan")) for c in range(NUM_CLASSES)]
            )
    out = {}
    for loss, lst in runs.items():
        a = np.array(lst, dtype=float) * 100
        out[loss] = np.nanmean(a, axis=0)
    return out


def main() -> None:
    args = parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    all_stems = list_stems(Path(args.data_root))
    train_stems = deterministic_split(all_stems, 500, 107, 108)["train"]
    fr = class_frequency(args.data_root, stems=train_stems)
    freq = np.array([fr["per_class_fraction"][c] for c in CLASS_NAMES])
    print("class frequencies (train):")
    for c, f_ in zip(CLASS_NAMES, freq):
        print(f"  {c:<12} {f_ * 100:6.2f}%")

    val_mean = collect_val_per_class_iou(args.root)

    have_bnd = os.path.exists(args.boundary_json)
    if have_bnd:
        bnd = json.load(open(args.boundary_json))["per_loss_summary"]
    else:
        print(f"[note] {args.boundary_json} not found; producing single-panel plot.")

    n_panels = 2 if have_bnd else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 5.2), squeeze=False)
    axes = axes[0]

    colors = {"ce": "#1f77b4", "dice": "#d62728", "ce_dice": "#2ca02c"}
    markers = {"ce": "o", "dice": "s", "ce_dice": "^"}
    label = {"ce": "CE", "dice": "Dice", "ce_dice": "CE+Dice"}

    def annotate_classes(ax, ys_dict):
        for c in range(NUM_CLASSES):
            top = max(v[c] for v in ys_dict.values() if not np.isnan(v[c]))
            ax.annotate(CLASS_NAMES[c], (freq[c], top + 1.5),
                        fontsize=8, ha="center")

    ax = axes[0]
    for loss in ["ce", "dice", "ce_dice"]:
        if loss not in val_mean:
            continue
        ax.scatter(freq, val_mean[loss], s=90, color=colors[loss],
                   marker=markers[loss], label=label[loss],
                   alpha=0.85, edgecolors="black", linewidths=0.5)
    annotate_classes(ax, val_mean)
    ax.set_xscale("log")
    ax.set_xlabel("class pixel frequency (train, log)")
    ax.set_ylabel("val IoU (%)")
    ax.set_title("Per-class IoU vs class frequency  (val)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    ax.set_ylim(0, 100)

    if have_bnd:
        ax2 = axes[1]
        bnd_arr = {
            loss: np.array(bnd[loss]["per_class_bnd_mean"], dtype=float)
            for loss in ["ce", "dice", "ce_dice"] if loss in bnd
        }
        for loss in ["ce", "dice", "ce_dice"]:
            if loss not in bnd_arr:
                continue
            ax2.scatter(freq, bnd_arr[loss], s=90, color=colors[loss],
                        marker=markers[loss], label=label[loss],
                        alpha=0.85, edgecolors="black", linewidths=0.5)
        annotate_classes(ax2, bnd_arr)
        ax2.set_xscale("log")
        ax2.set_xlabel("class pixel frequency (train, log)")
        ax2.set_ylabel("boundary IoU (%)")
        ax2.set_title("Per-class boundary-IoU vs class frequency  (test)")
        ax2.grid(alpha=0.3, which="both")
        ax2.legend()
        ax2.set_ylim(0, 100)

    plt.tight_layout()
    plt.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
