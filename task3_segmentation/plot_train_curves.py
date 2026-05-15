"""Overlay train_loss and val_mIoU curves for the 3 losses (mean ± std over 3 seeds).

Usage:
  python task3_segmentation/plot_train_curves.py \
    --root outputs/task3 --out report/figs/task3_train_curves.png
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="outputs/task3")
    p.add_argument("--out", default="report/figs/task3_train_curves.png")
    return p.parse_args()


def load_run(d: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    epochs, train_loss, val_miou = [], [], []
    with open(os.path.join(d, "metrics.jsonl")) as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if "epoch" in r and "train/loss" in r and "val/mIoU" in r:
                epochs.append(r["epoch"])
                train_loss.append(r["train/loss"])
                val_miou.append(r["val/mIoU"])
    return np.array(epochs), np.array(train_loss), np.array(val_miou)


def main() -> None:
    args = parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    runs: dict[str, list] = defaultdict(list)
    for d in sorted(glob.glob(f"{args.root}/unet_*")):
        name = os.path.basename(d)
        if "ce_dice" in name:
            loss = "ce_dice"
        elif name.startswith("unet_ce_"):
            loss = "ce"
        elif name.startswith("unet_dice_"):
            loss = "dice"
        else:
            continue
        e, tl, vm = load_run(d)
        if len(e) > 0:
            runs[loss].append((e, tl, vm))
            print(f"  loaded {name}: {len(e)} epoch entries")

    colors = {"ce": "#1f77b4", "dice": "#d62728", "ce_dice": "#2ca02c"}
    label = {"ce": "CE", "dice": "Dice", "ce_dice": "CE+Dice"}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for loss in ["ce", "dice", "ce_dice"]:
        seeds = runs.get(loss, [])
        if not seeds:
            continue
        n_min = min(len(s[0]) for s in seeds)
        e = seeds[0][0][:n_min]
        tl = np.stack([s[1][:n_min] for s in seeds])
        vm = np.stack([s[2][:n_min] for s in seeds]) * 100

        for ax_idx, (data, ylabel) in enumerate([(tl, "train loss"),
                                                  (vm, "val mIoU (%)")]):
            ax = axes[ax_idx]
            mu, sd = data.mean(axis=0), data.std(axis=0)
            ax.plot(e, mu, color=colors[loss], lw=2, label=label[loss])
            ax.fill_between(e, mu - sd, mu + sd, color=colors[loss], alpha=0.18)

    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("train loss")
    axes[0].set_title("Train loss (mean ± std over 3 seeds)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("val mIoU (%)")
    axes[1].set_title("Validation mIoU (mean ± std over 3 seeds)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
