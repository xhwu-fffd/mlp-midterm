"""Boundary-IoU evaluation for all task3 ckpts (CE / Dice / CE+Dice × 3 seeds).

Standard mIoU averages over all pixels — including large interior regions where
all losses agree. Boundary mIoU restricts the IoU computation to a thin band
around GT class boundaries (default K=3 pixels), where loss-induced differences
are most visible. Stronger loss → tighter, more correct boundaries.

Outputs JSON with per-run + per-loss-aggregated full mIoU and boundary mIoU.

Usage:
  python task3_segmentation/eval_boundary_iou.py \
    --root outputs/task3 --cfg_dir configs/task3 --k 3 \
    --out report/figs/task3_boundary_iou.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.cfg import load_cfg
from common.meters import IoUMeter

from task3_segmentation.data.stanford_bg import (
    CLASS_NAMES,
    IGNORE_INDEX,
    NUM_CLASSES,
    StanfordBackground,
    deterministic_split,
    list_stems,
)
from task3_segmentation.data.transforms import build_eval_transform
from task3_segmentation.models import UNet


def boundary_band(gt: np.ndarray, k: int) -> np.ndarray:
    """Bool mask of pixels within `k` of any class boundary in `gt`."""
    valid = gt != IGNORE_INDEX
    g = gt.copy()
    g[~valid] = 0
    pad = np.pad(g, 1, mode="edge")
    diff = (
        (pad[:-2, 1:-1] != g)
        | (pad[2:, 1:-1] != g)
        | (pad[1:-1, :-2] != g)
        | (pad[1:-1, 2:] != g)
    )
    if k > 1:
        ksz = 2 * k + 1
        kernel = np.ones((ksz, ksz), np.uint8)
        diff = cv2.dilate(diff.astype(np.uint8), kernel, iterations=1).astype(bool)
    return diff & valid


def eval_one_ckpt(cfg_path: str, ckpt_path: str, k: int, device) -> dict:
    cfg = load_cfg(cfg_path)
    model = UNet(
        num_classes=NUM_CLASSES,
        in_channels=int(cfg.model.in_channels),
        base_channels=int(cfg.model.base_channels),
        use_bn=bool(cfg.model.use_bn),
        up_mode=str(cfg.model.up_mode),
    ).to(device)
    sd = torch.load(ckpt_path, map_location=device)
    sd = sd.get("state_dict", sd)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"  [warn] missing={len(missing)} unexpected={len(unexpected)}")
    model.eval()

    all_stems = list_stems(Path(cfg.data.root))
    test_stems = deterministic_split(
        all_stems,
        int(cfg.data.split.train),
        int(cfg.data.split.val),
        int(cfg.data.split.test),
    )["test"]
    tf = build_eval_transform(int(cfg.data.img_size))
    ds = StanfordBackground(cfg.data.root, "test", transform=tf, stems=test_stems)

    full_meter = IoUMeter(NUM_CLASSES, ignore_index=IGNORE_INDEX)
    bnd_meter = IoUMeter(NUM_CLASSES, ignore_index=IGNORE_INDEX)

    with torch.no_grad():
        for i in range(len(ds)):
            x, y = ds[i]
            pred = (
                model(x.unsqueeze(0).to(device))
                .argmax(dim=1)
                .squeeze(0)
                .cpu()
                .numpy()
                .astype(np.int64)
            )
            gt = y.cpu().numpy().astype(np.uint8)

            full_meter.update(
                torch.from_numpy(pred[None]),
                torch.from_numpy(gt[None].astype(np.int64)),
            )
            band = boundary_band(gt, k=k)
            gt_band = gt.copy()
            gt_band[~band] = IGNORE_INDEX
            bnd_meter.update(
                torch.from_numpy(pred[None]),
                torch.from_numpy(gt_band[None].astype(np.int64)),
            )

    full_iou = full_meter.per_class_iou()
    bnd_iou = bnd_meter.per_class_iou()
    return {
        "full_mIoU": float(np.nanmean(full_iou)),
        "bnd_mIoU": float(np.nanmean(bnd_iou)),
        "full_per_class": [None if np.isnan(v) else float(v) for v in full_iou],
        "bnd_per_class": [None if np.isnan(v) else float(v) for v in bnd_iou],
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="outputs/task3")
    p.add_argument("--cfg_dir", default="configs/task3")
    p.add_argument("--k", type=int, default=3, help="boundary band half-width (pixels)")
    p.add_argument("--out", default="report/figs/task3_boundary_iou.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}, k={args.k}")

    cfg_map = {
        "ce": f"{args.cfg_dir}/unet_ce.yaml",
        "dice": f"{args.cfg_dir}/unet_dice.yaml",
        "ce_dice": f"{args.cfg_dir}/unet_ce_dice.yaml",
    }

    runs = sorted(glob.glob(f"{args.root}/unet_*"))
    results: dict[str, dict] = {}
    for d in runs:
        name = os.path.basename(d)
        if "ce_dice" in name:
            loss = "ce_dice"
        elif name.startswith("unet_ce_"):
            loss = "ce"
        elif name.startswith("unet_dice_"):
            loss = "dice"
        else:
            continue
        ckpt = os.path.join(d, "best.pt")
        if not os.path.exists(ckpt):
            print(f"[skip] no best.pt in {d}")
            continue
        print(f"[eval] {name}")
        r = eval_one_ckpt(cfg_map[loss], ckpt, args.k, device)
        results[name] = {"loss": loss, **r}
        print(f"   full mIoU={r['full_mIoU']*100:.2f}  bnd mIoU={r['bnd_mIoU']*100:.2f}")

    agg: dict[str, dict] = defaultdict(
        lambda: {
            "full": [],
            "bnd": [],
            "full_pc": [[] for _ in range(NUM_CLASSES)],
            "bnd_pc": [[] for _ in range(NUM_CLASSES)],
        }
    )
    for r in results.values():
        agg[r["loss"]]["full"].append(r["full_mIoU"])
        agg[r["loss"]]["bnd"].append(r["bnd_mIoU"])
        for c in range(NUM_CLASSES):
            if r["full_per_class"][c] is not None:
                agg[r["loss"]]["full_pc"][c].append(r["full_per_class"][c])
            if r["bnd_per_class"][c] is not None:
                agg[r["loss"]]["bnd_pc"][c].append(r["bnd_per_class"][c])

    summary: dict[str, dict] = {}
    print("\n=== Aggregated (mean ± std over 3 seeds, %) ===")
    print(f"{'loss':<10} {'full mIoU':<22} {'bnd mIoU':<22} {'gain (bnd-full)':<10}")
    for loss in ["ce", "dice", "ce_dice"]:
        a = agg[loss]
        if not a["full"]:
            continue

        def mstd(xs):
            m = statistics.mean(xs)
            s = statistics.stdev(xs) if len(xs) > 1 else 0
            return f"{m * 100:.2f}±{s * 100:.2f}"

        full_m = statistics.mean(a["full"]) * 100
        bnd_m = statistics.mean(a["bnd"]) * 100
        print(f"{loss:<10} {mstd(a['full']):<22} {mstd(a['bnd']):<22} {bnd_m - full_m:+.2f}")
        summary[loss] = {
            "full_mIoU_mean": full_m,
            "full_mIoU_std": (statistics.stdev(a["full"]) if len(a["full"]) > 1 else 0) * 100,
            "bnd_mIoU_mean": bnd_m,
            "bnd_mIoU_std": (statistics.stdev(a["bnd"]) if len(a["bnd"]) > 1 else 0) * 100,
            "per_class_full_mean": [
                statistics.mean(xs) * 100 if xs else None for xs in a["full_pc"]
            ],
            "per_class_bnd_mean": [
                statistics.mean(xs) * 100 if xs else None for xs in a["bnd_pc"]
            ],
        }

    print("\n=== Per-class boundary IoU (mean over 3 seeds, %) ===")
    print(f"{'class':<12} " + " ".join(f"{l:<10}" for l in ["ce", "dice", "ce_dice"]))
    for c in range(NUM_CLASSES):
        row = f"{CLASS_NAMES[c]:<12} "
        for loss in ["ce", "dice", "ce_dice"]:
            v = summary.get(loss, {}).get("per_class_bnd_mean", [None] * NUM_CLASSES)[c]
            row += f"{v:<10.2f}" if v is not None else f"{'-':<10}"
        print(row)

    json.dump(
        {
            "k": args.k,
            "class_names": CLASS_NAMES,
            "per_run": results,
            "per_loss_summary": summary,
        },
        open(args.out, "w"),
        indent=2,
    )
    print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
