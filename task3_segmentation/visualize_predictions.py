"""Generate (input, gt, pred, error) 4-up image strips for a trained checkpoint.

Usage:
  python task3_segmentation/visualize_predictions.py \
      --cfg configs/task3/unet_ce_dice.yaml \
      --ckpt outputs/task3/unet_ce_dice_seed42/best.pt \
      --n 6 --out report/figs/task3_qualitative_ce_dice/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.cfg import load_cfg
from common.visualize import colorize_mask, overlay_mask
from task3_segmentation.data.stanford_bg import (
    CLASS_NAMES,
    NUM_CLASSES,
    StanfordBackground,
    deterministic_split,
    list_stems,
)
from task3_segmentation.data.transforms import build_eval_transform
from task3_segmentation.models import UNet


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cfg", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--split", default="val", choices=["val", "test"])
    return p.parse_args()


def to_uint8_image(image_t: torch.Tensor,
                   mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)) -> np.ndarray:
    """Inverse of Normalize → uint8 RGB."""
    img = image_t.detach().cpu().numpy().transpose(1, 2, 0)
    img = img * np.array(std) + np.array(mean)
    img = (img.clip(0, 1) * 255).astype(np.uint8)
    return img


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg(args.cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(
        num_classes=NUM_CLASSES,
        in_channels=int(cfg.model.in_channels),
        base_channels=int(cfg.model.base_channels),
        use_bn=bool(cfg.model.use_bn),
        up_mode=str(cfg.model.up_mode),
    ).to(device)
    sd = torch.load(args.ckpt, map_location=device)
    sd = sd.get("state_dict", sd)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"loaded ckpt: missing={len(missing)} unexpected={len(unexpected)}")
    model.eval()

    all_stems = list_stems(Path(cfg.data.root))
    splits = deterministic_split(all_stems,
                                 int(cfg.data.split.train),
                                 int(cfg.data.split.val),
                                 int(cfg.data.split.test))
    tf = build_eval_transform(int(cfg.data.img_size))
    ds = StanfordBackground(cfg.data.root, args.split, transform=tf, stems=splits[args.split])

    import cv2

    rng = np.random.default_rng(42)
    indices = rng.choice(len(ds), size=min(args.n, len(ds)), replace=False)

    for i in indices:
        x, y = ds[i]
        x_in = x.unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(x_in).argmax(dim=1).squeeze(0).cpu().numpy().astype(np.int32)
        gt = y.cpu().numpy().astype(np.int32)
        img = to_uint8_image(x)

        gt_color = colorize_mask(gt)
        pred_color = colorize_mask(pred)
        # Error map: red where pred != gt and gt is valid
        err = np.zeros_like(img)
        valid = gt != 255
        wrong = valid & (pred != gt)
        err[wrong] = (255, 0, 0)

        # Overlays for clarity
        gt_overlay = overlay_mask(img, gt)
        pred_overlay = overlay_mask(img, pred)

        h = img.shape[0]
        labels = ["input", "GT overlay", "pred overlay", "error map"]
        panels = [img, gt_overlay, pred_overlay, err]
        # Add caption strip above each
        captioned = []
        for p, lbl in zip(panels, labels):
            cap = np.zeros((30, p.shape[1], 3), dtype=np.uint8)
            cv2.putText(cap, lbl, (10, 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2, cv2.LINE_AA)
            captioned.append(np.vstack([cap, p]))
        strip = np.hstack(captioned)
        out_path = args.out / f"sample_{i:04d}.png"
        # Convert RGB→BGR for cv2
        cv2.imwrite(str(out_path), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
        print(f"  wrote {out_path}")

    # Legend
    legend = np.zeros((40, 800, 3), dtype=np.uint8)
    import cv2 as _cv2  # already imported
    cw = legend.shape[1] // NUM_CLASSES
    from common.visualize import SEG_PALETTE_8

    for c in range(NUM_CLASSES):
        legend[:, c * cw:(c + 1) * cw] = SEG_PALETTE_8[c]
        _cv2.putText(legend, CLASS_NAMES[c],
                     (c * cw + 4, 25), _cv2.FONT_HERSHEY_SIMPLEX,
                     0.45, (255, 255, 255), 1, _cv2.LINE_AA)
    _cv2.imwrite(str(args.out / "_legend.png"),
                 _cv2.cvtColor(legend, _cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
