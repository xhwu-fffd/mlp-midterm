"""Multi-class soft Dice loss, handwritten — supports ignore_index.

Formula (per-class, soft):
    p = softmax(logits, dim=1)
    t = one_hot(target).float()
    valid = (target != ignore_index)         # (B, H, W) bool

    For class c:
        num_c   = 2 * sum(p[:,c] * t[:,c] * valid)
        denom_c = sum(p[:,c] * valid) + sum(t[:,c] * valid) + eps
        dice_c  = num_c / denom_c
    loss = 1 - mean_c(dice_c over included classes)

Notes:
  * `target` must NOT contain values >= num_classes (other than ignore_index).
    We zero out those positions before one_hot to avoid an out-of-range crash,
    but mask them out via `valid` so they never contribute to gradient.
  * `include_bg=False` excludes class 0 from the mean (matches what some seg papers do).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, num_classes: int, ignore_index: int = 255,
                 eps: float = 1e-6, include_bg: bool = True) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.eps = eps
        self.include_bg = include_bg

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """logits: (B, C, H, W) float. target: (B, H, W) long."""
        if logits.ndim != 4:
            raise ValueError(f"Expected logits (B,C,H,W), got {logits.shape}")
        B, C, H, W = logits.shape
        if C != self.num_classes:
            raise ValueError(f"logits channels {C} != num_classes {self.num_classes}")

        probs = F.softmax(logits, dim=1)                       # (B, C, H, W)

        # Build target_one_hot but first sanitize out-of-range / ignore positions
        valid = (target != self.ignore_index) & (target >= 0) & (target < self.num_classes)
        target_safe = target.clone()
        target_safe[~valid] = 0                                # park them in class 0 then mask

        target_oh = F.one_hot(target_safe.long(), num_classes=self.num_classes)
        target_oh = target_oh.permute(0, 3, 1, 2).float()      # (B, C, H, W)

        valid_f = valid.unsqueeze(1).float()                   # (B, 1, H, W)
        probs = probs * valid_f
        target_oh = target_oh * valid_f

        # Per-class numerator/denominator summed over (B, H, W)
        dims = (0, 2, 3)
        num = 2.0 * (probs * target_oh).sum(dim=dims)           # (C,)
        den = probs.sum(dim=dims) + target_oh.sum(dim=dims) + self.eps  # (C,)
        dice_per_class = num / den

        if not self.include_bg:
            dice_per_class = dice_per_class[1:]

        # If a class has no GT pixels at all in the batch, dice == 0 by construction;
        # we still average over all kept classes — same convention as MMSegmentation.
        loss = 1.0 - dice_per_class.mean()
        return loss
