"""Loss factory: CE / Dice / CE+Dice."""
from __future__ import annotations

import torch
import torch.nn as nn

from .dice import DiceLoss


class CrossEntropyLoss(nn.Module):
    """Wrapper around nn.CrossEntropyLoss with explicit ignore_index handling."""

    def __init__(self, ignore_index: int = 255) -> None:
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.criterion(logits, target.long())


class CombinedLoss(nn.Module):
    """w_ce * CE + w_dice * Dice"""

    def __init__(self, num_classes: int, ignore_index: int = 255,
                 ce_weight: float = 1.0, dice_weight: float = 1.0,
                 dice_include_bg: bool = True) -> None:
        super().__init__()
        self.ce = CrossEntropyLoss(ignore_index=ignore_index)
        self.dice = DiceLoss(num_classes=num_classes, ignore_index=ignore_index,
                             include_bg=dice_include_bg)
        self.ce_w = ce_weight
        self.dice_w = dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.ce_w * self.ce(logits, target) + self.dice_w * self.dice(logits, target)


def build_loss(loss_cfg, num_classes: int, ignore_index: int = 255) -> nn.Module:
    t = str(loss_cfg.type).lower()
    if t == "ce":
        return CrossEntropyLoss(ignore_index=ignore_index)
    if t == "dice":
        return DiceLoss(num_classes=num_classes, ignore_index=ignore_index,
                        include_bg=bool(getattr(loss_cfg, "dice_include_bg", True)))
    if t == "ce_dice":
        return CombinedLoss(
            num_classes=num_classes, ignore_index=ignore_index,
            ce_weight=float(getattr(loss_cfg, "ce_weight", 1.0)),
            dice_weight=float(getattr(loss_cfg, "dice_weight", 1.0)),
            dice_include_bg=bool(getattr(loss_cfg, "dice_include_bg", True)),
        )
    raise ValueError(f"Unknown loss type: {loss_cfg.type}")
