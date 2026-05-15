import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def warmup_cosine_scheduler(
    optimizer: Optimizer,
    warmup_epochs: int,
    total_epochs: int,
    steps_per_epoch: int,
    min_lr_factor: float = 0.0,
) -> LambdaLR:
    """Per-iteration warmup-then-cosine schedule. Multiplies each param group's base lr.

    LR(t) = lr_base * factor where factor goes 0→1 over `warmup_epochs`,
    then cosine-decays from 1 down to `min_lr_factor` over the rest.
    """
    warmup_steps = max(int(warmup_epochs * steps_per_epoch), 1)
    total_steps = max(int(total_epochs * steps_per_epoch), warmup_steps + 1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        cos = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_factor + (1.0 - min_lr_factor) * cos

    return LambdaLR(optimizer, lr_lambda)


def warmup_poly_scheduler(
    optimizer: Optimizer,
    warmup_epochs: int,
    total_epochs: int,
    steps_per_epoch: int,
    power: float = 0.9,
    min_lr_factor: float = 0.0,
) -> LambdaLR:
    """Per-iteration warmup-then-poly decay (common for segmentation)."""
    warmup_steps = max(int(warmup_epochs * steps_per_epoch), 1)
    total_steps = max(int(total_epochs * steps_per_epoch), warmup_steps + 1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        decay = (1.0 - progress) ** power
        return min_lr_factor + (1.0 - min_lr_factor) * decay

    return LambdaLR(optimizer, lr_lambda)
