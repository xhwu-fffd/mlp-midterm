from .dice import DiceLoss
from .combined import CrossEntropyLoss, build_loss

__all__ = ["DiceLoss", "CrossEntropyLoss", "build_loss"]
