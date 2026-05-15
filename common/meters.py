import numpy as np
import torch


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.sum += float(val) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / max(self.count, 1)


class AccMeter:
    """Top-k accuracy meter. Accumulates per-batch correct counts."""

    def __init__(self, topk: tuple[int, ...] = (1, 5)) -> None:
        self.topk = tuple(topk)
        self.reset()

    def reset(self) -> None:
        self.correct = {k: 0 for k in self.topk}
        self.total = 0

    @torch.no_grad()
    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        maxk = max(self.topk)
        _, pred = logits.topk(maxk, dim=1, largest=True, sorted=True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        for k in self.topk:
            self.correct[k] += correct[:k].reshape(-1).float().sum().item()
        self.total += target.size(0)

    def acc(self, k: int) -> float:
        return self.correct[k] / max(self.total, 1)


class IoUMeter:
    """Confusion-matrix-based IoU meter for semantic segmentation.

    ignore_index pixels are excluded from BOTH numerator and denominator.
    """

    def __init__(self, num_classes: int, ignore_index: int = 255) -> None:
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self) -> None:
        self.confusion = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    @torch.no_grad()
    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        """pred: (B,H,W) int64 class ids; target: (B,H,W) int64 class ids."""
        if pred.ndim == 4:
            pred = pred.argmax(dim=1)
        pred = pred.detach().cpu().numpy().astype(np.int64).reshape(-1)
        target = target.detach().cpu().numpy().astype(np.int64).reshape(-1)
        valid = target != self.ignore_index
        pred = pred[valid]
        target = target[valid]
        # Bincount trick — much faster than np.add.at
        idx = self.num_classes * target + pred
        bins = np.bincount(idx, minlength=self.num_classes ** 2)
        self.confusion += bins.reshape(self.num_classes, self.num_classes)

    def per_class_iou(self) -> np.ndarray:
        cm = self.confusion.astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        denom = tp + fp + fn
        iou = np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)
        return iou

    def mIoU(self) -> float:
        iou = self.per_class_iou()
        return float(np.nanmean(iou))

    def pixel_acc(self) -> float:
        cm = self.confusion
        return float(np.diag(cm).sum() / max(cm.sum(), 1))

    def mean_acc(self) -> float:
        cm = self.confusion.astype(np.float64)
        per_class = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
        return float(np.nanmean(per_class))

    def freq_weighted_iou(self) -> float:
        cm = self.confusion.astype(np.float64)
        freq = cm.sum(axis=1) / max(cm.sum(), 1)
        iou = self.per_class_iou()
        return float(np.nansum(freq * iou))
