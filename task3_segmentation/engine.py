import time

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.ddp import is_main_process, reduce_mean
from common.meters import AverageMeter, IoUMeter


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: GradScaler,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    log_interval: int,
    grad_clip: float,
    logger,
    global_step_start: int,
) -> tuple[float, int]:
    model.train()
    loss_meter = AverageMeter()
    t0 = time.time()
    step = global_step_start
    n_batches = len(loader)

    for it, (x, y) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=scaler.is_enabled()):
            logits = model(x)
            loss = criterion(logits, y)

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        scheduler.step()
        bs = y.size(0)
        loss_meter.update(loss.item(), bs)

        if is_main_process() and (it % log_interval == 0 or it + 1 == n_batches):
            cur_lr = optimizer.param_groups[0]["lr"]
            print(f"[ep {epoch+1}/{total_epochs}  iter {it+1}/{n_batches}] "
                  f"loss={loss_meter.avg:.4f}  lr={cur_lr:.2e}  ({time.time()-t0:.1f}s)")
            logger.log({"train/loss_step": float(loss.item()), "train/lr": cur_lr},
                       step=step)
        step += 1

    return loss_meter.avg, step


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module,
             device: torch.device, num_classes: int, ignore_index: int = 255) -> dict:
    model.eval()
    loss_meter = AverageMeter()
    iou_meter = IoUMeter(num_classes=num_classes, ignore_index=ignore_index)
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with autocast():
            logits = model(x)
            loss = criterion(logits, y)
        loss_meter.update(loss.item(), y.size(0))
        iou_meter.update(logits.argmax(dim=1), y)

    loss_t = reduce_mean(torch.tensor(loss_meter.avg, device=device))
    miou_t = reduce_mean(torch.tensor(iou_meter.mIoU(), device=device))
    pa_t = reduce_mean(torch.tensor(iou_meter.pixel_acc(), device=device))
    macc_t = reduce_mean(torch.tensor(iou_meter.mean_acc(), device=device))
    fwiou_t = reduce_mean(torch.tensor(iou_meter.freq_weighted_iou(), device=device))

    out = {
        "val/loss": float(loss_t.item()),
        "val/mIoU": float(miou_t.item()),
        "val/pixel_acc": float(pa_t.item()),
        "val/mean_acc": float(macc_t.item()),
        "val/fw_iou": float(fwiou_t.item()),
    }
    # Per-class IoU only from rank 0 (it's only used for reporting; rank 0 sample is fine)
    if is_main_process():
        per_class = iou_meter.per_class_iou()
        for c, v in enumerate(per_class):
            if v == v:  # not NaN
                out[f"val/iou_class_{c}"] = float(v)
    return out
