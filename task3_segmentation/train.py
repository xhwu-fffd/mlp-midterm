"""Task 3 main training entry: U-Net on Stanford Background, 3 loss modes."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch.cuda.amp import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.cfg import load_cfg
from common.checkpoint import CheckpointManager
from common.ddp import cleanup_ddp, init_ddp, is_main_process
from common.logger import DualLogger
from common.lr_scheduler import warmup_cosine_scheduler, warmup_poly_scheduler
from common.seed import seed_everything

from task3_segmentation.data.stanford_bg import (
    CLASS_NAMES,
    NUM_CLASSES,
    StanfordBackground,
    build_dataloader,
    deterministic_split,
    list_stems,
)
from task3_segmentation.data.transforms import build_eval_transform, build_train_transform
from task3_segmentation.engine import evaluate, train_one_epoch
from task3_segmentation.losses import build_loss
from task3_segmentation.models import UNet


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cfg", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--exp_name", required=True)
    p.add_argument("--override", type=str, nargs="*", default=None)
    p.add_argument("--no_swanlab", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_cfg(args.cfg, overrides=args.override)
    cfg.seed = args.seed
    cfg.exp_name = args.exp_name

    seed_everything(args.seed)
    rank, world_size, local_rank = init_ddp()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    out_dir = Path(cfg.output.root) / cfg.exp_name
    if is_main_process():
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "resolved_config.yaml", "w") as f:
            f.write(OmegaConf.to_yaml(cfg))

    logger = DualLogger(
        project=cfg.project, exp_name=cfg.exp_name, out_dir=out_dir,
        config=OmegaConf.to_container(cfg, resolve=True),
        use_swanlab=not args.no_swanlab,
    )

    # ---------- data ----------
    all_stems = list_stems(Path(cfg.data.root))
    splits = deterministic_split(
        all_stems,
        int(cfg.data.split.train), int(cfg.data.split.val), int(cfg.data.split.test),
    )
    img_size = int(cfg.data.img_size)
    train_tf = build_train_transform(img_size=img_size, crop_size=img_size,
                                     ignore_index=int(cfg.data.ignore_index))
    eval_tf = build_eval_transform(img_size=img_size)

    train_set = StanfordBackground(cfg.data.root, "train", transform=train_tf,
                                   stems=splits["train"])
    val_set = StanfordBackground(cfg.data.root, "val", transform=eval_tf,
                                 stems=splits["val"])
    test_set = StanfordBackground(cfg.data.root, "test", transform=eval_tf,
                                  stems=splits["test"])

    bs_per_rank = max(int(cfg.train.batch_size) // max(world_size, 1), 1)
    train_loader, train_sampler = build_dataloader(
        train_set, bs_per_rank, int(cfg.data.num_workers), shuffle=True,
        pin_memory=bool(cfg.data.pin_memory), distributed=world_size > 1, seed=args.seed)
    val_loader, _ = build_dataloader(
        val_set, max(int(cfg.eval.batch_size) // max(world_size, 1), 1),
        int(cfg.data.num_workers), shuffle=False,
        pin_memory=bool(cfg.data.pin_memory), distributed=world_size > 1)
    test_loader, _ = build_dataloader(
        test_set, max(int(cfg.eval.batch_size) // max(world_size, 1), 1),
        int(cfg.data.num_workers), shuffle=False,
        pin_memory=bool(cfg.data.pin_memory), distributed=world_size > 1)

    # ---------- model + loss ----------
    model = UNet(
        num_classes=NUM_CLASSES,
        in_channels=int(cfg.model.in_channels),
        base_channels=int(cfg.model.base_channels),
        use_bn=bool(cfg.model.use_bn),
        up_mode=str(cfg.model.up_mode),
    ).to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=False)

    criterion = build_loss(cfg.loss, num_classes=NUM_CLASSES,
                           ignore_index=int(cfg.data.ignore_index))

    # ---------- optimizer + scheduler ----------
    if str(cfg.optim.optimizer).lower() == "adamw":
        optimizer = torch.optim.AdamW(
            (model.module if isinstance(model, DDP) else model).parameters(),
            lr=float(cfg.optim.lr), weight_decay=float(cfg.optim.weight_decay))
    elif str(cfg.optim.optimizer).lower() == "sgd":
        optimizer = torch.optim.SGD(
            (model.module if isinstance(model, DDP) else model).parameters(),
            lr=float(cfg.optim.lr), weight_decay=float(cfg.optim.weight_decay),
            momentum=0.9, nesterov=True)
    else:
        raise ValueError(f"Unknown optimizer: {cfg.optim.optimizer}")

    if str(cfg.scheduler.type).lower() == "poly":
        scheduler = warmup_poly_scheduler(
            optimizer, int(cfg.scheduler.warmup_epochs), int(cfg.train.epochs),
            len(train_loader), power=float(cfg.scheduler.poly_power),
            min_lr_factor=float(cfg.scheduler.min_lr_factor))
    else:
        scheduler = warmup_cosine_scheduler(
            optimizer, int(cfg.scheduler.warmup_epochs), int(cfg.train.epochs),
            len(train_loader),
            min_lr_factor=float(cfg.scheduler.min_lr_factor))

    scaler = GradScaler(enabled=bool(cfg.train.amp))
    ckpt_mgr = CheckpointManager(out_dir, monitor="val/mIoU", mode="max")

    # ---------- train ----------
    global_step = 0
    for epoch in range(int(cfg.train.epochs)):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        avg_loss, global_step = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler, criterion, device,
            epoch=epoch, total_epochs=int(cfg.train.epochs),
            log_interval=int(cfg.train.log_interval),
            grad_clip=float(cfg.train.grad_clip),
            logger=logger, global_step_start=global_step,
        )
        val_metrics = evaluate(model, val_loader, criterion, device,
                               num_classes=NUM_CLASSES,
                               ignore_index=int(cfg.data.ignore_index))
        epoch_log = {"epoch": epoch + 1, "train/loss": avg_loss, **val_metrics}
        if is_main_process():
            print(f"[ep {epoch+1}/{int(cfg.train.epochs)}] "
                  f"train_loss={avg_loss:.4f}  val_loss={val_metrics['val/loss']:.4f}  "
                  f"val_mIoU={val_metrics['val/mIoU']:.4f}  "
                  f"val_pa={val_metrics['val/pixel_acc']:.4f}")
        logger.log(epoch_log, step=global_step)

        sd = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
        ckpt_mgr.save(sd, epoch=epoch + 1, metrics=val_metrics)

    # ---------- final test ----------
    test_metrics = evaluate(model, test_loader, criterion, device,
                            num_classes=NUM_CLASSES,
                            ignore_index=int(cfg.data.ignore_index))
    if is_main_process():
        print(f"[FINAL TEST] {test_metrics}")
    logger.log({f"test/{k.split('/')[-1]}": v for k, v in test_metrics.items()
                if not k.startswith("val/iou_class_")},
               step=global_step + 1)
    logger.finish()
    cleanup_ddp()


if __name__ == "__main__":
    main()
