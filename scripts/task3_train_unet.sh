#!/usr/bin/env bash
# 任务3: U-Net 单组训练
# 用法: bash scripts/task3_train_unet.sh <ce|dice|ce_dice>
set -euo pipefail
cd "$(dirname "$0")/.."

LOSS=${1:-ce_dice}
case "${LOSS}" in
  ce)       CFG=configs/task3/unet_ce.yaml ;;
  dice)     CFG=configs/task3/unet_dice.yaml ;;
  ce_dice)  CFG=configs/task3/unet_ce_dice.yaml ;;
  *) echo "Unknown loss: ${LOSS}  (expected: ce|dice|ce_dice)"; exit 1 ;;
esac

NPROC=${NPROC:-8}
SEED=${SEED:-42}
EXP_NAME=${EXP_NAME:-unet_${LOSS}_seed${SEED}}

torchrun --standalone --nproc_per_node=${NPROC} \
    task3_segmentation/train.py \
    --cfg "${CFG}" \
    --seed "${SEED}" \
    --exp_name "${EXP_NAME}"
