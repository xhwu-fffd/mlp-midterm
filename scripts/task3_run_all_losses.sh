#!/usr/bin/env bash
# 任务3 全部 loss 对比: 3 loss × 3 seed = 9 次训练
# 估时: ~4 h on 8×A100
set -euo pipefail
cd "$(dirname "$0")/.."

NPROC=${NPROC:-8}
export NPROC          # 确保子脚本继承
LOSSES=(ce dice ce_dice)
SEEDS=(42 123 2024)

for loss in "${LOSSES[@]}"; do
  for seed in "${SEEDS[@]}"; do
    echo "==== loss=${loss}  seed=${seed} ===="
    SEED=${seed} EXP_NAME="unet_${loss}_seed${seed}" \
      bash scripts/task3_train_unet.sh "${loss}"
  done
done

echo "All 9 loss runs done."
