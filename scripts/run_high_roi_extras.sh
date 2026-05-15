#!/usr/bin/env bash
# High-ROI add-ons for task1 + task3:
#   1) Task1 Grad-CAM 三模型对比 (R18 baseline / +SE / +CBAM)
#   2) Task3 Boundary IoU on all 9 ckpts
#   3) Task3 freq-vs-IoU scatter (depends on #2's JSON)
#   4) Task3 train curve overlay (3 losses × 3 seeds, mean±std band)
# Total wall time: ~5 min on a single GPU.

set -euo pipefail
cd "$(dirname "$0")/.."

# Activate conda env (no-op if already inside `deeplearning`)
if ! python -c "import torch" 2>/dev/null; then
  source /root/miniconda3/etc/profile.d/conda.sh 2>/dev/null \
    || source "$HOME/miniconda3/etc/profile.d/conda.sh" 2>/dev/null \
    || true
  conda activate deeplearning
fi

mkdir -p report/figs

echo "============================================"
echo " 1) Task1 Grad-CAM (R18 baseline / +SE / +CBAM)"
echo "============================================"
python task1_classification/gradcam.py \
  --cfgs configs/task1/resnet18_pretrain.yaml \
         configs/task1/resnet18_se.yaml \
         configs/task1/resnet18_cbam.yaml \
  --ckpts outputs/task1/resnet18_pretrain_seed42/best.pt \
          outputs/task1/resnet18_se_seed42/best.pt \
          outputs/task1/resnet18_cbam_seed42/best.pt \
  --out report/figs/task1_gradcam/ \
  --n 8 --split test

echo
echo "============================================"
echo " 2) Task3 Boundary IoU (all 9 ckpts, K=3 px)"
echo "============================================"
python task3_segmentation/eval_boundary_iou.py \
  --root outputs/task3 \
  --cfg_dir configs/task3 \
  --k 3 \
  --out report/figs/task3_boundary_iou.json

echo
echo "============================================"
echo " 3) Task3 freq-vs-IoU scatter"
echo "============================================"
python task3_segmentation/plot_freq_vs_iou.py \
  --root outputs/task3 \
  --data_root data/iccv09Data \
  --out report/figs/task3_freq_vs_iou.png

echo
echo "============================================"
echo " 4) Task3 training curves overlay"
echo "============================================"
python task3_segmentation/plot_train_curves.py \
  --root outputs/task3 \
  --out report/figs/task3_train_curves.png

echo
echo "============================================"
echo " ALL DONE"
echo "  - report/figs/task1_gradcam/sample_*.png"
echo "  - report/figs/task3_boundary_iou.json"
echo "  - report/figs/task3_freq_vs_iou.png"
echo "  - report/figs/task3_train_curves.png"
echo "============================================"
