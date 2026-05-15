# Task 3: U-Net 语义分割实验

本项目在 Stanford Background Dataset 上从零实现 U-Net 语义分割模型，并比较三种损失函数：CE、Dice 和 CE+Dice。实验使用 PyTorch 完成，训练结果、分析图和定性可视化图保存在 `outputs/` 和 `report/` 目录下。

## 1. 代码结构

```text
task3_segmentation/
├── data/
│   ├── stanford_bg.py          # Stanford Background 数据集读取、标签清洗、固定划分
│   ├── transforms.py           # 训练/验证数据增强与归一化
│   └── stats_and_plot.py       # 类别频率统计
├── models/
│   └── unet.py                 # 从零实现 U-Net
├── losses/
│   ├── dice.py                 # 多分类 Dice Loss
│   └── combined.py             # CE / Dice / CE+Dice 损失构建
├── train.py                    # 训练入口
├── engine.py                   # 单轮训练与验证逻辑
├── eval_boundary_iou.py        # 边界 IoU 评估
├── plot_train_curves.py        # 训练曲线绘制
├── plot_freq_vs_iou.py         # 类别频率与 IoU 关系图
└── visualize_predictions.py    # 分割结果四联图可视化

configs/task3/
├── _base_.yaml                 # 通用训练配置
├── unet_ce.yaml                # CE loss
├── unet_dice.yaml              # Dice loss
└── unet_ce_dice.yaml           # CE+Dice loss

scripts/
├── task3_train_unet.sh         # 单次训练脚本
└── task3_run_all_losses.sh     # 3 loss × 3 seed 训练脚本
```

## 2. 数据集

数据集目录默认为：

```text
data/iccv09Data/
├── images/
└── labels/
```

标签共 8 类：`sky`、`tree`、`road`、`grass`、`water`、`building`、`mountain`、`foreground`。原始标签中的 unknown 区域会被映射为 `255`，并在训练和评价时作为 `ignore_index` 忽略。

数据划分采用固定 hash 划分：

```text
train / val / test = 500 / 107 / 108
```

## 3. 模型与训练设置

模型为从零实现的标准 U-Net：

- Encoder: 4 次下采样
- Bottleneck: 1024 通道
- Decoder: 4 次上采样，并与 encoder 特征做 skip connection
- Head: `1x1` 卷积输出 8 类 logits

主要训练设置：

| 项目 | 设置 |
|---|---|
| 输入尺寸 | `256 x 256` |
| 优化器 | AdamW |
| 学习率 | `1e-3` |
| 权重衰减 | `1e-4` |
| 学习率调度 | warmup 5 epoch + poly decay |
| 训练轮数 | 200 epoch |
| 单卡 4090 batch size | 16 |
| 随机种子 | 42 / 123 / 2024 |
| 损失函数 | CE / Dice / CE+Dice |

## 4. 运行方式

安装依赖：

```bash
pip install -r requirements.txt
```

单次训练示例：

```bash
python task3_segmentation/train.py \
  --cfg configs/task3/unet_ce.yaml \
  --seed 42 \
  --exp_name unet_ce_seed42 \
  --no_swanlab \
  --override train.batch_size=16 eval.batch_size=16 data.num_workers=4
```

完整训练三种损失函数、三个随机种子：

```bash
for loss in ce dice ce_dice; do
  for seed in 42 123 2024; do
    echo "==== loss=${loss} seed=${seed} ===="
    python task3_segmentation/train.py \
      --cfg configs/task3/unet_${loss}.yaml \
      --seed ${seed} \
      --exp_name unet_${loss}_seed${seed} \
      --no_swanlab \
      --override train.batch_size=16 eval.batch_size=16 data.num_workers=4
  done
done
```

训练输出包括：

```text
best.pt              # 验证集 mIoU 最优权重
last.pt              # 最后一个 epoch 权重
metrics.jsonl        # 每个 epoch 的训练和验证指标
resolved_config.yaml # 实际使用的配置
config.json          # 日志配置
```

本仓库中已生成的实验输出在百度网盘中


## 5. 生成报告图

训练曲线：

```bash
python task3_segmentation/plot_train_curves.py \
  --root outputs/outputs/task3 \
  --out report/figs/task3_train_curves.png
```

边界 IoU：

```bash
python task3_segmentation/eval_boundary_iou.py \
  --root outputs/outputs/task3 \
  --cfg_dir configs/task3 \
  --k 3 \
  --out report/figs/task3_boundary_iou.json
```

类别频率与 IoU 关系图：

```bash
python task3_segmentation/plot_freq_vs_iou.py \
  --root outputs/outputs/task3 \
  --data_root data/iccv09Data \
  --boundary_json report/figs/task3_boundary_iou.json \
  --out report/figs/task3_freq_vs_iou.png
```

定性可视化图：

```bash
python task3_segmentation/visualize_predictions.py \
  --cfg configs/task3/unet_ce.yaml \
  --ckpt outputs/outputs/task3/unet_ce_seed42/best.pt \
  --out report/figs/task3_qualitative_ce \
  --n 6 \
  --split val

python task3_segmentation/visualize_predictions.py \
  --cfg configs/task3/unet_dice.yaml \
  --ckpt outputs/outputs/task3/unet_dice_seed42/best.pt \
  --out report/figs/task3_qualitative_dice \
  --n 6 \
  --split val

python task3_segmentation/visualize_predictions.py \
  --cfg configs/task3/unet_ce_dice.yaml \
  --ckpt outputs/outputs/task3/unet_ce_dice_seed42/best.pt \
  --out report/figs/task3_qualitative_ce_dice \
  --n 6 \
  --split val
```

生成后的报告图片位于：

```text
report/figs/
```

## 6. 结果文件

```text
report/figs/task3_train_curves.png
report/figs/task3_freq_vs_iou.png
report/figs/task3_boundary_iou.json
report/figs/task3_qualitative_ce/
report/figs/task3_qualitative_dice/
report/figs/task3_qualitative_ce_dice/
```


