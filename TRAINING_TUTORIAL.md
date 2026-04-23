# EDM 模型训练教程

本教程详细介绍如何训练和继续训练 EDM (Efficient Deep Feature Matching) 模型。

## 目录

1. [环境设置](#环境设置)
2. [数据准备](#数据准备)
3. [训练从 scratch 开始](#训练从-scratch-开始)
4. [继续训练](#继续训练)
5. [训练配置选项](#训练配置选项)
6. [监控训练过程](#监控训练过程)
7. [最佳实践](#最佳实践)
8. [故障排除](#故障排除)

## 环境设置

### 1. 安装依赖

```bash
# 创建 conda 环境
conda env create -f environment.yaml
conda activate edm

# 安装 PyTorch
conda install pytorch==2.0.0 torchvision==0.15.0 torchaudio==2.0.0 pytorch-cuda=11.8 -c pytorch -c nvidia -y

# 安装其他依赖
pip install -r requirements.txt
```

### 2. 检查环境

确保您的环境配置正确：

```bash
# 检查 PyTorch 是否可用
python -c "import torch; print(torch.cuda.is_available())"

# 检查版本
python -c "import torch; print(torch.__version__); print(torch.version.cuda)"

# 检查 EDM 模块是否可以导入
python -c "import src.edm; print('EDM module imported successfully')"
```

## 数据准备

EDM 使用与 LoFTR 相同的数据集格式，支持 MegaDepth (户外场景) 和 ScanNet (室内场景)。

### 1. 下载数据集

按照 LoFTR 的数据下载指南获取数据集：

- **MegaDepth**: 用于户外场景训练
- **ScanNet**: 用于室内场景训练

下载链接：[LoFTR 数据集](https://github.com/zju3dv/LoFTR/blob/master/docs/TRAINING.md)

### 2. 组织数据目录

将下载的数据集组织如下：

```
/workspace/data/
├── megadepth/
│   ├── train/
│   ├── test/
│   └── index/
└── scannet/
    ├── train/
    ├── test/
    └── index/
```

### 3. 创建软链接

```bash
# 设置 MegaDepth 测试集
ln -s /path/to/megadepth-1500-testset/* data/megadepth/test

# 设置 ScanNet 测试集
ln -s /path/to/scannet-1500-testset/* data/scannet/test
```

## 训练从 scratch 开始

### 1. 标准训练脚本

EDM 提供了标准的训练脚本：

- **户外场景训练**: `scripts/reproduce_train/outdoor.sh`

运行命令：

```bash
# 训练 MegaDepth (户外场景)
bash scripts/reproduce_train/outdoor.sh
```

### 2. 训练配置详解

标准训练配置如下：

| 参数 | 值 | 说明 |
|------|-----|------|
| 图像尺寸 | 832×832 | 训练时的输入图像大小 |
| 批大小 | 4 (每 GPU) | 8 GPU 时总批大小为 32 |
| 学习率 | 2e-3 | 标准学习率，会自动缩放 |
| 训练轮数 | 30 | 最大训练轮数 |
| 学习率 warmup | 3 epochs | 线性 warmup |
| 学习率调度 | MultiStepLR | 里程碑: [8, 12, 16, 20, 24] |
| 优化器 | AdamW | 权重衰减: 0.1 |
| 梯度裁剪 | 0.5 | 防止梯度爆炸 |

### 3. 自定义训练参数

您可以通过修改训练脚本来自定义参数：

```bash
# 例如，使用不同的 GPU 数量和批大小
n_gpus_per_node=4  # 改为 4 个 GPU
batch_size=8       # 每 GPU 批大小改为 8

# 或者修改最大训练轮数
max_epochs=50      # 改为 50 轮
```

## 继续训练

### 1. 从检查点恢复训练

要从之前的检查点继续训练，需要使用 `--ckpt_path` 参数：

```bash
# 方法 1: 修改训练脚本
ckpt="logs/tb_logs/edm_outdoor/checkpoints/last.ckpt"  # 指向您的检查点

# 方法 2: 直接运行命令
python train.py \
    configs/data/megadepth_trainval_832.py \
    configs/edm/outdoor/edm_base.py \
    --exp_name=edm_outdoor_continue \
    --gpus=8 \
    --batch_size=4 \
    --ckpt_path=logs/tb_logs/edm_outdoor/checkpoints/last.ckpt \
    --max_epochs=60  # 增加训练轮数
```

### 2. 检查点结构

检查点文件包含以下信息：

- 模型权重
- 优化器状态
- 学习率调度器状态
- 训练配置
- 训练进度

### 3. 恢复后的学习率策略

当从检查点恢复时：

- 学习率调度会从之前的状态继续
- Warmup 阶段会被跳过（如果已经完成）
- 训练会从之前的 epoch 继续计数

## 训练配置选项

### 1. 命令行参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `data_cfg_path` | 数据集配置文件路径 | 必需 |
| `main_cfg_path` | 主模型配置文件路径 | 必需 |
| `--exp_name` | 实验名称 | default_exp_name |
| `--gpus` | GPU 数量 | 1 |
| `--batch_size` | 每 GPU 批大小 | 4 |
| `--max_epochs` | 最大训练轮数 | 30 |
| `--ckpt_path` | 预训练或恢复检查点路径 | None |
| `--check_val_every_n_epoch` | 每 N 个 epoch 验证一次 | 1 |
| `--log_every_n_steps` | 每 N 步记录一次日志 | 100 |

### 2. 配置文件修改

主要配置文件：

- **模型配置**: `configs/edm/outdoor/edm_base.py`
- **数据集配置**: `configs/data/megadepth_trainval_832.py`

常见修改：

```python
# 模型配置修改示例
cfg.EDM.COARSE.TOPK = 3000  # 调整粗匹配 Top-K 数量
cfg.EDM.FINE.BI_DIRECTIONAL_REFINE = False  # 禁用双向细化

# 训练配置修改示例
cfg.TRAINER.CANONICAL_LR = 1e-3  # 减小学习率
cfg.TRAINER.MSLR_MILESTONES = [10, 20, 30]  # 修改学习率调度里程碑
```

## 监控训练过程

### 1. TensorBoard 日志

训练过程中会生成 TensorBoard 日志：

```bash
# 启动 TensorBoard
tensorboard --logdir=logs/tb_logs
```

访问 `http://localhost:6006` 查看训练指标。

### 2. 关键监控指标

- **损失值**：`loss`, `loss_c` (粗匹配损失), `loss_f` (细匹配损失)
- **评估指标**：`auc@5`, `auc@10`, `auc@20` (不同阈值下的 AUC)
- **学习率**：`lr-AdamW`
- **匹配可视化**：训练和验证过程中的匹配结果

### 3. 检查点保存

默认情况下，训练脚本会保存：

- 每轮验证后的最佳检查点（基于 `auc@10`）
- 最后一轮的检查点 (`last.ckpt`)
- 最多保存 10 个最佳检查点

## 最佳实践

### 1. 硬件要求

- **推荐配置**：8 张 GPU (如 NVIDIA V100/A100)
- **内存要求**：每 GPU 至少 16GB 内存
- **存储要求**：至少 500GB 空间用于数据集

### 2. 训练策略

- **从 scratch 训练**：使用默认配置，30 轮
- **微调**：使用预训练权重，减少学习率，10-15 轮
- **数据增强**：在 `configs/data/` 中启用数据增强

### 3. 超参数调优

- **学习率**：默认 2e-3，根据 batch size 自动缩放
- **批大小**：每 GPU 4-8，根据 GPU 内存调整
- **Top-K**：默认 `grid_size * 0.35`，可根据场景调整
- **损失权重**：粗匹配权重 1.0，细匹配权重 0.2

### 4. 提高训练效率

- 使用 `--parallel_load_data` 加速数据加载
- 增加 `--num_workers` 到 CPU 核心数的一半
- 启用 `--pin_memory` 加速数据传输
- 使用混合精度训练：设置 `EDM.MP=True`

## 故障排除

### 1. 常见错误

| 错误 | 可能原因 | 解决方案 |
|------|---------|----------|
| 显存不足 | 批大小过大 | 减小 `batch_size`，启用 `EDM.MP=True` |
| 数据加载失败 | 数据集路径错误 | 检查软链接和数据路径 |
| 训练速度慢 | 数据加载瓶颈 | 增加 `num_workers`，使用 SSD |
| 验证崩溃 | 内存不足 | 减小验证批大小为 1 |
| 精度不收敛 | 学习率过高 | 减小学习率，增加训练轮数 |

### 2. 性能问题

- **训练速度**：在 8x V100 GPU 上，每轮约需 4-6 小时
- **内存使用**：每 GPU 批大小为 4 时，约使用 12-16GB 显存
- **推理速度**：在 V100 上，约 15-20ms/对图像

### 3. 验证失败

如果验证失败：

1. 检查数据路径是否正确
2. 确保数据集格式与 LoFTR 兼容
3. 验证过程中使用批大小为 1
4. 检查 `min_overlap_score` 设置

## 训练输出示例

训练过程中的典型输出：

```
[rank:0] EDM LightningModule initialized!
[rank:0] EDM DataModule initialized!
[rank:0] Trainer initialized!
[rank:0] Start training!

Epoch 0:  10%|█         | 100/1000 [01:23<12:17,  1.22it/s, loss=0.123, auc@10=0.567]
```

## 结论

本教程提供了 EDM 模型训练的完整指南，包括环境设置、数据准备、训练配置和故障排除。通过遵循这些步骤，您可以成功训练和继续训练 EDM 模型，获得高质量的特征匹配性能。

如果您在训练过程中遇到任何问题，请参考项目的 GitHub 仓库或联系原作者获取支持。