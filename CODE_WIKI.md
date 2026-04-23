# EDM (Efficient Deep Feature Matching) Code Wiki

## 项目概述

EDM 是 ICCV 2025 论文《EDM: Efficient Deep Feature Matching》的官方实现，它是一个高效的深度学习特征匹配框架，专注于图像对之间的特征点匹配任务。该项目继承了 EfficientLoFTR 的设计理念，并进行了进一步的优化。

- 论文链接：[arXiv:2503.05122](https://arxiv.org/abs/2503.05122)
- 开源许可：见 LICENSE 文件

## 目录结构

```
/workspace/
├── assets/                         # 样例数据和场景信息
│   ├── megadepth_test_1500_scene_info/
│   ├── phototourism_sample_images/
│   ├── scannet_sample_images/
│   └── scannet_test_1500/
├── configs/                        # 配置文件
│   ├── data/                       # 数据集配置
│   └── edm/                        # EDM 模型配置
├── data/                           # 数据集存放目录
│   ├── megadepth/
│   └── scannet/
├── deploy/                         # 部署相关代码（ONNX 导出和推理）
│   ├── edm_onnx_cpp/
│   ├── export_onnx.py
│   └── run_onnx.py
├── scripts/                        # 训练和测试脚本
│   ├── reproduce_test/
│   └── reproduce_train/
├── src/                            # 核心源代码
│   ├── config/                     # 配置管理
│   ├── datasets/                   # 数据集加载
│   ├── edm/                        # EDM 模型核心
│   │   ├── backbone/               # 特征提取网络
│   │   ├── head/                   # 匹配头
│   │   ├── neck/                   # 特征融合模块
│   │   └── utils/                  # 工具函数
│   ├── lightning/                  # PyTorch Lightning 封装
│   ├── losses/                     # 损失函数
│   ├── optimizers/                 # 优化器
│   └── utils/                      # 通用工具函数
├── weights/                        # 预训练权重存放目录
├── environment.yaml                # 环境配置
├── requirements.txt                # Python 依赖
├── train.py                        # 训练入口脚本
├── test.py                         # 测试入口脚本
└── demo_single_pair.ipynb          # 单对图像演示笔记本
```

## 系统架构

EDM 模型采用了经典的两阶段匹配架构（粗匹配+细匹配），其核心架构如下：

### 1. Backbone (特征提取)
- 使用 ResNet18 网络进行多尺度特征提取
- 输出 1/8、1/16、1/32 三个尺度的特征图
- 额外提供 1/8 尺度的精细特征用于细匹配

### 2. CIM (Correlation Injection Module，特征融合模块)
- 核心组件，用于特征聚合和交互
- 采用自注意力和交叉注意力机制进行特征交互
- 将多尺度特征融合为最终的粗匹配特征

### 3. Coarse Matching (粗匹配)
- 计算特征相似度矩阵
- 使用双重 softmax 进行匹配
- 筛选 Top-K 候选匹配点对

### 4. Fine Matching (细匹配)
- 对粗匹配结果进行精确细化
- 使用回归方式预测精确的匹配位置偏移
- 可选双向细化策略提高精度

## 核心模块详解

### 1. EDM 主类 ([src/edm/edm.py](file:///workspace/src/edm/edm.py))

`EDM` 类是整个模型的核心，负责整合各个子模块并执行完整的特征匹配流程。

**主要方法：**
- `__init__(config)`: 初始化各个子模块（backbone、neck、coarse_matching、fine_matching）
- `forward(data)`: 完整的前向推理流程

**前向流程：**
1. 特征提取：使用 ResNet18 提取多尺度特征
2. 特征融合：使用 CIM 模块进行特征交互和多尺度融合
3. 粗匹配：使用 CoarseMatching 模块进行粗匹配
4. 细匹配：使用 FineMatching 模块对粗匹配结果进行精确细化
5. （部署模式）输出匹配结果

### 2. ResNet18 Backbone ([src/edm/backbone/resnet.py](file:///workspace/src/edm/backbone/resnet.py))

轻量化的特征提取网络，专为特征匹配任务优化。

**架构特点：**
- 通道数：[32, 64, 128, 256, 256]（相比标准 ResNet18 更少）
- 输出多尺度特征：1/8、1/16、1/32
- 单独的 fine_conv 分支输出 1/8 尺度的精细特征
- 使用 BasicBlock 作为基本构建单元

**关键组件：**
- `BasicBlock`: 标准 ResNet 残差块
- `ResNet18`: 主干网络类

**forward 返回值：** `[x3, x4, x5, xf]`，分别对应 1/8、1/16、1/32 和精细特征

### 3. CIM 特征融合模块 ([src/edm/neck/neck.py](file:///workspace/src/edm/neck/neck.py))

CIM (Correlation Injection Module) 是特征交互和多尺度融合的核心模块。

**主要组件：**
- `Conv2d_BN_Act`: 封装的卷积-BN-激活层
- `CIM`: 主要模块类

**工作原理：**
1. 使用 LocalFeatureTransformer 在 1/32 尺度进行特征交互（自注意力+交叉注意力）
2. 通过特征金字塔结构将高层特征逐步上采样并与低层特征融合
3. 使用注意力门控机制自适应调整不同尺度特征的贡献
4. 最终输出 1/8 尺度的融合特征用于粗匹配

### 4. Coarse Matching ([src/edm/head/coarse_matching.py](file:///workspace/src/edm/head/coarse_matching.py))

负责进行粗粒度的特征匹配。

**关键方法：**
- `forward(feat_c0, feat_c1, data, mask_c0=None, mask_c1=None)`: 执行粗匹配
- `coarse_matching_selection(data)`: 从置信度矩阵中选择匹配点对

**匹配策略：**
1. 特征归一化后计算相似度矩阵
2. 双重 softmax 生成匹配置信度
3. Top-K 选择：选择置信度最高的 K 个匹配点
4. 坐标缩放：将特征图坐标映射回原始图像尺度

### 5. Fine Matching (细匹配)

细匹配模块对粗匹配结果进行精确的位置细化（具体实现在 `src/edm/head/fine_matching.py`）。

**主要特点：**
- 使用 RLE (Residual Log-likelihood Estimation) 损失
- 支持双向细化策略
- 预测精确的亚像素级偏移

### 6. 损失函数 ([src/losses/edm_loss.py](file:///workspace/src/losses/edm_loss.py))

`EDMLoss` 类负责计算训练过程中的损失。

**损失组成：**
1. **粗匹配损失**：Focal Loss（默认）或 Cross Entropy Loss
   - 参数：FOCAL_ALPHA=0.25, FOCAL_GAMMA=2.0
   - 权重：COARSE_WEIGHT=1.0

2. **细匹配损失**：RLE Loss (Residual Log-likelihood Estimation)
   - 使用 Laplace 或 Gaussian 分布建模预测误差
   - 权重：FINE_WEIGHT=0.2

**总损失：** `loss = loss_c * coarse_weight + loss_f * fine_weight`

### 7. 配置系统 ([src/config/default.py](file:///workspace/src/config/default.py))

使用 YACS 配置系统管理所有超参数。

**主要配置项：**

```python
# EDM 模型配置
EDM.LOCAL_RESOLUTION: 8                  # 粗匹配尺度，细匹配窗口大小
EDM.MP: False                            # 是否使用混合精度
EDM.HALF: False                          # 是否使用 FP16
EDM.COARSE.TOPK: 2048                    # 粗匹配选择的 Top-K 数量
EDM.COARSE.MCONF_THR: 0.2                # 匹配置信度阈值
EDM.FINE.BI_DIRECTIONAL_REFINE: True     # 是否使用双向细化

# 训练配置
TRAINER.CANONICAL_BS: 32                 # 标准 batch size (8 GPU × 4)
TRAINER.CANONICAL_LR: 2e-3               # 标准学习率
TRAINER.WARMUP_STEP: 4800                # 学习率 warmup 步数
TRAINER.OPTIMIZER: "adamw"               # 优化器类型
TRAINER.SCHEDULER: "MultiStepLR"         # 学习率调度器
TRAINER.MSLR_MILESTONES: [3, 6, 9, 12]   # MultiStepLR 的里程碑
TRAINER.MAX_EPOCHS: 30                   # 最大训练轮数

# 数据集配置
DATASET.TRAINVAL_DATA_SOURCE: "MegaDepth" # 训练/验证数据源
DATASET.TEST_DATA_SOURCE: "MegaDepth"     # 测试数据源
```

## 数据加载流程

### 1. 数据集支持

项目支持两个主要数据集：

- **MegaDepth**: 户外场景数据集，包含大视角变化的图像对
- **ScanNet**: 室内场景数据集，包含结构化室内环境

### 2. MegaDepthDataset ([src/datasets/megadepth.py](file:///workspace/src/datasets/megadepth.py))

MegaDepth 数据集的加载类。

**关键功能：**
- 加载图像对及其对应的深度图、相机内参、相对位姿
- 图像 resize 和 padding 处理
- 训练/验证/测试模式的不同处理
- 重叠度过滤（训练时使用 min_overlap_score=0.4）

**数据预处理：**
1. 读取灰度图像
2. 调整图像大小并 padding 为正方形
3. 读取深度图
4. 读取相机内参和相对位姿
5. 生成填充区域的 mask

### 3. MultiSceneDataModule ([src/lightning/data.py](file:///workspace/src/lightning/data.py))

PyTorch Lightning 的 DataModule，用于管理多个场景的数据集。

**主要功能：**
- 分布式训练场景分配（每个进程负责部分场景）
- 并行数据加载（可选，用于室内场景）
- RandomConcatSampler 用于场景平衡采样
- 训练/验证/测试 DataLoader 构建

## 训练流程详解

### 1. 训练入口 ([train.py](file:///workspace/train.py))

训练脚本的主入口，负责：
- 解析命令行参数
- 合并配置文件
- 初始化 PL_EDM 模型和数据模块
- 设置 TensorBoard 日志和 ModelCheckpoint
- 启动 PyTorch Lightning Trainer

**关键参数：**
- `data_cfg_path`: 数据集配置文件路径
- `main_cfg_path`: 模型配置文件路径
- `gpus`: 使用的 GPU 数量
- `batch_size`: 每个 GPU 的 batch size
- `max_epochs`: 最大训练轮数
- `ckpt_path`: 预训练 checkpoint 路径（可选）

### 2. PL_EDM Lightning 模块 ([src/lightning/lightning_edm.py](file:///workspace/src/lightning/lightning_edm.py))

PyTorch Lightning 的 LightningModule，封装了训练、验证和测试逻辑。

**关键方法：**

#### `__init__(config, pretrained_ckpt=None, ...)`
初始化模型、损失函数和预训练权重加载。

#### `configure_optimizers()`
构建优化器和学习率调度器：
- 优化器：AdamW (默认)
- 调度器：MultiStepLR (默认)
- 梯度裁剪：0.5

#### `optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)`
执行学习率 warmup：
- Warmup 类型：线性
- Warmup 步数：4800
- Warmup 比例：0.0（从 0 开始线性增长）

#### `training_step(batch, batch_idx)`
单个训练步骤：
1. 计算粗匹配监督信号
2. 前向传播通过 EDM 模型
3. 计算损失
4. 记录 TensorBoard 日志
5. （可选）生成匹配可视化图像

#### `validation_step(batch, batch_idx)` 和 `on_validation_epoch_end()`
验证步骤，计算评估指标：
- 对极误差
- 相对位姿误差（旋转误差和平移误差）
- AUC 指标（AUC@5、AUC@10、AUC@20）

#### `test_step(batch, batch_idx)` 和 `on_test_epoch_end()`
测试步骤，与验证类似但包含推理性能计时。

### 3. 标准训练配置 ([scripts/reproduce_train/outdoor.sh](file:///workspace/scripts/reproduce_train/outdoor.sh))

MegaDepth 数据集的标准训练配置：

```bash
TRAIN_IMG_SIZE=832
data_cfg_path="configs/data/megadepth_trainval_832.py"
main_cfg_path="configs/edm/outdoor/edm_base.py"

n_nodes=1
n_gpus_per_node=8
torch_num_workers=8
batch_size=4  # per GPU
max_epochs=30
```

**关键训练超参数（来自 configs/edm/outdoor/edm_base.py）：**
- 图像大小：832×832
- 学习率：2e-3（自动缩放，canonical BS=32）
- Warmup 步数：3 epochs
- 学习率调度器里程碑：[8, 12, 16, 20, 24]，gamma=0.5
- 粗匹配 Top-K：grid_size × 0.35
- 优化器：AdamW

### 4. 训练数据准备

根据 LoFTR 的设置准备训练数据：

1. 下载 MegaDepth 和 ScanNet 数据集
2. 按照 LoFTR 的数据处理流程处理数据集
3. 创建软链接到 `data/` 目录

## 测试/评估流程

### 1. 测试入口 ([test.py](file:///workspace/test.py))

测试脚本的主入口。

**关键参数：**
- `ckpt_path`: 必需，预训练模型路径
- `pixel_thr`: RANSAC 像素阈值（可选）
- `ransac`: RANSAC 方法（可选）
- `W/H`: 图像宽高（可选）

### 2. 标准测试配置 ([scripts/reproduce_test/](file:///workspace/scripts/reproduce_test/))

- `indoor.sh`: ScanNet 数据集测试
- `outdoor.sh`: MegaDepth 数据集测试
- `outdoor_loransac.sh`: 使用 LO-RANSAC 的 MegaDepth 测试

### 3. 评估指标

**对极几何指标：**
- 对极误差：重投影点到对极线的距离
- AUC@5、AUC@10、AUC@20：不同阈值下的 AUC

**相对位姿指标：**
- 旋转误差：估计旋转与真实旋转之间的角度差
- 平移误差：估计平移与真实平移之间的角度差
- 内点率：RANSAC 后的内点比例

## 部署与推理

### 1. ONNX 导出 ([deploy/export_onnx.py](file:///workspace/deploy/export_onnx.py))

将 PyTorch 模型导出为 ONNX 格式，便于部署。

### 2. ONNX 推理 ([deploy/run_onnx.py](file:///workspace/deploy/run_onnx.py))

使用 ONNX Runtime 进行推理，支持 TensorRT 后端加速。

### 3. C++ 推理 ([deploy/edm_onnx_cpp/](file:///workspace/deploy/edm_onnx_cpp/))

C++ 版本的推理实现，使用 ONNX Runtime C++ API。

## 依赖关系

### 1. 主要 Python 依赖

见 [requirements.txt](file:///workspace/requirements.txt) 和 [environment.yaml](file:///workspace/environment.yaml)：

- `torch>=2.0.0`
- `torchvision>=0.15.0`
- `lightning>=2.0.0`
- `einops`
- `loguru`
- `numpy`
- `opencv-python`
- `tqdm`
- `yacs`
- `matplotlib`

### 2. 环境设置

```bash
# 创建 conda 环境
conda env create -f environment.yaml
conda activate edm

# 安装 PyTorch
conda install pytorch==2.0.0 torchvision==0.15.0 torchaudio==2.0.0 pytorch-cuda=11.8 -c pytorch -c nvidia -y

# 安装其他依赖
pip install -r requirements.txt
```

## 关键类和函数速查表

### 模型类
| 类名 | 文件 | 功能 |
|------|------|------|
| EDM | src/edm/edm.py | 主模型类，整合所有模块 |
| ResNet18 | src/edm/backbone/resnet.py | 特征提取骨干网络 |
| CIM | src/edm/neck/neck.py | 特征交互与融合模块 |
| CoarseMatching | src/edm/head/coarse_matching.py | 粗匹配模块 |
| FineMatching | src/edm/head/fine_matching.py | 细匹配模块 |
| EDMLoss | src/losses/edm_loss.py | 损失函数 |
| PL_EDM | src/lightning/lightning_edm.py | PyTorch Lightning 封装 |

### 数据类
| 类名 | 文件 | 功能 |
|------|------|------|
| MegaDepthDataset | src/datasets/megadepth.py | MegaDepth 数据集加载 |
| ScanNetDataset | src/datasets/scannet.py | ScanNet 数据集加载 |
| MultiSceneDataModule | src/lightning/data.py | 多场景数据管理 |
| RandomConcatSampler | src/datasets/sampler.py | 场景平衡采样器 |

### 工具函数
| 函数 | 文件 | 功能 |
|------|------|------|
| compute_supervision_coarse | src/edm/utils/supervision.py | 计算粗匹配监督信号 |
| compute_supervision_fine | src/edm/utils/supervision.py | 计算细匹配监督信号 |
| compute_symmetrical_epipolar_errors | src/utils/metrics.py | 计算对极误差 |
| compute_pose_errors | src/utils/metrics.py | 计算位姿误差 |
| aggregate_metrics | src/utils/metrics.py | 聚合评估指标 |

## 快速使用指南

### 1. 训练模型

```bash
# MegaDepth 训练（8 GPU）
bash scripts/reproduce_train/outdoor.sh
```

### 2. 测试模型

```bash
# MegaDepth 测试
bash scripts/reproduce_test/outdoor.sh

# 使用 LO-RANSAC
bash scripts/reproduce_test/outdoor_loransac.sh

# ScanNet 测试
bash scripts/reproduce_test/indoor.sh
```

### 3. 单对图像演示

打开并运行 [demo_single_pair.ipynb](file:///workspace/demo_single_pair.ipynb) 笔记本。

### 4. 导出 ONNX 模型

```bash
cd deploy
pip install -r requirements_deploy.txt
python export_onnx.py
```

### 5. ONNX 推理

```bash
cd deploy
python run_onnx.py
```

## 常见问题与注意事项

1. **显存不足**：
   - 减小 batch size
   - 使用混合精度训练（设置 `EDM.MP=True`）
   - 减小图像输入尺寸

2. **训练速度慢**：
   - 增加 `num_workers`
   - 使用更快的存储设备（SSD）
   - 启用 `benchmark=True`（默认已启用）

3. **无法下载预训练权重**：
   - 查看项目 README 中的下载链接
   - 权重应放置在 `weights/` 目录

4. **数据集准备**：
   - 按照 LoFTR 的数据准备流程操作
   - 创建正确的软链接到 `data/` 目录

## 扩展性与开发指南

### 1. 添加新的数据集

1. 在 `src/datasets/` 目录下创建新的数据集类（类似 MegaDepthDataset）
2. 在 `configs/data/` 目录下创建对应的配置文件
3. 在 `src/lightning/data.py` 中添加对新数据集的支持

### 2. 修改模型架构

1. 可以替换 Backbone、Neck 或 Head 模块
2. 在 `configs/edm/` 目录下创建新的配置文件
3. 确保前向流程兼容

### 3. 添加新的损失函数

1. 在 `src/losses/` 目录下创建新的损失类
2. 修改 `src/losses/edm_loss.py` 或 `src/lightning/lightning_edm.py` 来使用新损失
3. 在配置文件中添加相关参数

## 参考文献

- EDM 论文：Li, Xi, Rao, Tong, and Pan, Cihui. "EDM: Efficient Deep Feature Matching." ICCV 2025.
- LoFTR：Sun, Jiaming, et al. "LoFTR: Detector-Free Local Feature Matching with Transformers." CVPR 2021.
- EfficientLoFTR：https://github.com/zju3dv/efficientloftr
- RLE：Residual Log-likelihood Estimation
