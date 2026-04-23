# 使用自己的数据训练 EDM 模型指南

本指南详细介绍如何使用自己的数据训练 EDM (Efficient Deep Feature Matching) 模型。

## 目录

1. [数据格式要求](#数据格式要求)
2. [准备自定义数据集](#准备自定义数据集)
3. [创建数据加载器](#创建数据加载器)
4. [配置文件修改](#配置文件修改)
5. [训练自定义数据](#训练自定义数据)
6. [评估和测试](#评估和测试)
7. [常见问题](#常见问题)

## 数据格式要求

EDM 模型使用与 LoFTR 相同的数据格式，主要基于 NPZ 文件存储场景信息。

### 1. NPZ 文件结构

每个场景需要一个 NPZ 文件，包含以下键：

| 键 | 类型 | 说明 |
|-----|------|------|
| `pair_infos` | 列表 | 图像对信息，每个元素格式为 `((idx0, idx1), overlap_score, central_matches)` |
| `image_paths` | 列表 | 图像路径列表，相对于数据集根目录 |
| `depth_paths` | 列表 | 深度图路径列表（训练和验证时需要） |
| `intrinsics` | 列表 | 相机内参列表，每个为 3x3 矩阵 |
| `poses` | 列表 | 相机位姿列表，每个为 4x4 变换矩阵 |

### 2. 数据字典格式

模型训练时需要的完整数据字典包含：

| 键 | 类型 | 说明 |
|-----|------|------|
| `image0`, `image1` | 张量 | 灰度图像，形状为 (1, h, w) |
| `depth0`, `depth1` | 张量 | 深度图，形状为 (h, w)（训练和验证时需要） |
| `T_0to1`, `T_1to0` | 张量 | 相对位姿，形状为 (4, 4) |
| `K0`, `K1` | 张量 | 相机内参，形状为 (3, 3) |
| `scale0`, `scale1` | 张量 | 图像缩放因子 |
| `mask0`, `mask1` | 张量 | 填充区域掩码（可选） |
| `dataset_name` | 字符串 | 数据集名称 |
| `scene_id` | 字符串 | 场景 ID |
| `pair_id` | 整数 | 图像对 ID |
| `pair_names` | 元组 | 图像路径对 |

## 准备自定义数据集

### 1. 数据收集

首先，收集您的图像数据，并确保：

- 图像对之间有一定的重叠度（推荐 > 40%）
- 有对应的深度图（训练时需要）
- 有相机内参和位姿信息

### 2. 生成 NPZ 文件

为每个场景创建一个 NPZ 文件：

```python
import numpy as np

# 示例：创建一个场景的 NPZ 文件
scene_id = "my_scene_001"

# 图像路径列表
image_paths = [
    "images/img001.jpg",
    "images/img002.jpg",
    "images/img003.jpg",
    # 更多图像...
]

# 深度图路径列表
depth_paths = [
    "depths/depth001.png",
    "depths/depth002.png",
    "depths/depth003.png",
    # 更多深度图...
]

# 相机内参列表（3x3 矩阵）
intrinsics = [
    np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]),
    # 更多内参...
]

# 相机位姿列表（4x4 矩阵）
poses = [
    np.eye(4),  # 第一个相机作为参考
    np.array([[r11, r12, r13, tx], [r21, r22, r23, ty], [r31, r32, r33, tz], [0, 0, 0, 1]]),
    # 更多位姿...
]

# 图像对信息
pair_infos = []
for i in range(len(image_paths)):
    for j in range(i+1, len(image_paths)):
        # 计算重叠度（可以使用特征匹配或其他方法）
        overlap_score = calculate_overlap_score(image_paths[i], image_paths[j])
        # 计算中心匹配点（可选）
        central_matches = calculate_central_matches(image_paths[i], image_paths[j])
        pair_infos.append(((i, j), overlap_score, central_matches))

# 保存为 NPZ 文件
np.savez(
    f"{scene_id}.npz",
    pair_infos=pair_infos,
    image_paths=image_paths,
    depth_paths=depth_paths,
    intrinsics=intrinsics,
    poses=poses
)
```

### 3. 组织数据目录

按照以下结构组织您的数据：

```
/custom_data/
├── index/           # NPZ 文件目录
│   ├── my_scene_001.npz
│   ├── my_scene_002.npz
│   └── ...
├── train/           # 训练数据
│   ├── images/      # 图像
│   └── depths/      # 深度图
└── test/            # 测试数据
    ├── images/      # 图像
    └── depths/      # 深度图
```

### 4. 创建场景列表文件

创建一个文本文件，列出所有场景的 NPZ 文件名（不含扩展名）：

```
# train_list.txt
my_scene_001
my_scene_002
my_scene_003
```

## 创建数据加载器

您有两种选择：

### 1. 使用现有的数据集类

修改现有的 `MegaDepthDataset` 类以适应您的数据格式：

```python
# 在 src/datasets/ 目录下创建 custom_dataset.py
import os.path as osp
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from loguru import logger

from src.utils.dataset import read_megadepth_gray, read_megadepth_depth

class CustomDataset(Dataset):
    def __init__(
        self,
        root_dir,
        npz_path,
        mode="train",
        min_overlap_score=0.4,
        img_resize=None,
        df=None,
        img_padding=False,
        depth_padding=False,
        augment_fn=None,
        fp16=False,
        **kwargs
    ):
        super().__init__()
        self.root_dir = root_dir
        self.mode = mode
        self.scene_id = npz_path.split(".")[0]

        # 加载场景信息
        self.scene_info = np.load(npz_path, allow_pickle=True)
        self.pair_infos = self.scene_info["pair_infos"].copy()

        del self.scene_info["pair_infos"]
        # 过滤低重叠度的图像对
        self.pair_infos = [
            pair_info
            for pair_info in self.pair_infos
            if pair_info[1] > min_overlap_score
        ]

        # 图像处理参数
        if mode == "train":
            assert img_resize is not None and img_padding and depth_padding
        self.img_resize = img_resize
        self.df = df
        self.img_padding = img_padding
        self.depth_max_size = 2000 if depth_padding else None

        # 数据增强
        self.augment_fn = augment_fn if mode == "train" else None
        self.coarse_scale = getattr(kwargs, "coarse_scale", 0.125)

        self.fp16 = fp16

    def __len__(self):
        return len(self.pair_infos)

    def __getitem__(self, idx):
        (idx0, idx1), overlap_score, central_matches = self.pair_infos[idx]

        # 读取图像
        img_name0 = osp.join(
            self.root_dir, self.scene_info["image_paths"][idx0])
        img_name1 = osp.join(
            self.root_dir, self.scene_info["image_paths"][idx1])

        # 读取灰度图像和掩码
        image0, mask0, scale0 = read_megadepth_gray(
            img_name0, self.img_resize, self.df, self.img_padding, self.augment_fn
        )
        image1, mask1, scale1 = read_megadepth_gray(
            img_name1, self.img_resize, self.df, self.img_padding, self.augment_fn
        )

        # 读取深度图
        if self.mode in ["train", "val"]:
            depth0 = read_megadepth_depth(
                osp.join(self.root_dir, self.scene_info["depth_paths"][idx0]),
                pad_to=self.depth_max_size,
            )
            depth1 = read_megadepth_depth(
                osp.join(self.root_dir, self.scene_info["depth_paths"][idx1]),
                pad_to=self.depth_max_size,
            )
        else:
            depth0 = depth1 = torch.tensor([])

        # 读取相机内参
        K_0 = torch.tensor(
            self.scene_info["intrinsics"][idx0].copy(), dtype=torch.float
        ).reshape(3, 3)
        K_1 = torch.tensor(
            self.scene_info["intrinsics"][idx1].copy(), dtype=torch.float
        ).reshape(3, 3)

        # 计算相对位姿
        T0 = self.scene_info["poses"][idx0]
        T1 = self.scene_info["poses"][idx1]
        T_0to1 = torch.tensor(np.matmul(T1, np.linalg.inv(T0)), dtype=torch.float)[
            :4, :4
        ]
        T_1to0 = T_0to1.inverse()

        # 转换为 FP16（如果需要）
        if self.fp16:
            image0, image1, depth0, depth1, scale0, scale1 = map(
                lambda x: x.half(), [image0, image1,
                                     depth0, depth1, scale0, scale1]
            )

        # 构建数据字典
        data = {
            "image0": image0,  # (1, h, w)
            "depth0": depth0,  # (h, w)
            "image1": image1,
            "depth1": depth1,
            "T_0to1": T_0to1,  # (4, 4)
            "T_1to0": T_1to0,
            "K0": K_0,  # (3, 3)
            "K1": K_1,
            "scale0": scale0,  # [scale_w, scale_h]
            "scale1": scale1,
            "dataset_name": "CustomDataset",
            "scene_id": self.scene_id,
            "pair_id": idx,
            "pair_names": (
                self.scene_info["image_paths"][idx0],
                self.scene_info["image_paths"][idx1],
            ),
        }

        # 添加掩码
        if mask0 is not None:  # img_padding is True
            if self.coarse_scale:
                [ts_mask_0, ts_mask_1] = F.interpolate(
                    torch.stack([mask0, mask1], dim=0)[None].float(),
                    scale_factor=self.coarse_scale,
                    mode="nearest",
                    recompute_scale_factor=False,
                )[0].bool()
            data.update({"mask0": ts_mask_0, "mask1": ts_mask_1})

        return data
```

### 2. 修改数据加载模块

在 `src/lightning/data.py` 中添加对自定义数据集的支持：

```python
# 在 _build_concat_dataset 方法中添加
if data_source == "CustomDataset":
    datasets.append(
        CustomDataset(
            data_root,
            npz_path,
            mode=mode,
            min_overlap_score=min_overlap_score,
            img_resize=self.mgdpt_img_resize,
            df=self.mgdpt_df,
            img_padding=self.mgdpt_img_pad,
            depth_padding=self.mgdpt_depth_pad,
            augment_fn=augment_fn,
            coarse_scale=self.coarse_scale,
            fp16=self.fp16,
        )
    )
```

## 配置文件修改

### 1. 创建数据集配置文件

在 `configs/data/` 目录下创建 `custom_trainval.py`：

```python
from src.config.default import _CN as cfg

# 数据集配置
cfg.DATASET.TRAINVAL_DATA_SOURCE = "CustomDataset"
cfg.DATASET.TEST_DATA_SOURCE = "CustomDataset"

# 训练数据
cfg.DATASET.TRAIN_DATA_ROOT = "/path/to/custom_data/train"
cfg.DATASET.TRAIN_NPZ_ROOT = "/path/to/custom_data/index"
cfg.DATASET.TRAIN_LIST_PATH = "/path/to/custom_data/train_list.txt"

# 验证数据
cfg.DATASET.VAL_DATA_ROOT = "/path/to/custom_data/train"  # 可以使用与训练相同的数据
cfg.DATASET.VAL_NPZ_ROOT = "/path/to/custom_data/index"
cfg.DATASET.VAL_LIST_PATH = "/path/to/custom_data/val_list.txt"

# 测试数据
cfg.DATASET.TEST_DATA_ROOT = "/path/to/custom_data/test"
cfg.DATASET.TEST_NPZ_ROOT = "/path/to/custom_data/index"
cfg.DATASET.TEST_LIST_PATH = "/path/to/custom_data/test_list.txt"

# 数据集参数
cfg.DATASET.MIN_OVERLAP_SCORE_TRAIN = 0.4
cfg.DATASET.MIN_OVERLAP_SCORE_TEST = 0.0
cfg.DATASET.AUGMENTATION_TYPE = "dark"  # 可选: None, 'dark', 'mobile'

# MegaDepth 相关参数（自定义数据集也可以使用）
cfg.DATASET.MGDPT_IMG_PAD = True
cfg.DATASET.MGDPT_DEPTH_PAD = True
cfg.DATASET.MGDPT_DF = 8
```

### 2. 创建模型配置文件

在 `configs/edm/` 目录下创建 `custom/edm_custom.py`：

```python
from src.config.default import _CN as cfg

# 训练配置
cfg.TRAINER.CANONICAL_BS = 4 * 8
cfg.TRAINER.CANONICAL_LR = 2e-3
cfg.TRAINER.WARMUP_STEP = int(36800 / cfg.TRAINER.CANONICAL_BS * 3)  # 3 epochs
cfg.TRAINER.WARMUP_RATIO = 0.1
cfg.TRAINER.MSLR_MILESTONES = [8, 12, 16, 20, 24]
cfg.TRAINER.EPI_ERR_THR = 1e-4

# 模型参数
cfg.EDM.COARSE.MCONF_THR = 0.05
cfg.EDM.FINE.SIGMA_THR = 1e-6
cfg.EDM.COARSE.BORDER_RM = 0

# Top-K 设置
cfg.EDM.COARSE.TOPK = int(832 / 8 * 832 / 8 * 0.35)  # 根据图像大小调整
```

## 训练自定义数据

### 1. 创建训练脚本

在 `scripts/reproduce_train/` 目录下创建 `custom.sh`：

```bash
#!/bin/bash -l

SCRIPTPATH=$(dirname $(readlink -f "$0"))
PROJECT_DIR="${SCRIPTPATH}/../../"

export PYTHONPATH=$PROJECT_DIR:$PYTHONPATH
cd $PROJECT_DIR

TRAIN_IMG_SIZE=832

data_cfg_path="configs/data/custom_trainval.py"
main_cfg_path="configs/edm/custom/edm_custom.py"

n_nodes=1
n_gpus_per_node=8
torch_num_workers=8
batch_size=4
pin_memory=true
exp_name="edm_custom"
ckpt=""

python -u ./train.py \
    ${data_cfg_path} \
    ${main_cfg_path} \
    --exp_name=${exp_name} \
    --gpus=${n_gpus_per_node} \
    --num_nodes=${n_nodes} \
    --accelerator="ddp" \
    --batch_size=${batch_size} \
    --num_workers=${torch_num_workers} \
    --pin_memory=${pin_memory} \
    --ckpt_path=${ckpt} \
    --check_val_every_n_epoch=1 \
    --log_every_n_steps=500 \
    --num_sanity_val_steps=10 \
    --benchmark=true \
    --max_epochs=30 \
    --split_data_idx=1
```

### 2. 运行训练

```bash
# 赋予执行权限
chmod +x scripts/reproduce_train/custom.sh

# 运行训练
bash scripts/reproduce_train/custom.sh
```

### 3. 从预训练模型微调

如果您想从预训练模型开始微调：

```bash
# 修改训练脚本
ckpt="weights/edm_outdoor.pth"  # 预训练权重路径

# 或者直接运行命令
python train.py \
    configs/data/custom_trainval.py \
    configs/edm/custom/edm_custom.py \
    --exp_name=edm_custom_finetune \
    --gpus=8 \
    --batch_size=4 \
    --ckpt_path=weights/edm_outdoor.pth \
    --max_epochs=15  # 微调轮数可以少一些
```

## 评估和测试

### 1. 创建测试脚本

在 `scripts/reproduce_test/` 目录下创建 `custom.sh`：

```bash
#!/bin/bash -l

SCRIPTPATH=$(dirname $(readlink -f "$0"))
PROJECT_DIR="${SCRIPTPATH}/../../"

export PYTHONPATH=$PROJECT_DIR:$PYTHONPATH
cd $PROJECT_DIR

data_cfg_path="configs/data/custom_trainval.py"
main_cfg_path="configs/edm/custom/edm_custom.py"
ckpt_path="logs/tb_logs/edm_custom/checkpoints/best.ckpt"

gpus=1
batch_size=1

python -u ./test.py \
    ${data_cfg_path} \
    ${main_cfg_path} \
    --gpus=${gpus} \
    --batch_size=${batch_size} \
    --ckpt_path=${ckpt_path} \
    --profiler_name="inference"
```

### 2. 运行测试

```bash
# 赋予执行权限
chmod +x scripts/reproduce_test/custom.sh

# 运行测试
bash scripts/reproduce_test/custom.sh
```

### 3. 评估指标

测试脚本会输出以下评估指标：

- AUC@5、AUC@10、AUC@20：不同阈值下的对极误差 AUC
- 旋转误差（R_errs）：估计旋转与真实旋转之间的角度差
- 平移误差（t_errs）：估计平移与真实平移之间的角度差
- 内点率：RANSAC 后的内点比例
- 推理时间：平均匹配时间

## 常见问题

### 1. 数据格式问题

**问题**：NPZ 文件格式错误
**解决方案**：确保 NPZ 文件包含所有必需的键，并且格式正确。

**问题**：缺少深度图
**解决方案**：对于测试，可以使用空的深度图；对于训练，建议提供深度图以获得更好的性能。

### 2. 训练问题

**问题**：显存不足
**解决方案**：减小批大小，启用混合精度训练（设置 `EDM.MP=True`）。

**问题**：训练不收敛
**解决方案**：检查学习率设置，确保数据格式正确，增加训练轮数。

**问题**：验证失败
**解决方案**：确保验证数据格式正确，使用批大小为 1 进行验证。

### 3. 性能问题

**问题**：训练速度慢
**解决方案**：增加 `num_workers`，使用 SSD 存储，启用 `--parallel_load_data`。

**问题**：匹配精度低
**解决方案**：调整 `Top-K` 参数，增加训练轮数，使用数据增强。

## 高级技巧

### 1. 数据增强

在 `configs/data/custom_trainval.py` 中启用数据增强：

```python
cfg.DATASET.AUGMENTATION_TYPE = "dark"  # 或 "mobile"
```

### 2. 学习率调度

根据您的数据集大小调整学习率调度：

```python
# 在 configs/edm/custom/edm_custom.py 中
cfg.TRAINER.MSLR_MILESTONES = [10, 20, 30]  # 对于较大的数据集
cfg.TRAINER.CANONICAL_LR = 1e-3  # 对于较小的数据集
```

### 3. 模型调整

根据您的应用场景调整模型参数：

```python
# 对于低光照场景
cfg.EDM.COARSE.MCONF_THR = 0.02

# 对于高分辨率图像
cfg.EDM.COARSE.TOPK = int(1024 / 8 * 1024 / 8 * 0.35)
```

## 结论

使用自己的数据训练 EDM 模型需要以下步骤：

1. 准备符合格式要求的 NPZ 文件
2. 组织数据目录结构
3. 创建自定义数据集加载器（或修改现有加载器）
4. 配置数据集和模型参数
5. 运行训练脚本
6. 评估模型性能

通过遵循本指南，您可以成功地使用自己的数据训练 EDM 模型，以适应特定的应用场景。如果遇到问题，请参考常见问题部分或联系项目作者获取支持。