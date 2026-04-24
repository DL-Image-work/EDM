# 没有深度图的 EDM 模型训练指南

本指南详细介绍如何在没有深度图的情况下训练 EDM 模型，包括使用合成深度图和修改代码两种方法。

## 目录

1. [深度图在 EDM 中的作用](#深度图在-edm-中的作用)
2. [使用合成深度图](#使用合成深度图)
3. [修改代码不使用深度图](#修改代码不使用深度图)
4. [使用单目深度估计](#使用单目深度估计)
5. [使用 SLAM 系统生成数据](#使用-slam-系统生成数据)
6. [训练建议](#训练建议)

## 深度图在 EDM 中的作用

在 EDM 模型中，深度图主要用于以下功能：

1. **关键点 Warp**：将图像0中的关键点通过深度信息 warp 到图像1中，用于生成真实的匹配关系
2. **监督信号生成**：用于计算粗匹配和细匹配的监督信号
3. **深度一致性检查**：验证 warp 后的关键点深度是否一致

具体来说，深度图在 `warp_kpts` 函数中被使用，该函数执行以下步骤：
1. 从深度图中采样关键点的深度值
2. 将 2D 关键点反投影到 3D 相机坐标系
3. 使用相对位姿变换 3D 点
4. 将变换后的 3D 点投影回图像1的 2D 坐标系
5. 检查深度一致性

## 使用合成深度图

如果您没有真实的深度图，可以使用合成的深度图来训练 EDM 模型。

### 1. 平面假设深度图

最简单的方法是假设场景是平面的，生成恒定深度的深度图：

```python
import numpy as np
import torch

# 生成恒定深度的深度图
def generate_planar_depth(height, width, depth_value=1.0):
    """生成平面深度图"""
    depth = np.ones((height, width), dtype=np.float32) * depth_value
    return torch.tensor(depth)

# 在数据加载时使用
if not depth_available:
    depth0 = generate_planar_depth(height, width)
    depth1 = generate_planar_depth(height, width)
```

### 2. 从相机位姿生成深度图

如果您有相机位姿信息，可以使用简单的几何方法生成深度图：

```python
def generate_depth_from_pose(K, pose, height, width):
    """从相机位姿生成深度图"""
    # 创建像素网格
    x = np.linspace(0, width-1, width)
    y = np.linspace(0, height-1, height)
    xx, yy = np.meshgrid(x, y)
    
    # 反投影到相机坐标系
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    
    # 假设场景是平面，z=1
    depth = np.ones((height, width), dtype=np.float32)
    
    return torch.tensor(depth)
```

### 3. 修改数据加载器

修改 `CustomDataset` 类，当没有深度图时使用合成深度图：

```python
def __getitem__(self, idx):
    # ... 现有代码 ...
    
    # 读取深度图
    if self.mode in ["train", "val"]:
        try:
            # 尝试读取真实深度图
            depth0 = read_megadepth_depth(
                osp.join(self.root_dir, self.scene_info["depth_paths"][idx0]),
                pad_to=self.depth_max_size,
            )
            depth1 = read_megadepth_depth(
                osp.join(self.root_dir, self.scene_info["depth_paths"][idx1]),
                pad_to=self.depth_max_size,
            )
        except (FileNotFoundError, KeyError):
            # 使用合成深度图
            height, width = image0.shape[1], image0.shape[2]
            depth0 = generate_planar_depth(height, width)
            depth1 = generate_planar_depth(height, width)
    else:
        depth0 = depth1 = torch.tensor([])
    
    # ... 现有代码 ...
```

## 修改代码不使用深度图

另一种方法是修改 EDM 的代码，使其不依赖深度图进行训练。

### 1. 修改 warp_kpts 函数

创建一个不使用深度图的 warp 函数：

```python
@torch.no_grad()
def warp_kpts_without_depth(kpts0, T_0to1, K0, K1):
    """不使用深度图的关键点 warp
    使用归一化平面假设 (z=1)
    """
    N, L, _ = kpts0.shape
    
    # 归一化平面假设
    kpts0_h = torch.cat([kpts0, torch.ones(N, L, 1, device=kpts0.device)], dim=-1)
    
    # 反投影到相机坐标系 (z=1)
    kpts0_cam = K0.inverse() @ kpts0_h.transpose(2, 1).contiguous()
    
    # 刚性变换
    w_kpts0_cam = T_0to1[:, :3, :3] @ kpts0_cam + T_0to1[:, :3, [3]]
    
    # 投影
    w_kpts0_h = (K1 @ w_kpts0_cam).transpose(2, 1).contiguous()
    w_kpts0 = w_kpts0_h[:, :, :2] / (w_kpts0_h[:, :, [2]] + 1e-4)
    
    # 可见性检查
    h, w = 1000, 1000  # 假设图像大小
    covisible_mask = (w_kpts0[:, :, 0] > 0) * (w_kpts0[:, :, 0] < w-1) * 
                     (w_kpts0[:, :, 1] > 0) * (w_kpts0[:, :, 1] < h-1)
    
    # 由于没有深度图，所有点都被认为是有效的
    valid_mask = covisible_mask
    
    return valid_mask, w_kpts0
```

### 2. 修改 spvs_coarse 函数

修改 `spvs_coarse` 函数，使用新的 warp 函数：

```python
@torch.no_grad()
def spvs_coarse_without_depth(data, config):
    """不使用深度图的粗匹配监督信号生成"""
    # 1. misc
    device = data["image0"].device
    N, _, H0, W0 = data["image0"].shape
    _, _, H1, W1 = data["image1"].shape
    scale = config["EDM"]["LOCAL_RESOLUTION"]

    scale0 = scale * data["scale0"][:, None] if "scale0" in data else scale
    scale1 = scale * data["scale1"][:, None] if "scale0" in data else scale
    h0, w0, h1, w1 = map(lambda x: x // scale, [H0, W0, H1, W1])

    # 2. warp grids
    grid_pt0_c = create_meshgrid(h0, w0, False, device).reshape(1, h0 * w0, 2).repeat(N, 1, 1)
    grid_pt0_i = scale0 * grid_pt0_c
    grid_pt1_c = create_meshgrid(h1, w1, False, device).reshape(1, h1 * w1, 2).repeat(N, 1, 1)
    grid_pt1_i = scale1 * grid_pt1_c

    # mask padded region
    if "mask0" in data:
        grid_pt0_i = mask_pts_at_padded_regions(grid_pt0_i, data["mask0"])
        grid_pt1_i = mask_pts_at_padded_regions(grid_pt1_i, data["mask1"])

    # 使用新的 warp 函数
    _, w_pt0_i = warp_kpts_without_depth(
        grid_pt0_i,
        data["T_0to1"],
        data["K0"],
        data["K1"],
    )
    _, w_pt1_i = warp_kpts_without_depth(
        grid_pt1_i,
        data["T_1to0"],
        data["K1"],
        data["K0"],
    )
    w_pt0_c = w_pt0_i / scale1
    w_pt1_c = w_pt1_i / scale0

    # 3. 检查互近邻
    w_pt0_c_round = w_pt0_c[:, :, :].round().long()
    nearest_index1 = w_pt0_c_round[..., 0] + w_pt0_c_round[..., 1] * w1
    w_pt1_c_round = w_pt1_c[:, :, :].round().long()
    nearest_index0 = w_pt1_c_round[..., 0] + w_pt1_c_round[..., 1] * w0

    # 边界检查
    def out_bound_mask(pt, w, h):
        return (pt[..., 0] < 0) + (pt[..., 0] >= w) + (pt[..., 1] < 0) + (pt[..., 1] >= h)

    nearest_index1[out_bound_mask(w_pt0_c_round, w1, h1)] = 0
    nearest_index0[out_bound_mask(w_pt1_c_round, w0, h0)] = 0

    loop_back = torch.stack(
        [nearest_index0[_b][_i] for _b, _i in enumerate(nearest_index1)], dim=0
    )
    correct_0to1 = loop_back == torch.arange(h0 * w0, device=device)[None].repeat(N, 1)
    correct_0to1[:, 0] = False

    # 4. 构建 gt 匹配矩阵
    conf_matrix_gt = torch.zeros(N, h0 * w0, h1 * w1, device=device)
    b_ids, i_ids = torch.where(correct_0to1 != 0)
    j_ids = nearest_index1[b_ids, i_ids]

    conf_matrix_gt[b_ids, i_ids, j_ids] = 1
    data.update({"conf_matrix_gt": conf_matrix_gt})

    # 5. 保存粗匹配 gt
    if len(b_ids) == 0:
        b_ids = torch.tensor([0], device=device)
        i_ids = torch.tensor([0], device=device)
        j_ids = torch.tensor([0], device=device)

    data.update({"spv_b_ids": b_ids, "spv_i_ids": i_ids, "spv_j_ids": j_ids})

    # 6. 保存中间结果
    data.update(
        {
            "spv_w_pt0_i": w_pt0_i,
            "spv_pt1_i": grid_pt1_i,
            "spv_w_pt1_i": w_pt1_i,
            "spv_pt0_i": grid_pt0_i,
        }
    )
```

### 3. 修改 compute_supervision_coarse 函数

```python
def compute_supervision_coarse(data, config):
    assert len(set(data["dataset_name"])) == 1
    data_source = data["dataset_name"][0]
    if data_source.lower() in ["scannet", "megadepth"]:
        # 检查是否有深度图
        if "depth0" in data and data["depth0"].numel() > 0:
            spvs_coarse(data, config)
        else:
            spvs_coarse_without_depth(data, config)
    else:
        raise ValueError(f"Unknown data source: {data_source}")
```

## 使用单目深度估计

您可以使用预训练的单目深度估计模型生成深度图：

### 1. 安装深度估计模型

```bash
pip install monodepth2
# 或
pip install midas
```

### 2. 生成深度图

```python
from monodepth2 import Monodepth2
# 或
from midas import MiDaS

# 初始化深度估计模型
depth_estimator = Monodepth2()  # 或 MiDaS()

# 生成深度图
def generate_depth_map(image):
    """使用单目深度估计生成深度图"""
    depth = depth_estimator.predict(image)
    return depth

# 在数据加载时使用
image_np = cv2.imread(img_name0)
depth0 = generate_depth_map(image_np)
depth0 = torch.tensor(depth0)
```

### 3. 集成到数据加载器

修改 `CustomDataset` 类，使用单目深度估计生成深度图：

```python
def __getitem__(self, idx):
    # ... 现有代码 ...
    
    # 读取图像
    img_name0 = osp.join(self.root_dir, self.scene_info["image_paths"][idx0])
    img_name1 = osp.join(self.root_dir, self.scene_info["image_paths"][idx1])
    
    # 读取图像数据
    import cv2
    image0_np = cv2.imread(img_name0)
    image1_np = cv2.imread(img_name1)
    
    # 生成深度图
    depth0 = generate_depth_map(image0_np)
    depth1 = generate_depth_map(image1_np)
    
    # 读取灰度图像和掩码
    image0, mask0, scale0 = read_megadepth_gray(
        img_name0, self.img_resize, self.df, self.img_padding, self.augment_fn
    )
    image1, mask1, scale1 = read_megadepth_gray(
        img_name1, self.img_resize, self.df, self.img_padding, self.augment_fn
    )
    
    # ... 现有代码 ...
```

## 使用 SLAM 系统生成数据

如果您有视频序列，可以使用 SLAM 系统同时生成深度图和相机位姿：

### 1. 推荐的 SLAM 系统

- **ORB-SLAM3**：支持单目、双目和RGB-D
- **COLMAP**：结构从运动 (SfM) 系统
- **OpenVSLAM**：开源 SLAM 系统

### 2. 使用 COLMAP 生成数据

1. 安装 COLMAP
2. 运行 SfM  pipeline
3. 导出相机参数和点云
4. 生成深度图

### 3. 转换为 EDM 数据格式

将 SLAM 系统生成的数据转换为 EDM 所需的 NPZ 格式：

```python
# 从 COLMAP 导出的数据创建 NPZ 文件
def create_npz_from_colmap(colmap_data, scene_id):
    """从 COLMAP 数据创建 NPZ 文件"""
    # 提取相机参数
    intrinsics = []
    poses = []
    image_paths = []
    depth_paths = []
    
    # 填充数据...
    
    # 创建图像对
    pair_infos = []
    for i in range(len(image_paths)):
        for j in range(i+1, len(image_paths)):
            # 计算重叠度
            overlap_score = calculate_overlap(colmap_data, i, j)
            central_matches = []
            pair_infos.append(((i, j), overlap_score, central_matches))
    
    # 保存为 NPZ
    np.savez(
        f"{scene_id}.npz",
        pair_infos=pair_infos,
        image_paths=image_paths,
        depth_paths=depth_paths,
        intrinsics=intrinsics,
        poses=poses
    )
```

## 训练建议

### 1. 从预训练模型微调

如果您没有深度图，建议从预训练模型开始微调，而不是从 scratch 训练：

```bash
python train.py \
    configs/data/custom_trainval.py \
    configs/edm/custom/edm_custom.py \
    --exp_name=edm_custom_finetune \
    --gpus=8 \
    --batch_size=4 \
    --ckpt_path=weights/edm_outdoor.pth \
    --max_epochs=15
```

### 2. 调整训练参数

当使用合成深度图或修改后的代码时，建议调整以下参数：

- **学习率**：减小学习率，例如使用 1e-4
- **训练轮数**：增加训练轮数，例如 40-50 轮
- **数据增强**：启用数据增强，提高模型泛化能力
- **Top-K**：根据您的场景调整 Top-K 值

### 3. 监控训练过程

密切关注以下指标：

- **损失值**：确保损失稳定下降
- **AUC 指标**：评估匹配质量
- **可视化**：检查匹配结果是否合理

### 4. 评估和调整

在验证集上评估模型性能，并根据需要调整：

- 合成深度图的参数
- 单目深度估计模型
- 训练超参数

## 结论

即使没有真实的深度图，您仍然可以训练 EDM 模型，有以下几种方法：

1. **使用合成深度图**：假设平面场景或使用简单几何模型
2. **修改代码**：不使用深度图进行训练
3. **使用单目深度估计**：生成深度图
4. **使用 SLAM 系统**：同时生成深度图和相机位姿

推荐的方法是：
- 如果您有视频序列：使用 SLAM 系统生成数据
- 如果您只有单张图像对：使用单目深度估计或修改代码
- 无论使用哪种方法，都从预训练模型开始微调

通过这些方法，您可以在没有真实深度图的情况下成功训练 EDM 模型，适应您的特定应用场景。