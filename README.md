# Quaternion Mamba Fusion

**Quaternion Mamba Fusion** 是一个基于 **PyTorch** 的多模态图像融合框架，创新性地结合了 **四元数 (Quaternion)** 数学理论与 **Mamba (Selective State Space Model)** 架构，用于解决红外 (Infrared) 与可见光 (Visible) 图像的高质量融合问题。

本模型利用四元数的四个分量自然地表示红外光强度与可见光的三通道颜色信息，并通过 Quaternion Mamba Block 在保持模态间相关性的同时，利用线性复杂度的 SSM 高效捕获全局上下文信息。

## 🌟 核心特性 (Key Features)

- **四元数表示 (Quaternion Representation)**:
  - 将 IR 图像作为实部，RGB 图像作为虚部，构建四元数输入 $q = IR + R \cdot i + G \cdot j + B \cdot k$。
  - 在特征提取和融合过程中始终保持跨模态的内在联系，避免了传统通道拼接导致的信息割裂。

- **Q-SSM (Quaternion Selective State Space Model)**:
  - 扩展了 Mamba 架构以支持四元数运算。
  - 结合了 CNN 的局部特征提取能力和 SSM 的长序列建模能力。
  - 实现了高效的四元数线性层和卷积层。

- **多尺度融合架构**:
  - 采用 Encoder-Decoder 结构，支持多尺度特征交互。
  - 包含专门设计的 Quaternion Fusion Module。

## 🛠️ 环境依赖 (Requirements)

- Python 3.8+
- PyTorch >= 2.0.0
- CUDA (推荐用于 GPU 加速)

安装依赖：

```bash
pip install -r requirements.txt
```

主要依赖库：
- `torch`, `torchvision`
- `einops` (用于张量重排)
- `opencv-python`, `pillow` (图像处理)
- `pyyaml`, `tqdm` (工具)

## 📂 数据准备 (Data Preparation)

你可以使用提供的脚本来查看数据集下载链接和组织结构说明：

```bash
python scripts/download_datasets.py
```

请按照以下结构组织数据集。默认配置下，数据根目录为 `./data`。

支持的数据集格式包括 **MSRS**, **TNO**, **RoadScene**, **M3FD** 等。

```text
data/
└── MSRS/                # 数据集名称
    ├── train/           # 训练集
    │   ├── ir/          # 红外图像 (.png/.jpg)
    │   └── vi/          # 可见光图像 (.png/.jpg)
    ├── test/            # 测试集
    │   ├── ir/
    │   └── vi/
    └── val/             # 验证集 (可选)
```

**注意**:
- `ir` 文件夹存放红外图像（灰度）。
- `vi` 文件夹存放可见光图像（RGB）。
- 对应的红外和可见光图像文件名必须相同。

## 🚀 使用指南 (Usage)

### 1. 训练 (Training)

使用默认配置开始训练：

```bash
python scripts/train.py
```

或者通过命令行参数覆盖配置文件路径（如果支持）：

```bash
# 可以在 scripts/train.py 中修改默认配置路径或添加参数解析
```

训练过程中的日志和模型权重将保存在：
- 日志: `./logs/` (TensorBoard)
- 权重: `./checkpoints/`

### 2. 测试与评估 (Testing)

加载训练好的模型权重进行测试：

```bash
python scripts/test.py --checkpoint checkpoints/best_model.pth
```

测试脚本会自动评估以下指标（如果提供了 GT）：
- SSIM (Structural Similarity)
- PSNR (Peak Signal-to-Noise Ratio)
- 融合特定的无参考指标 (如 SD, EN, SF 等，视实现而定)

结果将保存在 `./results/` 目录下。

### 3. 可视化 (Visualization)

你可以使用 TensorBoard 查看训练曲线和中间结果：

```bash
tensorboard --logdir logs
```

## ⚙️ 配置说明 (Configuration)

核心配置位于 `configs/default.yaml`，主要参数说明如下：

```yaml
# 模型参数
model:
  d_model: 128      # 嵌入维度
  d_state: 64       # SSM 状态维度
  n_layers: 4       # 层数

# 训练参数
train:
  batch_size: 8
  epochs: 200
  lr: 0.0001
  optimizer: "adamw"

# 数据参数
data:
  image_size: 256   # 训练时的图像裁剪/缩放大小
  train_datasets: ["MSRS"]
  test_datasets: ["TNO", "MSRS", "RoadScene"]

# 损失函数权重
loss:
  ssim_weight: 1.0
  texture_weight: 10.0
  intensity_weight: 5.0
```

## 📁 项目结构 (Project Structure)

```text
quaternion-mamba-fusion/
├── configs/             # 配置文件
├── notebooks/           # Jupyter 演示笔记本
├── quaternion_mamba/    # 核心代码库
│   ├── data/            # 数据集加载与增强
│   ├── losses/          # 损失函数定义
│   ├── models/          # 模型定义 (Q-SSM, FusionModel)
│   ├── quaternion/      # 四元数运算基础库 (ops, layers)
│   └── utils/           # 工具函数 (metrics, visualization)
├── scripts/             # 运行脚本 (train, test)
├── README.md            # 项目文档
└── requirements.txt     # 依赖列表
```

## 📝 引用 (Citation)

如果您在研究中使用了本项目，请引用：

*(待补充具体论文引用信息)*

---
*Created by Quaternion Mamba Team*
