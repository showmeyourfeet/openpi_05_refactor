# OpenPI 0.5 Refactor

Pi0.5 + G1D 双臂机器人训练/推理精简版。从 openpi 仓库中提取 pi05 相关代码，以 PyTorch 为唯一深度学习框架，移除 JAX/Flax/wandb 等重依赖。

## 安装

### 一键配置（推荐）

```bash
cd openpi_05_refactor
bash setup.sh
```

脚本会自动完成：检查/安装 uv → 创建 Python 3.11 虚拟环境 → 安装依赖 → 覆盖修改版 transformers 文件 → 验证安装。

### 手动安装

如果需要逐步执行：

#### 1. 创建虚拟环境

```bash
cd openpi_05_refactor
uv venv --python 3.11
uv sync
```

#### 2. 安装修改版 transformers 文件

Pi05 模型使用了自定义的 adaRMSNorm，需要将修改过的 transformers 源码覆盖到 venv 中：

```bash
cp -r transforms_replace/models/* .venv/lib/python3.11/site-packages/transformers/models/
```

#### 3. 验证安装

```bash
uv run python -c "
import sys; sys.path.insert(0, '..')
from openpi_05_refactor.models.pi05_model import Pi05Model
from openpi_05_refactor.models.pi05_config import Pi05Config
print('Pi05Model OK')
print('Pi05Config OK')
"
```

## 训练

### 快速开始

```bash
cd /your/path/to/openpi_05_refactor
bash start_training.sh
```

或者手动执行：

```bash
HF_LEROBOT_HOME=/your/path/to/datasets \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
uv run torchrun --standalone --nnodes=1 --nproc_per_node=4 \
    train.py configuration_task \
    --exp_name first_run
```

### 恢复训练

```bash
HF_LEROBOT_HOME=/your/path/to/datasets \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
uv run torchrun --standalone --nnodes=1 --nproc_per_node=4 \
    train.py configuration_task \
    --exp_name first_run --resume
```

### 单卡训练

```bash
HF_LEROBOT_HOME=/your/path/to/datasets \
CUDA_VISIBLE_DEVICES=0 \
uv run python train.py configuration_task \
    --exp_name single_gpu
```

### 覆盖参数

tyro 支持通过命令行覆盖任意配置参数：

```bash
uv run torchrun --standalone --nnodes=1 --nproc_per_node=4 \
    openpi_05_refactor/train.py configuration_task \
    --exp_name my_exp \
    --batch_size 64 \
    --num_train_steps 10000 \
    --lr_schedule.peak_lr 1e-5
```

## 配置

默认配置 `pi05_g1d_configuration_task`：

| 参数 | 值 |
|------|-----|
| action_dim | 32 |
| action_horizon | 50 |
| batch_size | 96（4 卡各 24） |
| num_train_steps | 20,000 |
| LR (peak) | 2e-5 |
| LR (warmup) | 500 steps |
| LR (decay) | cosine → 2e-6 |
| trainable_patterns | gemma_expert, action_in_proj, action_out_proj, time_mlp |
| 预训练权重 | /your/path/to/pi05_base |
| 检查点目录 | /your/path/to/ckpts |
| 数据集 | configuration/lerobot_datasets |

## 检查点

训练过程中会保存：

- `latest/` — 每 500 步覆盖，包含可训练参数 + 优化器状态（用于恢复训练）
- `<step>/` — 每 2000 步保留快照，仅可训练参数（用于选择最佳模型）
- `final/` — 训练结束时保存完整模型（用于推理部署）

## 目录结构

```
openpi_05_refactor/
├── train.py                 # 训练入口
├── start_training.sh        # 训练启动脚本
├── pyproject.toml           # 依赖声明
├── models/                  # 模型定义
│   ├── pi05_config.py       # Pi05Config
│   ├── pi05_model.py        # Pi05Model（前向/推理）
│   ├── gemma_pytorch.py     # PaliGemma + Action Expert
│   ├── gemma.py             # Gemma 配置（gemma_2b, gemma_300m）
│   └── observation.py       # Observation 数据结构
├── training/                # 训练逻辑
│   ├── config.py            # TrainConfig + 配置注册
│   ├── data_loader.py       # PyTorch DataLoader
│   └── optimizer.py         # LR 调度 + AdamW 配置
├── data/                    # 数据管线
│   ├── transforms.py        # 数据变换（归一化、tokenize 等）
│   ├── g1d_policy.py        # G1D 机器人数据变换
│   └── preprocessing.py     # 图像预处理 + 数据增强
├── shared/                  # 共享工具
│   ├── tree_utils.py        # 纯 Python 树操作
│   ├── normalize.py         # NormStats 加载/保存
│   ├── image_tools.py       # 图像缩放
│   ├── tokenizer.py         # PaligemmaTokenizer
│   └── download.py          # 资源下载
└── transforms_replace/      # 修改版 transformers 文件
    └── models/
        ├── gemma/           # adaRMSNorm 支持
        ├── paligemma/
        └── siglip/
```

## 依赖

核心依赖（完整列表见 pyproject.toml）：

- **torch** — 模型 + 训练
- **transformers** — PaliGemma / Gemma / SigLIP 架构
- **safetensors** — 权重加载/保存
- **lerobot** — 数据集加载（LeRobot v2.1 格式）
- **sentencepiece** — Tokenizer
- **tyro** — CLI 配置解析
- **tensorboard** — 训练日志

不再需要：jax, flax, augmax, orbax, wandb, openpi-client 等。

## TensorBoard

```bash
tensorboard --logdir /your/path/to/ckpts/pi05_g1d_configuration_task/first_run/tb_logs
```
