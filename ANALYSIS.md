# Seal2Real 官方代码分析报告

## 1. 仓库结构

```
Seal2Real/
├── README.MD        # 使用说明
├── framework.png    # 框架图
├── train.py         # 主训练脚本（阶段一 Prompt Learning）
├── pipeline.py      # StableEditPipeline（核心：训练 + 推理 + 编辑）
├── datasets.py      # RealDataset / FakeDataset
├── scheduler.py     # LMSDiscreteScheduler（自定义采样器）
└── utils.py         # 注意力操作工具（用于图像编辑）
```

## 2. 官方代码覆盖了论文哪些部分

| 论文组件 | 官方代码 | 状态 |
|---|---|---|
| 阶段一 Prompt Learning (Eq.1-2) | `train.py` + `pipeline.train_real/train_fake` | ✅ 有，但有 bug |
| 阶段二 Forger Network (Eq.3-6) | — | ❌ **完全缺失** |
| Seal-DB 数据集构建 | — | ❌ 缺失（README 指向 DocBank） |
| 下游任务评估（分割/鉴别/OCR） | — | ❌ 缺失 |
| 推理/生成 | `pipeline.__call__` / `prompt_generate` | ✅ 有 |
| 图像编辑（attention 操控） | `utils.py` + `weighted_generate` | ✅ 有（超出论文范围） |

## 3. 官方代码的具体问题

### 3.1 `train.py`

| 行号 | 问题 | 修复 |
|---|---|---|
| 28 | `torch.distributed.init_process_group(backend='nccl')` 强制分布式，单机无 GPU 会崩 | 改为可选 |
| 37 | `model_path = "/placeholder/path/to/model"` | 改为 argparse 参数 |
| 64-66 | `torch.load("/placeholder/path/to/fake_embedding.pth")` 硬编码路径，且**加载预训练 embedding 而非从头学** | 改为可配置；提供"从 prompt 文本初始化"选项 |
| 69-71 | `fake_embedding` / `real_embedding` 是 `nn.Parameter`，但形状 `[1, 77, 768]` 需与 UNet 的 `encoder_hidden_states` 匹配 | 保留，加 shape 检查 |
| 78 | `RealDataset(dir_train="/placeholder/path/to/real_data")` 硬编码 | 改为 argparse |
| 80 | `FakeDataset()` 无参数，但 `datasets.py` 中 `FakeDataset.__init__` 默认 `dir_train="/placeholder/path/to/fake_data"` | 统一 |
| 92 | `iteration = 1162` 硬编码起始值（疑似作者断点续训残留） | 改为 0 或可配置 |
| 94-156 | 主循环：每个 iteration 遍历整个 fake+real dataloader，但 `num` 计数逻辑混乱（`num = num + batchsize` 在 zip 循环内） | 重写为清晰的双数据流 |
| 114-121 | 只用了 `init_real_image`（真实图）做去噪，**fake 分支 `init_fake_image` 从未进入损失计算**！ | **严重 bug**：应同时优化 real/fake 两个 prompt |
| 124-125 | `noise_pred = pipe.unet(noisy_latents, timesteps, real_embedding.repeat(...))` 只用 real | 应交替或同时 |
| 126-141 | 只 `loss_real_diff.backward()`，`optimizer_prompt.step()` 同时更新两个 embedding，但只有 real 有梯度 | fake embedding 永远不更新 |
| 150 | `pipe(text_embeddings=real_embedding)` 推理时 `__call__` 期望 `[1, 77, 768]`，OK | — |

**核心 bug 总结**：官方 `train.py` 实际只训练了 **real prompt**，**fake prompt 从未被优化**（`init_fake_image` 读了但没进损失）。这与论文 Eq.1-2 的"同时学习 real/fake 两个 prompt"不符。

### 3.2 `pipeline.py`

- `train_fake` / `train_real`：与 `train.py` 逻辑重复，同样存在"只优化一个分支"的问题。
- `get_all_fake_embedding` / `get_all_real_embedding`：只优化 embedding，返回结果，**不微调 UNet**。
- `train_text_embedding` + `train_model`：单图文本反转 + UNet 微调，可用于单张图编辑。
- `__call__`：标准 DDIM 采样，接受 `text_embeddings` 参数，OK。
- `weighted_generate` / `prompt_generate` / `image_inversion`：基于 attention 操控的编辑，**超出论文范围**，依赖 `utils.py` 的 monkey-patch。
- 所有路径硬编码 `./placeholder_tmp_dir/`。

### 3.3 `datasets.py`

- `RealDataset.__init__` 忽略传入的 `dir_train`，硬编码 `/placeholder/path/to/real_data`（第 10 行）。
- `FakeDataset` 的 label 逻辑：路径含 "real" → 1，否则 → 0，但 FakeDataset 本应只含 fake 数据，label 始终为 0，无意义。
- 两者都 Resize 到 512×512，但论文未明确分辨率，512 对 SD 2-base 合理。

### 3.4 `scheduler.py`

- 自定义 LMS 采样器，用于推理，逻辑正确。

### 3.5 `utils.py`

- 注意力 monkey-patch，用于图像编辑（`weighted_generate`），与论文核心方法无关。

## 4. 官方代码 vs 论文的差距

1. **阶段二 Forger Network 完全缺失**：论文 Fig.4 的 `f_φ` U-Net、`L_prompt`、`L_content`、`L_image`、`L_adversarial` 四个损失、交替对抗训练——官方代码一行都没有。
2. **阶段一 fake prompt 未训练**（见 3.1 核心 bug）。
3. **Seal-DB 数据集构建脚本缺失**：论文说用传统方法合成 2 万张带标签印章图，官方没给合成代码。
4. **下游任务评估缺失**：U-Net 分割、CLIP 鉴别、SwinTextSpotter OCR 都没实现。
5. **无配置文件**：所有超参硬编码。
6. **无分布式训练支持**（虽然用了 DistributedSampler，但 train.py 强制 init_process_group）。

## 5. 复现计划

在 `D:\DSH\seal2real\` 下构建完整可运行代码：

```
seal2real/
├── requirements.txt
├── configs/
│   └── default.yaml
├── seal2real/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── forger_unet.py      # 阶段二 f_φ U-Net
│   │   └── vgg_features.py     # L_image 特征提取
│   ├── data/
│   │   ├── __init__.py
│   │   ├── datasets.py         # RealDataset / FakeDataset（修复版）
│   │   └── seal_synthesis.py   # 传统印章合成（生成 Seal-DB）
│   ├── stage1_prompt_learning.py   # Eq.1-2（修复 fake 分支）
│   ├── stage2_forger.py            # Eq.3-6（官方缺失，新写）
│   ├── inference.py                # 推理：用学到的 prompt 生成印章
│   └── downstream/
│       ├── __init__.py
│       ├── segmentation.py         # U-Net 印章分割
│       ├── authenticity.py         # CLIP 真伪鉴别
│       └── ocr.py                  # SwinTextSpotter OCR
├── scripts/
│   ├── run_stage1.py
│   ├── run_stage2.py
│   ├── run_inference.py
│   ├── run_downstream.py
│   └── generate_seal_db.py
├── data/
│   ├── real_seals/       # 用户放真实印章文档图
│   ├── synthetic_seals/  # 用户放传统合成印章图
│   └── documents/        # 无印章文档图
└── outputs/
```
