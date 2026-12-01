# Seal2Real 复现代码

基于论文 **Seal2Real: Prompt Prior Learning on Diffusion Model for
Unsupervised Document Seal Data Generation and Realisation** (arXiv:2310.00546)
的完整 PyTorch 实现。

> 官方仓库 (`D:\DSH\Seal2Real\`) 只覆盖了**阶段一 Prompt Learning**，且存在
> 若干 bug（fake prompt 未训练、路径硬编码、强制分布式）。本仓库在分析官方
> 代码的基础上，**补全了阶段二 Forger Network、Seal-DB 合成、下游任务评估**，
> 并修复了所有已知问题。

---

## 目录结构

```
seal2real/
├── requirements.txt
├── configs/
│   └── default.yaml            # 全部超参
├── seal2real/
│   ├── __init__.py
│   ├── models/
│   │   ├── forger_unet.py      # 阶段二 f_φ U-Net
│   │   └── vgg_features.py     # L_image 的 VGG-19 特征提取
│   ├── data/
│   │   ├── datasets.py         # RealDataset / FakeDataset
│   │   └── seal_synthesis.py   # 传统印章合成 → 生成 Seal-DB
│   ├── stage1_prompt_learning.py   # Eq. 1–2  (修复版)
│   ├── stage2_forger.py            # Eq. 3–6  (官方缺失，新写)
│   ├── inference.py                # 推理 / 生成 / 伪造
│   └── downstream/
│       ├── segmentation.py         # U-Net 印章分割
│       ├── authenticity.py         # CLIP 真伪鉴别
│       └── ocr.py                  # OCR under seal
├── scripts/
│   ├── generate_seal_db.py     # 第 0 步：合成数据集
│   ├── run_stage1.py           # 第 1 步：Prompt Learning
│   ├── run_stage2.py           # 第 2 步：Forger Network
│   ├── run_inference.py        # 第 3 步：生成 / 伪造
│   └── run_downstream.py       # 第 4 步：下游任务评估
├── data/
│   ├── real_seals/             # ← 放真实印章文档图（无标注）
│   ├── synthetic_seals/        # ← 放传统合成印章图（或跑 generate_seal_db）
│   └── documents/              # ← 放无印章文档图（用于合成）
└── outputs/                    # 所有训练产物
```

---

## 安装

```bash
cd D:\DSH\seal2real
pip install -r requirements.txt
# GPU 版 PyTorch（按 CUDA 版本调整）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## 数据准备

| 目录 | 内容 | 说明 |
|---|---|---|
| `data/documents/` | 无印章文档图 (jpg/png) | 用于程序化合成印章 |
| `data/synthetic_seals/` | 传统合成印章文档图 | 可自己合成，或跑 `generate_seal_db.py` |
| `data/real_seals/` | 真实印章文档图 | **无需标注**，放扫描文档即可 |

如果 `data/documents/` 里没有文档图，可以先用空白页或任意 PDF 转图片。

### 自动生成合成数据集

```bash
python scripts/generate_seal_db.py --doc-dir data/documents --num 5000
# 有中文字体时加上：--font C:/Windows/Fonts/simsun.ttc
```

输出到 `data/synthetic_seals/`：`img_*.jpg` + `mask_*.png` + `meta_*.txt`。

---

## 训练流程

### 第 1 步 — Prompt Learning (Eq. 1–2)

```bash
python scripts/run_stage1.py --config configs/default.yaml
# CPU 小 demo（验证流程，不追求效果）：
python scripts/run_stage1.py --device cpu --steps 100
```

产物：`outputs/stage1/final.pth`（含 `real_embedding`、`fake_embedding`、微调后的 UNet）。

### 第 2 步 — Forger Network (Eq. 3–6)

```bash
python scripts/run_stage2.py --config configs/default.yaml
```

产物：`outputs/stage2/forger_final.pth`。

### 第 3 步 — 推理 / 生成

```bash
# 生成"真实风格"印章文档
python scripts/run_inference.py --mode real --out outputs/gen_real.jpg

# 生成"合成风格"印章文档
python scripts/run_inference.py --mode fake --out outputs/gen_fake.jpg

# 对一张合成印章图做"伪造"（提升逼真度）
python scripts/run_inference.py --mode forge \
    --input data/synthetic_seals/img_000001.jpg --out outputs/forged.jpg
```

### 第 4 步 — 下游任务评估 (Table 2)

```bash
python scripts/run_downstream.py --epochs 10
```

输出 MIOU（分割）、Accuracy（鉴别）、Accuracy（OCR）。

---

## 配置说明 (`configs/default.yaml`)

| 段 | 关键参数 | 默认值 | 说明 |
|---|---|---|---|
| `sd.model_id` | SD 基模型 | `stabilityai/stable-diffusion-2-base` | 需 ~5 GB 显存 |
| `stage1.lr_prompt` | prompt 学习率 | 1e-4 | 论文未给，参考 text-inversion |
| `stage1.lr_unet` | UNet 微调学习率 | 1e-5 | 小学习率防止灾难性遗忘 |
| `stage1.train_steps` | 训练步数 | 5000 | 按 GPU 调整 |
| `stage2.alpha` | content loss 权重 | 1.0 | Eq.5 的 α |
| `stage2.gan_warmup` | GAN 预热步数 | 500 | 先跑 content+prompt，再开对抗 |
| `stage2.gan_weight` | 对抗损失权重 | 0.1 | 防 GAN 模式崩溃 |

---

## 与官方代码的差异

| 项目 | 官方 `D:\DSH\Seal2Real\` | 本仓库 |
|---|---|---|
| 阶段一 fake prompt | ❌ 未训练（bug） | ✅ 同时优化 real+fake |
| 阶段二 Forger | ❌ 完全缺失 | ✅ 完整实现 Eq.3–6 |
| Seal-DB 合成 | ❌ 无 | ✅ `seal_synthesis.py` |
| 下游任务 | ❌ 无 | ✅ 分割/鉴别/OCR |
| 路径 | 硬编码 placeholder | ✅ argparse + yaml |
| 分布式 | 强制 NCCL | ✅ 可选 |
| 配置文件 | 无 | ✅ `default.yaml` |

详见 `D:\DSH\Seal2Real\ANALYSIS.md`。

---

## 硬件需求

| 任务 | 最低显存 | 建议 |
|---|---|---|
| Stage 1 (SD 2-base, 512×512, bs=2) | ~10 GB | A100 / 3090 |
| Stage 2 (forger + frozen SD) | ~12 GB | A100 / 3090 |
| Downstream (U-Net / CLIP) | ~4 GB | 2080 Ti+ |
| CPU demo (验证流程) | — | 任意，但极慢 |

本机 GT 730 (2 GB) 无法完整训练 SD，建议把训练任务放到 GPU 服务器上，
本机仅用于代码调试和数据准备。
