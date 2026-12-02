# Seal2Real 复现（与论文公式逐条对齐）

论文：**Seal2Real: Prompt Prior Learning on Diffusion Model for Unsupervised
Document Seal Data Generation and Realisation**（arXiv:2310.00546，Yan / Huang / Chen，SIAT-CAS）

本仓库 = 官方仓库（`train.py` / `pipeline.py` / `datasets.py` / `scheduler.py` / `utils.py`）
\+ 一套按论文公式重写的复现代码。官方实现只覆盖了论文 Eq.1 的一部分（且 `T_f` 从未被训练），
Eq.3–Eq.6 与 Table 2 的评估完全缺失。

---

## 1. 论文公式 ↔ 代码位置

| 论文 | 位置 | 实现 |
|---|---|---|
| Eq.1 `L_prompts`（θ 冻结，优化 `T_r, T_f`） | p.9 | [`losses.py:eq1_prompt_loss`](seal2real/losses.py) → [`stage1_prompt_learning.py`](seal2real/stage1_prompt_learning.py) |
| Eq.2 `L_UNet`（prompt 固定，优化 θ） | p.9 | [`losses.py:eq2_unet_loss`](seal2real/losses.py) |
| Eq.3 `L_prior`（伪造图对齐真实先验） | p.10 | [`losses.py:eq3_prior_loss`](seal2real/losses.py) |
| Eq.4 `L_content`（VGG 5 层加权 L2） | p.10 | [`losses.py:eq4_content_loss`](seal2real/losses.py) + [`vgg_features.py`](seal2real/models/vgg_features.py) |
| Eq.5 `L_forger = L_prior + w·L_content` | p.11 | [`losses.py:eq5_forger_loss`](seal2real/losses.py) |
| Eq.6 `L_adversarial`（交替：`T_f,θ` ⟷ `φ`） | p.11 | [`losses.py:eq6_adv_*`](seal2real/losses.py) → [`stage2_forger.py`](seal2real/stage2_forger.py) |
| Sec.2.3 三段式调度（content → forger → 对抗） | p.11 | [`stage2_forger.py:Stage2Trainer.phases`](seal2real/stage2_forger.py) |
| Sec.2.4 CLIP 文本编码器全程冻结 | p.12 | [`sd_adapter.py:DiffusersBackend.__init__`](seal2real/models/sd_adapter.py) |
| Table 2 三个下游任务（同量数据 A/B） | p.17 | [`scripts/run_downstream.py`](scripts/run_downstream.py) |

> 早期版本里自创的 `L_image`（单层 VGG 特征 MSE）已删除：论文的 Eq.4 **本身就是** VGG
> 感知损失，Eq.6 是对抗项，不存在第三个感知损失。

## 2. 相对官方实现的修正

| 官方仓库 | 本仓库 |
|---|---|
| `train.py` 只反传 real 分支，`T_f` 永远不更新 | Eq.1 两个分支都参与，`T_f` 真实被训练 |
| θ 在 Eq.1 阶段仍 `requires_grad=True` | 显式 `set_denoiser_trainable(False)`，严格"冻结" |
| 路径全是 `/placeholder/...` | [`configs/default.yaml`](configs/default.yaml) + `--set` 覆盖 |
| 强制 `init_process_group(nccl)` | 单卡/CPU 可直接跑 |
| 无 Stage 2（Eq.3–6） | 完整三段式实现 |
| 无数据合成、无下游评估 | [`seal_synthesis.py`](seal2real/data/seal_synthesis.py)、Table 2 脚本 |

## 3. 目录与数据布局

```
data/
  real_seals/        真实印章图（无标注）        Stage1 的 I_r、Eq.6 左项
  synthetic_seals/   传统合成印章（img_/mask_/meta_/rgba_）  Stage1 的 I_s、Stage2 的输入
  documents/         无印章文档页              仅 on_document 合成模式使用
outputs/
  stage1/final.pth          {real_embedding, fake_embedding, denoiser, step}
  stage2/forger_final.pth   {"format":2,"arch":...,"state_dict":...}
  stage2/stage2_prior.pth   被 Eq.6 更新后的 θ 与 T_f
  realised/                 forger 输出（Table 2 的 B 组）
  table2_report.md          与论文 Table 2 并列的对照表
```

## 4. 运行顺序

```bash
pip install -r requirements.txt      # torch / diffusers / transformers / opencv / pillow
python scripts/prepare_data.py --make

# (可选) 生成合成印章：crop 模式 = 印章区域图
python scripts/generate_seal_db.py --num 10000 --mode crop --font C:/Windows/Fonts/simsun.ttc

# 阶段一 Eq.1 + Eq.2
python scripts/run_stage1.py

# 阶段二 Eq.3 - Eq.6
python scripts/run_stage2.py

# 推理：real / fake prompt 采样，或对合成印章做实现
python scripts/run_inference.py --mode real  --out outputs/gen_real.png
python scripts/run_inference.py --mode forge --input data/synthetic_seals/img_000001.jpg --out outputs/forged.png

# Table 2 协议：同量 A/B 对照
python scripts/run_downstream.py
```

离线（modelscope 下载到本地）时：`--set sd.local_path=/path/to/stable-diffusion-2-base`。

### 冒烟（无 GPU / 无 diffusers / 无权重）

```bash
python scripts/run_stage1.py --stub --steps 3 --set sd.resolution=32
python scripts/run_stage2.py --stub --set sd.resolution=32 \
    --set stage2.unet_base_channels=8 --set stage2.vgg_pretrained=false \
    --set stage2.content_steps=2 --set stage2.forger_steps=2 --set stage2.train_steps=6
```

`--stub` 用 [`models/stub_sd.py`](seal2real/models/stub_sd.py) 替换整个扩散后端，
只验证控制流与梯度路由，产生不了有意义的图像。

### 测试

```bash
python -m pytest tests          # 33 个用例，纯 CPU，无网络
```

> 本机系统临时目录不可用，`tests/conftest.py` 会把 `tempfile` 重定向到
> `tests/_artifacts`；若在别的机器上遇到 pytest 采集阶段报
> `No usable temporary directory`，先 `set TEMP=<可写目录>` 再运行。
> 部分环境在 `import torchvision` 时会在 stderr 打印一段
> `Windows fatal exception: access violation`（onnxruntime 初始化导致），
> 不影响测试结果与退出码。

## 5. 超参来源

| 参数 | 值 | 来源 |
|---|---|---|
| 初始 prompt 文本 | "A photo of document with real/fake seal" | 论文 p.7 |
| UNet 学习率 | 2e-6（Adam） | 论文 p.13 |
| prompt 学习率 | 2e-3 | 官方代码（论文未给） |
| `w`（Eq.5） | 1.0 | 论文只给符号 `w` |
| `α_l`（Eq.4） | 全 1 | 论文未给 |
| VGG 层 | `[3, 8, 17, 26, 35]` | 假设："l from 0 to 4" = 5 个 block 末 ReLU |
| 分辨率 | 512 | 假设（论文未写；官方数据集侧 512、推理侧默认 256） |
| 三段步数 1000/4000/10000 | — | 假设（论文只说"直到视觉满意"） |

## 6. 已知偏离（明确标注，不假装对齐）

1. **OCR 后端不是 SwinTextSpotter**：改用 CRNN+CTC（[`downstream/ocr.py`](seal2real/downstream/ocr.py)），
   因此 Table 2 第三行不可与 75.34 / 81.59 直接比较；`downstream.ocr.backend: swin` 会显式抛
   `NotImplementedError` 而不是给一个误导的数字。
2. **Eq.4 的 α_l 与层索引**为假设值。
3. **训练分辨率为 512** 为假设。
4. 论文正文说 `L_content` 让输出"remain similar in the pixel space"，但 Eq.4 公式是纯 VGG
   感知损失 —— 二者自相矛盾。默认按**公式**实现；需要像素兜底时设
   `stage2.content_pixel_weight > 0`。
5. 未实现：Fig.6 的 SOTA 文生图对比、Fig.8/9 用户研究、DDP 多卡。

## 7. 硬件

| 任务 | 显存 | 备注 |
|---|---|---|
| Stage 1（SD2-base, 512, bs=2/卡） | ~16–18 GB | 2×3090 可 DDP（未实现，单卡亦可） |
| Stage 2（frozen SD + VGG19 + forger） | ~19–21 GB | 吃紧时 `batch_size=1` 或 `unet.enable_gradient_checkpointing()` |
| 下游三任务 | ~4–6 GB | — |

10k 数据、bs=4（2 卡 × 2）、Stage1 5k 步 + Stage2 10k 步参考耗时约 7–13 小时。
