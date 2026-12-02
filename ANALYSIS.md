# Seal2Real：论文 ↔ 复现代码 一致性审计

审计对象：
* 论文 `papers/Seal2Real_Document_Seal_Data_Generation.pdf`（arXiv:2310.00546v3）
* 官方代码 `train.py` / `pipeline.py` / `datasets.py` / `scheduler.py` / `utils.py`
* 复现代码 `seal2real/` + `scripts/` + `tests/`

结论先行：**官方代码只实现了论文 Step 1 的一半**，且缺陷会影响结果；
复现代码按公式补齐 Eq.1–Eq.6 与 Table 2 协议。下表逐条可核对。

---

## 1. 官方代码审计（保留作为证据）

| 位置 | 问题 |
|---|---|
| `train.py:108-125` | 读入 `init_fake_image` 但损失只用 `init_real_image`；`optimizer_prompt.step()` 同时更新两个 embedding，而 `fake_embedding.grad is None` → Adam 跳过 → **`T_f` 全程未被训练** |
| `train.py:92` | `iteration = 1162` 硬编码断点续训残留 |
| `train.py:28` | 无条件 `init_process_group(backend='nccl')`，单卡/CPU 直接崩 |
| `train.py:37,64-66,78,144` | `/placeholder/...` 硬编码路径 |
| `datasets.py:10` | `RealDataset.__init__` 忽略传入的 `dir_train`，改用占位路径 |
| `datasets.py:45-48` | `FakeDataset` 的 label 逻辑对纯合成集无意义（永为 0） |
| 全仓库 | **无 Eq.3–Eq.6、无 forger 网络、无对抗训练** |
| 全仓库 | 无 Seal-DB 合成、无下游任务、无配置文件 |

## 2. 论文要求 ↔ 复现实现

| # | 论文 | 复现代码 | 状态 |
|---|---|---|---|
| 1 | Eq.1，θ 冻结，学 `T_r`+`T_f` | `losses.eq1_prompt_loss` + `Stage1Trainer`（`set_denoiser_trainable(False)`） | ✅ 已对齐（测试：`test_stage1_eq2_is_not_run_while_unscheduled`） |
| 2 | Eq.2，prompt 固定，学 θ | `losses.eq2_unet_loss`（内部 detach prompt）+ `prompt_steps_per_unet` | ✅ |
| 3 | Eq.3 `L_prior` | `losses.eq3_prior_loss`（`t_r` 分布 + `T_r`） | ✅ |
| 4 | Eq.4 VGG 5 层加权 L2 | `losses.eq4_content_loss` + `VGGFeatureExtractor.forward_multi` | ✅ 公式级；`α_l`/层号为假设 |
| 5 | Eq.5 `L_prior + w·L_content` | `losses.eq5_forger_loss`；`stage2.w`（旧的 `alpha` 已弃用并自动迁移） | ✅ |
| 6 | Eq.6 交替对抗（`T_f,θ` ⟷ `φ`） | `eq6_adv_discriminator_loss` / `eq6_adv_forger_loss`；`Stage2Trainer` phase C | ✅ 已重写（测试断言 `T_f` 与 θ 真的变化） |
| 7 | Sec.2.3 三段式 | `Stage2Trainer.phases()` = content → forger → adversarial | ✅ |
| 8 | Sec.2.4 CLIP 冻结 | `DiffusersBackend` 冻结 `text_encoder`/`vae` | ✅ |
| 9 | Sec.1 印章透明背景保存 | `seal_synthesis` 输出 `rgba_*.png` | ✅ |
| 10 | Sec.3.1 Adam 2e-6 | `stage1.lr_unet` / `stage2.lr_sd_adv` = 2e-6 | ✅ |
| 11 | Table 2 同量 A/B | `scripts/run_downstream.py`（同一 split、同一数量） | ✅ 协议级 |
| 12 | Table 2 OCR = SwinTextSpotter | CRNN+CTC（`backend: swin` 抛 NotImplementedError） | ⚠️ 明确偏离 |

## 3. 本轮删除的错误设计

| 旧实现 | 问题 | 现在 |
|---|---|---|
| `L_image`（单层 VGG，`image_loss_weight`） | 论文没有这个损失；Eq.4 才是 VGG 感知损失 | 删除，VGG 归位到 Eq.4 |
| `adv_score = MSE(pred_f, pred_s)` | 两次**不同随机 t/噪声**的预测互比，无物理意义 | 删除，改为 Eq.6 的两个真实项 |
| Stage2 冻结 `T_f`/θ | Eq.6 要求它们被优化 | phase C 解冻并按 `adv_every` 更新 |
| `stage2.alpha` | 与 Eq.5 符号不一致 | 重命名 `w`，旧键自动迁移/冲突报错 |
| 像素 L2 当作 `L_content` | 与 Eq.4 公式不符 | 默认 `content_pixel_weight: 0.0` |

## 4. 验证

```
python -m pytest tests        # 33 passed（CPU，无网络，无 SD 权重）
python scripts/run_stage1.py --stub --steps 3 ...
python scripts/run_stage2.py --stub ...
python scripts/run_inference.py --stub --mode real|fake|forge ...
```

测试覆盖：
* `test_losses.py` —— Eq.1 双分支梯度、Eq.2 不碰 prompt、Eq.4 加权求和/层数校验、
  Eq.5 恒等式、Eq.6 左右项梯度归属；
* `test_training.py` —— 真实跑 3/6 步训练，断言 θ 冻结、`T_f` 变化、三段式、checkpoint 往返；
* `test_config.py` —— 未知键、`alpha` 迁移、schedule 校验、`--set` 覆写；
* `test_data.py` / `test_models.py` —— 合成与数据集、forger 形状、stub 后端接口。

## 5. 仍需人工确认的假设

1. `α_l` 全 1、VGG 层 `[3,8,17,26,35]`（论文只写 "l from 0 to 4"）。
2. 训练分辨率 512（论文未写；官方数据集 512 / 推理默认 256）。
3. prompt 学习率 2e-3（论文未给，取自官方代码）。
4. 三段步数 1000/4000/10000（论文只说"直到视觉满意"）。
5. 论文正文与 Eq.4 关于 "pixel space" 的表述互相矛盾；默认按公式（VGG）。
