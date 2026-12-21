# 视觉 Latent WM：诊断与最小对照 / Visual latent WM: diagnosis and minimal comparison

## 结论边界 / Scope

只研究预测质量。保留 A 的全部旧代码和权重；新增 B/C，不覆盖旧模型。不进行 Critic、action conditioning 或 RFS 实验。当前使用离线冻结 QD 特征，不是共享 BEV Encoder 联合微调。

Prediction quality only. Existing A code and checkpoints are retained. B/C are additive experiments; no Critic, action conditioning or RFS. Offline frozen QD caches cannot fine-tune the shared image/BEV encoder.

## 低成本诊断 / Bounded diagnostics

在原有场景划分上，仅执行 GT Oracle、分辨率对照和误差分离。开发 4 场景、研究保留 8 场景；研究保留集已经多轮使用，不是未见过的论文最终测试集。

Only GT Oracle, resolution comparison and error separation were run on the existing 4 development and 8 research-held-out scenes. This repeatedly used holdout is not an untouched final paper test set.

| Diagnostic | Result | Interpretation / 解释 |
| --- | --- | --- |
| Perception GT history → frozen Motion WM | Held-out 1s full-population IoU 0.4824; current-matched IoU 0.9007 | Known-object short-term dynamics transfer; missing current/entering actors cap full-population scores / 已知对象运动可迁移，完整未来覆盖不足 |
| Same native detector, 200² vs 100² | Development current IoU 0.3448 vs 0.2897 | Compression loses useful geometric detail / 压缩有实际损失 |
| Native decoder on 20², stress test only | Current IoU 0 | Not an exact ablation of A's global attention; demonstrates coarse-only localization risk / 不是 A attention 的精确消融 |
| A current-frame prediction | Held-out IoU 0.2526 | Current perception/selection is already weak / 预测未来前已有明显错误 |
| A current-matched future | 1/2/3/5s: 0.3253 / 0.2479 / 0.2825 / 0.2582 | Current detections alone do not explain the remaining temporal error / 仍有历史与运动表示误差 |
| A matched history center error | 1.696 m | Noisy decoded histories feed kinematic priors / 噪声会进入速度与先验 |
| Neutral buffer vs fresh AE encoding | Max error 5.96e−8 | No stale neutral-state cache bug found / 未发现 neutral 缓存失配 |
| Raw vs normalized latent Smooth L1 | 0.1358 vs 0.3940 | Different scales; not evidence that one objective is better / 不能直接比较数值判断优劣 |

Precision/Recall use class-aware one-to-one center matching below 2 m, with centers inside the same 60×30 m evaluation ROI. This differs from earlier all-range diagnostic P/R. Current-matched future IoU fixes the current selected object identities; no future matching is used to choose a favorable subset. All IoUs are dynamic box footprints at 0.6 m, not complete voxel occupancy.

Precision/Recall 为同类别、2 米内的一对一中心匹配，统计同一评测 ROI 内对象。matched future 固定当前已匹配对象，不按未来结果挑选。这里全是动态框占用 IoU，不是完整体素 Occ。

主要证据指向：底层五相机感知与特征压缩、对象筛选/重复查询，以及历史视觉信息被压成单个 query 后再拟合几何 latent 的适配瓶颈。不能据此证明 Geometry AE 是唯一根因，也不能把 Motion 的 0.8607 与相机输入的分数直接作公平架构比较。

Evidence points to five-camera perception and compression, object selection/duplicate queries, and the single-query-to-geometry-history adaptation bottleneck. Geometry AE is not established as the sole cause. Motion GT-input 0.8607 is not a matched architectural comparison with image input.

源码确认：感知微调只更新最后分类/回归分支，共享 BEV 未训练。A 从一个 128D query 生成四个 16D 历史 latent；当前框与解码当前 latent 不强制一致：缓冲 neutral 正确，并不代表每个预测的当前 latent 符合 Motion 预训练的当前状态约定；历史框最后一帧又被显式当前框覆盖，存在接口一致性风险。Future Presence Head 冻结，但输出参与筛选，没有适配域对应监督。约 70% 的“GT 周围 2 米查询命中数”为重复命中；这个类别无关诊断只描述候选冗余，不是最终检测重复率。大多数可见 GT 附近已有 native 查询，±4m 限制不是本次最有力的主因证据。

Source checks confirm last-branch-only perception tuning, a single 128D query producing all four 16D historical states, and unconstrained agreement between the explicit current box and decoded current latent. A's frozen future-presence head affects gating without adaptation supervision. About 70% of near-GT query hits are redundant in a class-agnostic candidate diagnostic, not a final detection duplicate metric. The ±4m correction limit is not the strongest supported root cause because most visible GT already have nearby native queries.

## 数据与预处理 / Data and preprocessing

64 个训练场景，每场景 10 个滑动窗口，共 **640**；开发 4、保留 8 个窗口保持与 A 原评测时刻一致。窗口历史 t−1.5/−1/−0.5/t，未来 1/2/3/5s。以真实时间戳寻找最近帧，误差不超过 60ms；缺帧时移动候选锚点，不复制或伪造帧。场景划分不变，缓存按唯一时刻复用。共 1591 个唯一五相机时刻，7955 张实际输入/teacher 图像。

64 training scenes × 10 sliding windows = **640** windows; 4 development and 8 held-out windows retain the original A evaluation timestamps. Historical offsets are −1.5/−1/−0.5/0 s; future horizons are 1/2/3/5 s. Nearest real timestamps must be within 60 ms. Unavailable windows shift their candidate anchors rather than duplicate/fabricate frames. Scene assignments are unchanged. Caching 1591 unique five-camera timestamps reuses 7955 real camera images across overlapping windows.

原始共享 BEV 为 256×200×200，完整 FP16 缓存。历史使用实测位姿变换到当前坐标，平面采样 z=0；框监督用完整刚体变换。未来图像只生成监督目标；未来位姿只生成训练标签和评测坐标，不进入 predictor。可见性掩码与正激光标签来自真实 Waymo Perception，不是 QD 伪框标签；无激光点的未知当前框不作为负例。标签缺失不等于物理对象消失。

Cache full 256×200×200 shared BEV features in FP16. Measured poses align history to current ego coordinates with planar z=0 feature sampling; labels use rigid transforms. Future images produce targets only. Future poses generate target/evaluation coordinates only. Visibility and positive laser labels are real Waymo Perception supervision, not QD pseudo boxes. Unknown current labels are ignored. Missing labels do not prove physical disappearance.

## A/B/C 架构 / Architectures

- **A**：原 Geometry AE + Motion Transformer；作为现有端到端接入基线，旧训练只有 64 窗口。B/C 的 640 窗口预算不同，不能将 A/B/C 差异全归因于架构。
- **B**：Visual Feature AE + Pure Latent Transformer。采用训练集协方差拟合的 **128D PCA 线性 AE**，重建 256D QD 特征；冻结后用于逐点特征编码和 teacher。不是几何 AE。
- **C**：无独立 AE。固定正交随机投影与训练集幅值校准，产生 128D teacher 特征；学生直接学习视觉对象 token。不训练特征重建 decoder。

A is the existing Geometry-AE/Motion-Transformer baseline trained on 64 windows. B/C use 640; comparisons against A therefore confound architecture with data/budget. B uses an exact train-fitted rank-128 linear visual feature AE; C has no reconstruction encoder/decoder and uses a fixed orthonormal teacher projection with train-only scale calibration. This initial B tests a linear AE, not all nonlinear feature AEs. Both have 128D representations.

B 的线性 AE 是平方重建误差下最优 rank-128 解；其拟合只需一次训练数据协方差遍历，无额外梯度预训练轮数。B/C 都只用训练集确定均值与方差；不使用开发/保留集拟合 teacher。选择这种最小版本，是为了避免把额外 AE 网络规模与预训练更新次数混入预算对照。

The linear AE is the optimal rank-128 squared-error reconstruction solution. One streaming training-only covariance fit needs no extra gradient-pretraining updates. Both modes calibrate from training data only. This minimal choice avoids confounding an extra nonlinear model and optimization budget with the need for an AE.

```text
Historical images → frozen QD shared BEV (200×200)
  → per-frame Object Cross Attention
      40×40 global context + full-resolution local samples
      recurrent same-slot querying: current → older frames
  → four independent 128D historical object tokens
  → temporal Transformer encoder (2 layers)
    + current-object scene attention
    + causal future Transformer decoder (2 layers)
  → 1/2/3/5s visual tokens
  → auxiliary box / class / presence heads
```

192 个固定学习槽，四头 attention；同一槽逐帧递归查询，推理不需要 GT ID、Hungarian 或手工关联。局部采样位置由 token 学习，使用完整 200² 特征，不是 20² 唯一输入。辅助框头允许全局中心变化，没有 ±4m 修正限制。框头和 presence 输出都不进入 WM；不存在显式历史框解码、速度/加速度拟合或 CV prior。

192 learned slots with four attention heads keep their indices through recurrent per-frame querying. Inference needs no GT IDs, Hungarian assignment or manual tracking. Learned local positions read full-resolution maps, with 40² context; no 20²-only input. Box readouts permit global center changes without a ±4m correction cap. Neither geometry nor presence outputs feed the WM. There are no decoded-history kinematics or CV priors.

训练用当前 Hungarian 配对确定槽与真实对象的监督关系，再用真实 GT ID 找过去/未来同一对象。Teacher 从真实对象 ROI 的冻结 QD 特征得到目标 token，ROI 采样只用于监督，不提供推理查询或预测位置。未在当前标注中的新出现对象仍是能力限制，完整未来评测保留这些对象，不通过删掉它们提高分数。

Training-only current Hungarian matching assigns slots to real objects; GT IDs select matching past/future targets. The fixed teacher pools frozen future QD features over GT ROIs. ROI/ID information is label construction only, never inference query initialization. Objects absent from current supervision remain a limitation; full-population future evaluation retains them.

## Loss 和预算 / Loss and budget

```text
L = L_visual + L_geometry + L_class + 0.2 L_presence
```

- Visual：固定总体幅值校准后的 raw token Smooth L1，不对每个 token 独立 LayerNorm。未来四时刻权重 1，历史四时刻权重 0.25，只统计有效标签。
- Geometry：目标尺寸归一化中心 Smooth L1 + 0.25×log-size Smooth L1 + 0.25×(1−cos(2Δyaw))；作用于历史/未来辅助框。
- Class：车辆/行人/骑行者/背景 CE，背景权重 0.2；未知和不可见负例忽略。
- Presence：所有时刻监督标签有效性/占用概率 BCE；不把这个概率宣称为物理存在真值。

Visual loss is Smooth L1 on population-calibrated raw visual tokens, with future weight 1 and historical weight .25. Geometry uses normalized center, log dimensions and doubled-yaw terms. Class CE has background weight .2 and ignores unknown/invisible negatives. Presence BCE supervises label validity/occupancy support, not proven physical disappearance. Both modes use identical losses.

B/C 同 seed43、640 窗口、batch1、3000 更新、AdamW 1e−4、weight decay1e−4、clip1，2 层历史 encoder/2 层 causal decoder。每250步在开发集从预先指定阈值0.15/0.3/0.5选择，完成后评测研究保留集。没有大规模超参扫描。检查特征通道方差、时序方差、有效秩及槽身份一致性；非零总体方差不能单独证明没有时间塌缩。

B/C share seed43, 640 windows, batch1, 3000 AdamW updates at 1e−4, weight decay1e−4 and clip1. Select every250 updates on development from predeclared thresholds .15/.3/.5, then evaluate holdout. Monitor channel/temporal variance, effective rank and slot identity consistency. Nonzero aggregate variance alone does not exclude temporal collapse.

## 复现命令 / Reproduction

```bash
# Prepare once; cache jobs run on separate GPUs.
research/perception/run.sh qwen_drive_world_model.visual_latent.prepare
CUDA_VISIBLE_DEVICES=0 research/perception/run.sh qwen_drive_world_model.visual_latent.export --worker 0 --workers 2
CUDA_VISIBLE_DEVICES=1 research/perception/run.sh qwen_drive_world_model.visual_latent.export --worker 1 --workers 2
# Wait for BOTH exporters before the following commands.
research/perception/run.sh qwen_drive_world_model.visual_latent.codec
CUDA_VISIBLE_DEVICES=0 research/perception/run.sh qwen_drive_world_model.visual_latent.train --mode B --steps 3000
CUDA_VISIBLE_DEVICES=1 research/perception/run.sh qwen_drive_world_model.visual_latent.train --mode C --steps 3000
# Wait for both training runs.
research/perception/run.sh qwen_drive_world_model.visual_latent.report
```

诊断 / Diagnostics:

```bash
CUDA_VISIBLE_DEVICES=0 research/perception/run.sh qwen_drive_world_model.visual_latent.diagnostics oracle
CUDA_VISIBLE_DEVICES=0 research/perception/run.sh qwen_drive_world_model.visual_latent.diagnostics resolution
CUDA_VISIBLE_DEVICES=0 research/perception/run.sh qwen_drive_world_model.visual_latent.diagnostics errors
```

训练拒绝覆盖已有 run。训练产物在 `outputs/world_model/visual_latent/`；精选小型 JSON 在 `research/world_model/results/visual_latent/`。英文图在 `outputs/world_model/visual_latent/figures/`。延迟/显存只测缓存 BEV→WM，不含 QD 图像推理与文件读取；训练峰值和推理峰值要分别看，不能当成整车延迟。

Runs refuse to overwrite existing directories. Artifacts live under `outputs/world_model/visual_latent/`; curated JSON under `research/world_model/results/visual_latent/`; English figures under the output figures directory. Latency/memory measurements cover cached-BEV→WM, excluding QD image inference and disk reads; distinguish training and inference peaks.

## 实验结果 / Completed results

以下为保留集，模型/阈值均按开发集选择。A 原模型保持不变，没有替换。

Held-out results below use development-selected checkpoints and thresholds. Original A remains selected.

| Model | Current IoU | 1s | 2s | 3s | 5s | Future mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.2526 | 0.1546 | 0.1339 | 0.1405 | 0.1352 | 0.1410 |
| B_seed43 | 0.2089 | 0.1493 | 0.1260 | 0.1178 | 0.1169 | 0.1275 |
| C_seed43 | 0.1496 | 0.1106 | 0.1047 | 0.1074 | 0.0754 | 0.0995 |
| B_position_seed43 | 0.1598 | 0.1083 | 0.0878 | 0.1103 | 0.0902 | 0.0992 |
| C_position_seed43 | 0.1221 | 0.0880 | 0.0828 | 0.0824 | 0.0869 | 0.0850 |

| Model | Current P | Current R | Matched actors | Matched 1/2/3/5s IoU |
| --- | ---: | ---: | ---: | --- |
| A | 0.3511 | 0.8049 | 33 | 0.3253 / 0.2479 / 0.2825 / 0.2582 |
| B_seed43 | 0.1667 | 0.3171 | 13 | 0.2602 / 0.1798 / 0.1879 / 0.2215 |
| C_seed43 | 0.1311 | 0.1951 | 8 | 0.3185 / 0.2549 / 0.2059 / 0.2293 |
| B_position_seed43 | 0.1316 | 0.2439 | 10 | 0.2148 / 0.1396 / 0.1170 / 0.0806 |
| C_position_seed43 | 0.1346 | 0.1707 | 7 | 0.1663 / 0.1203 / 0.1158 / 0.1346 |

Matched 对象集合因模型而异，不能把这一列视为完全配对的架构排名。空间 teacher 轮三模型共同匹配交集仅1个对象，已记录但不足以推断整体运动能力。全部未来时刻的 P/R 在 JSON 中。

Matched subsets differ across models. The spatial-teacher common intersection has only one actor, insufficient for general conclusions. JSON includes P/R at every horizon.

| Model | Cached-WM latency (ms) | Peak allocated GiB |
| --- | ---: | ---: |
| A | 6.304 | 0.086 |
| B_seed43 | 3.124 | 0.250 |
| C_seed43 | 3.129 | 0.250 |
| B_position_seed43 | 3.128 | 0.250 |
| C_position_seed43 | 3.130 | 0.250 |

单窗口10次预热、30次计时，不含 QD 图像 Encoder 和磁盘；A 输入100²、B/C输入200²。新模型较快不代表预测较好。

Benchmark: one window, 10 warmups/30 timed forwards, excluding image encoder and disk I/O. A uses100², B/C200². Faster execution is not better predictive accuracy.

第一轮 B/C 虽无全局常量塌缩（有效秩约44/30、通道标准差约0.62/0.60），却存在严重的时间近恒定：未来时序标准差0.013/0.008，teacher约0.50/0.43。因此“有方差”不能证明模型学会运动。第二轮只给 teacher ROI 加固定多尺度2D位置编码（用于标签，不输入 predictor），同样各训练3000步；未改善，也未消除时间近恒定。两轮结果完整保留，不能只呈现较好的一个。

The initial models are not globally constant (rank about44/30, channel std about.62/.60) but are almost invariant across future times (temporal std .013/.008 versus teacher .50/.43). A second paired run added fixed multiscale 2D teacher-position tags, used only in supervision. Another3000 updates per mode did not improve results or remove temporal invariance. Both rounds are retained.

本轮判断：尚无证据支持“去掉 Geometry AE 就会更好”；当前对象提取更弱、未来 token 时间近恒定，才是新路线已确认的直接失败表现。B 的线性特征 AE 在第一轮高于 C，但两者都没超过 A，不能据此断言所有视觉 AE 都优于无 AE。640 个相邻窗口仍只有64个独立训练场景，不能证明数据已足够。

There is no evidence that removing Geometry AE alone improves quality. Weak current extraction and almost time-invariant future tokens are the directly observed failures. The linear feature AE beats this no-AE projection in round1, but neither beats A; no universal AE ranking follows.640 overlapping windows still contain only64 independent training scenes.

下一步应优先把当前对象 token 的定位/覆盖训练好（可复用 QD 原有对象查询特征作为初始化，但不把解码框或速度输入 WM），再验证预测器能否拟合真实运动子集。不要把当前低分解释成纯 latent 路线的理论上限，也不要继续只加 latent loss 权重。本轮在有限实验预算后停止，没有自动启用弱模型。

Next prioritize current-object localization/coverage, potentially initializing with QD object-query features without feeding decoded geometry into WM; then test motion fitting. These results do not establish a theoretical limit of latent prediction. No weak checkpoint is automatically deployed.

修正 teacher 复现 / Spatial-teacher follow-up:

```bash
CUDA_VISIBLE_DEVICES=0 research/perception/run.sh qwen_drive_world_model.visual_latent.train --mode B --steps 3000 --spatial-teacher --run-name B_position_seed43
CUDA_VISIBLE_DEVICES=1 research/perception/run.sh qwen_drive_world_model.visual_latent.train --mode C --steps 3000 --spatial-teacher --run-name C_position_seed43
research/perception/run.sh qwen_drive_world_model.visual_latent.report --suffix _position_seed43 --tag spatial_teacher
CUDA_VISIBLE_DEVICES=0 research/perception/run.sh qwen_drive_world_model.visual_latent.benchmark
CUDA_VISIBLE_DEVICES=1 research/perception/run.sh qwen_drive_world_model.visual_latent.verify
```

25 项单元测试通过。四个检查点重新载入，分别复现全部8个保留窗口；最大框数值差异1.82e−5，在明确的 FP32 GPU atol/rtol=1e−4 容差内。基线 Motion 权重不变。

25 unit tests pass. All four checkpoints reproduce all8 held-out windows after reload; maximum box-value difference1.82e−5 is within declared FP32 GPU atol/rtol1e−4. Original Motion weights are unchanged.

结果入口 / Results: `research/world_model/results/visual_latent/final_summary.json`; `benchmark.json`; `verification.json`. 英文图 / English figures: `outputs/world_model/visual_latent/figures/comparison_01.png` through05, and the separate `figures/spatial_teacher/` follow-up. All training processes have finished.
