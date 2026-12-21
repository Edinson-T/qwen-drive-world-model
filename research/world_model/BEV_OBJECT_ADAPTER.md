# BEV 对象 latent 适配训练 / BEV object-latent adaptation

本轮已完成两种随机种子的训练，并独立验证。新路线能超过使用同一批查询、同一筛选规则的匀速预测，但还没有达到高预测精度，也没有验证 RFS 提升。

Two seeds have completed training and independent verification. The new route beats constant-velocity extrapolation with identical queries and filtering, but high predictive accuracy and RFS improvement have not been established.

## 数据与预处理 / Dataset and preprocessing

使用 Waymo Perception 真实五相机图像、标定、实测自车位姿和激光标注框，不把 QD 未来预测当成真值。64 个训练场景、4 个开发场景、8 个独立保留场景，每场景一个历史窗口。历史输入为 t−1.5、t−1、t−0.5、t，共 304 组五相机输入，即 1520 张图像；其中训练 1280 张，开发 80 张，保留 160 张。这仍是小规模适配实验。

Real Waymo Perception five-camera images, calibrations, measured ego poses and laser-label boxes are used. QD future predictions are not ground truth. There are 64 training, 4 development and 8 held-out scenes, one window each. Four historical timestamps produce 304 five-camera sets, or 1520 images: 1280 training, 80 development and 160 held-out. This remains a small adaptation experiment.

冻结 QD 图像模型与共享 BEV 编码器，导出 256×100×100 的 BEV 特征。原生 200×200 特征通过平均池化压缩，覆盖 x/y 各 ±51.2 米。用实测历史位姿对齐四帧；平面采样采用 z=0。未来图像、未来位姿和 GT ID 不进入模型前向。未来位姿仅用于评测坐标转换。

QD and its shared BEV encoder are frozen. Native 200×200 maps are average-pooled into 256×100×100 features over ±51.2 m on each axis. Historical poses align the four maps using planar z=0 sampling. Future images, future poses and GT IDs are not forward inputs; future poses are evaluation-only coordinate transforms.

当前和历史监督使用相机可见性掩码；无激光点的当前动态标签设为忽略，而不是背景。该掩码不等于完整遮挡、自由空间真值。GT ID 仅用于训练标签配对。未来监督来自有效激光标注，评测保留全部未来对象，包括当前漏检和新出现对象。

Current/past supervision uses camera visibility masks. Current dynamic labels with zero laser points are ignored, not labeled background. These masks are not dense occlusion or free-space truth. GT IDs are training-label associations only. Future supervision uses valid laser labels; evaluation includes all valid future actors, including missed and newly appearing ones.

## 架构 / Architecture

```text
4 historical five-camera sets
  → frozen QD shared BEV encoder + pose alignment
  → all 900 pretrained object queries + trainable Transformer adapter
  → 4 historical object latents (16 dimensions per object)
  → Motion-pretrained temporal Transformer WM
  → future latents at 1 / 2 / 3 / 5 seconds
  → frozen MLP box decoder → continuous object boxes
```

对象查询初始化复用冻结的 QD 检测解码器及五相机微调头权重，仍包含内部几何参考。所有 900 个查询在预测前都保留，不先做阈值、NMS 或手工追踪。可训练 adapter 含两层 Transformer decoder、历史 BEV attention 和局部采样。因此这是绕过最终检测框筛选的路线，不是完全摆脱检测结构的路线。

Query initialization reuses a frozen QD detection decoder and five-camera head initialization, including internal geometric references. All 900 queries enter forecasting before thresholding, NMS or manual tracking. The trainable adapter has two Transformer decoder layers, historical BEV attention and local sampling. This bypasses final detection filtering; it does not eliminate detection structures entirely.

保留 Motion 预训练的 MLP AE 和时间 Transformer，未来仍在对象 latent 空间预测。不是回到旧语义栅格 WM；但 QD 输入特征本身是空间 BEV 网格。当前只预测对象 latent 与框，不预测完整体素占用或未来地图。

Motion's pretrained MLP autoencoder and temporal Transformer are retained. Future prediction remains in object-latent space. This is not the old semantic-raster WM, although the QD input features are spatial BEV grids. Outputs are object latents and boxes, not complete voxel occupancy or future maps.

## Loss 与训练阶段 / Losses and stages

训练时 Hungarian matching 只负责当前查询与真实对象的监督配对，推理不需要 GT。

Hungarian matching assigns current training labels only; inference requires no GT.

几何损失 G 为：按目标框尺寸归一化的中心 Smooth L1，加 0.25 倍对数尺寸 Smooth L1，加 0.25×(1−cos(2Δyaw))。latent 损失 Z 为 LayerNorm 后 Smooth L1。teacher 与预测解码必须使用同一个、停止梯度的预测当前框作为坐标参考；使用不同参考会使 latent 和几何监督互相矛盾，已加回归测试。

Geometry loss G combines target-size-normalized center Smooth L1, 0.25 times log-size Smooth L1 and 0.25×(1−cos(2Δyaw)). Latent loss Z is LayerNorm followed by Smooth L1. Teacher encoding and prediction decoding share the same detached predicted current-box reference. A regression test guards against conflicting coordinate references.

```text
Warm-up:
L = weighted class CE + 2 G_current + G_history + 0.5 Z_history
    + 0.1 BCE_history_validity

Joint:
L = L_warmup + G_future + 0.5 Z_future
```

类别为车辆、行人、骑行者和背景；背景 CE 权重 0.2。历史/未来损失仅在有效标签位置计算。先冻结 WM 训练 adapter 1000 次更新，再解冻 WM 训练 2000 次；AE 和原 QD 查询提取器始终冻结。batch 为两个窗口；adapter 学习率 1e−4，WM 1e−5；weight decay 1e−4，梯度裁剪 1。未来 presence readout 保持冻结。不是全 QD 联合微调。

Classes are vehicle, pedestrian, cyclist and background, with background CE weight 0.2. Historical/future losses use valid labels only. Warm-up freezes WM for 1000 adapter updates; joint training unfreezes WM for another 2000. AE and native QD query extraction stay frozen. Batch size is two windows, adapter LR 1e−4, WM LR 1e−5, weight decay 1e−4, gradient clipping 1. Future presence readout stays frozen. This is not full QD joint fine-tuning.

## 结果 / Results

检查点和阈值仅用 4 个开发场景选择；两个种子中也按开发分数选 seed44，未用保留集选模型。评测为未来自车坐标中 60×30 米区域、0.6 米网格的全部动态框占用并集 IoU。不是完整 Occ、检测 AP 或官方 RFS。

Checkpoints, thresholds and the final seed44 selection use development scores only. Evaluation is whole-population dynamic box-footprint union IoU on a 60×30 m ROI at 0.6 m resolution in future ego coordinates. It is not complete occupancy, detection AP or official RFS.

| Run | Selected step | Development mean IoU | Held-out mean IoU | Same-query CV |
| --- | ---: | ---: | ---: | ---: |
| seed43 | 1200 | 0.1882 | 0.1313 | 0.0843 |
| seed44 (selected) | 2800 | 0.1900 | 0.1410 | 0.1043 |

| Horizon | Selected WM | Same-query CV |
| --- | ---: | ---: |
| 1 s | 0.1546 | 0.1356 |
| 2 s | 0.1339 | 0.1105 |
| 3 s | 0.1405 | 0.1020 |
| 5 s | 0.1352 | 0.0689 |

这说明学习到一定运动修正，但不能声称已解决感知误差。旧 Motion 真值框输入的 1 秒约 0.8607 与这里输入、范围和评测人群不同。旧检测框适配路线历史均值约 0.14，预算和数据不同，本轮没有证明新架构稳定优于它。不能把更换输入路线当成已经解决漏检、关联和表示对齐问题。

There is evidence of learned motion correction, not a solution to perception error. The old Motion GT-input one-second score around 0.8607 uses different inputs and evaluation conditions. The historical decoded-box adaptation score around 0.14 also used a different budget and data; stable architectural superiority is unproven. Missing actors and representation alignment remain unresolved.

下一步应先扩大同场景窗口覆盖并检查当前对象覆盖、重复查询和中心误差，再决定是否解冻更多感知层；不能只根据训练 Loss 下降就宣称接入成功。当前结果不适合直接作为已验证的 RFS 排序增益。

Next, increase temporal-window coverage and measure current actor coverage, duplicate queries and center error before deciding whether to unfreeze additional perception layers. Falling training loss alone is not evidence of successful integration or downstream RFS gain.

## 文件与复现 / Files and reproduction

- Code: `src/qwen_drive_world_model/bev_object_adapter/`.
- Selected checkpoint: `outputs/world_model/bev_object_adapter/runs/active_seed44/best.pt`.
- Independent metrics: `outputs/world_model/bev_object_adapter/verified_comparison.json`.
- English figures: `outputs/world_model/bev_object_adapter/comparisons/scene_01.png` through `scene_05.png`; real historical FRONT images on top, GT then WM below, all four horizons.
- Plot: `outputs/world_model/bev_object_adapter/training_summary.png`.
- Deleted/moved file audit: `outputs/world_model/bev_object_adapter/cleanup_manifest.json`.

路径相对于仓库根目录；图中只显示 FRONT，模型使用全部五路相机。早期不同 teacher 参考或忽略规则的试验只保留诊断摘要，不作为正式对照。

Paths are repository-relative. Figures show FRONT only; the model uses all five cameras. Earlier reference/masking prototypes are retained as diagnostic summaries only, not valid final comparisons.

```bash
CUDA_VISIBLE_DEVICES=0 research/perception/run.sh qwen_drive_world_model.bev_object_adapter.train \
  --proposal-init --seed 44 --run-name reproduction_seed44 --warm-steps 1000 --joint-steps 2000
research/perception/run.sh qwen_drive_world_model.bev_object_adapter.verify
research/perception/run.sh qwen_drive_world_model.bev_object_adapter.report
```

推理用 `inference.BEVObjectWorldModel`，输入四帧共享特征和历史位姿变换；已对齐特征可显式指定 aligned。`QwenDrivePerception.infer(..., latent_only=True, latent_size=(100,100), latent_channels=None)` 跳过输出解码，原默认感知接口不变。新模型尚未替换 QD 默认推理链路。

Inference uses `inference.BEVObjectWorldModel` with four shared feature maps and historical pose transforms, or explicitly aligned features. The latent-only QD API skips output decoding; default perception remains available. This model has not replaced QD's default inference path.

## 后续置信度对照（已完成）/ Confidence follow-up (completed)

开发集当前对象的类别无关一对一中心匹配显示：900 个查询全部保留时，2 米召回率为 51/55=92.7%；按当前类别置信度 0.5 筛选后为 22/55=40.0%。这是当前对象的诊断，不是未来 IoU，也没有使用保留集调参。全部查询的精度只有 1.4%，因此不能直接全部当作有效障碍物。

On development scenes, class-agnostic one-to-one current-center matching gives 51/55=92.7% recall within 2 m with all queries, versus 22/55=40.0% at current class confidence 0.5. This is a current-object diagnosis, not future IoU, and does not tune on holdout. All-query precision is only 1.4%, so keeping everything is not a deployment solution.

从同一 active_seed44 检查点启动两组续训；同一随机种子、数据、batch、2000 次更新和学习率（adapter 3e−5、WM 3e−6），仅改变分类 CE 的归一化：原方案按有效查询权重平均，对照方案加权求和后除以匹配对象数。AE/QD 保持冻结，WM 从续训开始可训练。此更改增加分类相对几何损失的强度，不意味着已经证明置信度是唯一瓶颈。

Two continuation runs start from the same active_seed44 checkpoint, with identical seed, data, batch, 2000 updates and learning rates (adapter 3e−5, WM 3e−6). The only difference is CE normalization: weighted mean over valid queries versus weighted sum divided by matched-object count. AE/QD stay frozen and WM is trainable from the start. This increases classification strength relative to geometry; it does not prove confidence is the sole bottleneck.

Runs: `confidence_control_seed44`, `confidence_objects_seed44`. Both continuation runs completed 2000 updates. Neither improves development scores, so active_seed44 remains selected.

| Continuation | Development best | Held-out mean IoU |
| --- | ---: | ---: |
| Original normalization | 0.1679 | 0.1339 |
| Object-count normalization | 0.1713 | 0.1346 |
| Previous selected model | 0.1900 | 0.1410 |

两组均未超过原模型，保留 active_seed44，不提升新模型为默认。此单种子试验不支持单靠加强分类 Loss 解决问题，也不能由此推断数据规模无关。

Neither run beats the original model. Retain active_seed44; do not promote the new checkpoints. This one-seed result does not support fixing the pipeline merely by strengthening CE, and does not rule out data scale as a factor.

Compact results: `research/world_model/results/bev_object_adapter/confidence_followup.json`.
