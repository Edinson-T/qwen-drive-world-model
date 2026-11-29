# QD perception adaptation / QD 感知适配

## 当前范围 / Current scope

**已经实现并运行：Waymo Perception 五相机检测头小规模微调。不是 WM 训练，也不是 E2E/RFS 微调。**

**Implemented and executed: a small five-camera detection-head adaptation on Waymo Perception. This is neither WM training nor E2E/RFS fine-tuning.**

入口 / Entrypoints:

| File | 中文 | English |
| --- | --- | --- |
| `src/qwen_drive_perception_finetune/data.py` | 原始数据解析、五相机打包、去畸变、可见性 | Raw parsing, five-camera packing, rectification, visibility |
| `src/qwen_drive_perception_finetune/export.py` | 冻结 QD，缓存检测解码器最后一层的查询 | Frozen QD final detection decoder query export |
| `src/qwen_drive_perception_finetune/train.py` | 微调最后一层分类与框回归分支、八相机回放 | Last classification/regression branch tuning and eight-camera replay |
| `src/qwen_drive_perception_finetune/integration.py` | 按实际相机数量路由，八相机保留原分支 | Camera-count routing with original eight-camera branches |
| `src/qwen_drive_perception_finetune/verify.py` | 真实 QD 前向验证、英文对照图 | Live QD verification and English comparison figures |
| `run.sh` | 环境与模块运行入口 | Environment and module launcher |

## 数据与预处理 / Data and preprocessing

- 真实来源：`.waymo_readonly/waymo_perception_v1_4_2`。递归寻找完整 `.tfrecord`，按文件名去重；不读取未完成的 `.gstmp`。
- 训练 16 场景 × 4 帧 = 64 帧；开发 4 场景 × 4 帧 = 16 帧；保留 8 场景 × 4 帧 = 32 帧。训练/开发来自官方 training；保留来自官方 validation。场景互斥，每场景取索引 0、20、40、60。
- 相机按 FRONT、FRONT_RIGHT、SIDE_RIGHT、SIDE_LEFT、FRONT_LEFT 排列，不伪造后方三路。
- 根据每帧标定，使用 OpenCV 去除径向/切向畸变，并同步更新缩放后的 K，输出 896×512 图像。Waymo 相机 x 前/y 左/z 上转换为光学 x 右/y 下/z 前；外参使用 camera→vehicle，输入投影使用反变换。
- `dataset_type='nuplan'` 仅选择原 QD 的栅格/解码配置；`source_dataset` 明确为 Waymo Perception，不表示样本来自 nuPlan。
- 目标来自官方 `Frame.laser_labels`：车辆→QD 0，行人→QD 4，骑行者→QD 2。交通标志不强行映射到施工标志。框为 vehicle 坐标下的重心 `[x,y,z,dx,dy,h,yaw]`，不是解码后底面中心。
- 本轮使用帧统一时间的 laser box，不使用每个对象的 `camera_synced_box`；没有实现完整滚动快门/自车运动时间补偿。这是几何对齐的剩余误差来源。

- Source: actual local Waymo Perception v1.4.2 TFRecords. Recursively find complete records, deduplicate shard filenames, and exclude incomplete `.gstmp` downloads.
- Split: 64 training frames / 16 development frames / 32 held-out frames from 16 / 4 / 8 disjoint scenes; frame indices 0,20,40,60. Training and development use official training; holdout uses official validation.
- Camera order: FRONT, FRONT_RIGHT, SIDE_RIGHT, SIDE_LEFT, FRONT_LEFT. No fabricated rear-camera inputs.
- Rectify radial/tangential distortion, update resized intrinsics, and produce 896×512 images. Convert Waymo camera axes to optical axes; invert camera-to-vehicle extrinsics for projection.
- The `nuplan` metadata value selects the released QD grid/decoder convention only. Dataset provenance remains Waymo Perception.
- Supervision: vehicle/pedestrian/cyclist laser labels mapped to QD classes 0/4/2. Ignore signs rather than mapping them to construction-zone signs. Boxes use vehicle coordinates and gravity centers; dx is Waymo length along heading, dy is Waymo width.
- Use common-frame-time laser boxes, not per-object camera-synchronized boxes. Full rolling-shutter and ego-motion timing compensation is not implemented.

标定字段与坐标定义来自 [official dataset.proto](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/dataset.proto)；框与相机可见性字段来自 [official label.proto](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/label.proto)。
Calibration and label conventions follow these official schemas.

## Visibility Mask / 可见性掩码

正样本必须同时满足：标签有主要可见相机、该相机位于五路输入中、框内有 LiDAR 点、框中心位于有效的去畸变相机视锥内、类别与训练范围有效。不可见/不支持类别的框被忽略。

分类负样本只来自原始预测中心位于有效视锥内的查询；在被忽略 GT 框附近的查询也屏蔽，避免把不可见对象当背景。正匹配查询保留监督。回归只监督匹配的可见对象。

这不是完整的逐体素遮挡/自由空间真值：视锥掩码只证明投影支持，不能证明每条射线没有遮挡。标签可见性补充了对象层面的遮挡信息。**当前没有训练地图/Occ，所以不会把未知区域当作空闲空间监督。**

A positive requires valid most-visible-camera metadata, that camera among the five inputs, positive LiDAR point count, a center in a valid rectified frustum, and a supported class/range. Other GT boxes are ignored.

Negative classification queries must lie inside valid camera frusta. Queries near ignored GT boxes are excluded from background supervision. Regression uses matched visible objects only.

This is not dense voxel visibility or free-space ground truth. Frustum support alone does not resolve occlusion; label visibility adds object-level evidence. Map and occupancy are frozen, with no fabricated empty-space supervision.

## 训练与 Loss / Training and losses

冻结 VLM、几何/深度模块、BEV 主干、检测解码器前面的层、Map/Occ；只训练**检测解码器最后一层的分类分支和框回归分支**。先缓存冻结查询，再训练这两条原模型分支的副本；不是额外训练一个 MLP 代替 QD。

Freeze the VLM, geometry/depth components, shared BEV trunk, earlier decoder layers, and map/occupancy heads. Train copies of the released **last detection classification and regression branches** on cached frozen queries.

\[
L = L_{\mathrm{focal}} + 5L_{\mathrm{box}} + 10L_{\mathrm{8cam\ replay}}.
\]

- Hungarian 匹配：可见查询与可见 GT，使用几何 L1 距离与分类概率；分类 Focal Loss，α=0.25、γ=2，仅监督车辆/行人/骑行者。
- 框 Smooth L1：`[x,y,log(dx),log(dy),z,log(h),sin(yaw),cos(yaw)]`，尺度 `[10,10,1,1,3,1,1,1]`。速度未使用 GT 监督，避免未经验证地混用 world/ego 速度坐标。
- 八相机回放：16 个训练、8 个开发、8 个保留 E2E 场景的当前帧，**原始 QD 预测作为教师**；分类 Bernoulli KL 等价项 + 置信度加权框 Smooth L1。不是八相机真实精度标签。
- AdamW，学习率 1e-5，梯度裁剪 1，seed 43，1000 步；每步一个五相机训练帧和一个八相机回放帧。约相当于五相机 15.6 次数据遍历，但采用有放回采样，不是严格顺序 epoch。
- 每 50 步用开发集选择。保留集不参与梯度或最佳步数选择；本轮比较过回放门控与五相机路由两种选择策略，因此不应把此保留集继续当作完全未见的最终论文测试集。

- Hungarian assignment uses visible queries/GT, geometry L1 and classification probability; focal classification uses α=.25, γ=2 for the three supported classes.
- Box Smooth L1 supervises center, log dimensions, and sine/cosine yaw with the scales above. No direct GT velocity loss is used.
- Eight-camera replay uses the original QD as a teacher on 16/8/8 train/development/held-out E2E scenes. It is consistency supervision, not labeled accuracy evaluation.
- AdamW, LR 1e-5, gradient norm clipping at 1, seed 43, 1000 updates; one five-camera and one replay frame per update. Approximately 15.6 training-frame passes with replacement.
- Select every 50 steps using development data. Holdout is not used for gradients or checkpoint selection. Two selection policies have been examined, so reserve a fresh final test set for paper claims.

## 八相机保护 / Eight-camera protection

**当前启用策略：五相机使用微调分支；八相机使用原始分支。** 不覆盖发布的 QD 权重，不修改规划器。五相机的地图与 Occ 也不变。

八相机回放只能限制输出漂移，不能保证真实精度/RFS不下降。因此，不自动把五相机训练的分支共享到八相机。想让最终八相机 E2E 获益，仍须进一步验证共享适配或蒸馏，并进行独立八相机任务/RFS评估。本轮不能宣称已经提升八相机感知或 RFS。

**Deployment policy: adapted branches for five cameras; original branches for eight cameras.** Released weights and the planner are untouched. Five-camera map/occupancy outputs remain unchanged too.

Replay consistency alone cannot guarantee accuracy or RFS retention. Shared deployment on eight cameras remains experimental. Transferring gains to the final eight-camera E2E system requires further shared adaptation/distillation and independent downstream evaluation.

## 复现 / Reproduce

From the repository root / 在仓库根目录运行:

```bash
research/perception/run.sh data
CUDA_VISIBLE_DEVICES=0 research/perception/run.sh export --worker 0 --workers 2
CUDA_VISIBLE_DEVICES=1 research/perception/run.sh export --worker 1 --workers 2
# Wait for BOTH export workers to complete before training.
# 两个导出进程都完成后再训练。
CUDA_VISIBLE_DEVICES=0 research/perception/run.sh train --steps 1000
CUDA_VISIBLE_DEVICES=0 research/perception/run.sh verify
```

导出命令可在两个终端并行执行，已经存在的查询缓存会跳过。训练没有自动恢复，重复运行会重新初始化本轮训练。
Run export workers concurrently in two terminals; existing query caches are skipped. Training restarts from the original branches rather than resuming automatically.

Opt-in inference integration / 显式启用推理适配:

```python
from qwen_drive_perception_finetune.integration import attach_five_camera_branches

# First load the ORIGINAL released QD perception checkpoint and attach the VLM.
# 先加载原始 QD 感知权重并连接 VLM。
attach_five_camera_branches(
    perception,
    "outputs/perception_finetune/data_scale_64/steps4000/best.pt",
)
# perception.infer(...) routes using the actual number of camera features.
# 根据实际输入相机数量路由，不根据文件名猜测。
```

新增源代码通过 `run.sh` 的 PYTHONPATH 加载。训练产物统一在 `outputs/perception_finetune/`，被 Git 忽略。
The launcher sets PYTHONPATH for the research package. Generated artifacts live under the Git-ignored `outputs/perception_finetune/`.

## 评测限制 / Evaluation limits

快速指标：固定置信度阈值 0.3，同类别预测与 GT 做 Hungarian 中心匹配，中心距离小于 2m 算命中。它不检查朝向/尺寸 IoU，**不是官方 mAP、不是 WM occupancy IoU、不是 RFS**。

缓存训练的 FP32 分支残差与 BF16 原模型整合会有数值差异。`live_metrics.json` 使用真正 QD 前向的分类/框输出，优先于缓存训练结果。当前只检查两个真实八相机样本的逐项一致性，结构上也明确绕过微调分支；这不是八相机精度提升的证据。

The diagnostic uses class-matched Hungarian center distance below 2m at score .3. It does not validate box size/yaw IoU and is not official mAP, WM occupancy IoU, or RFS.

FP32 cached branch residuals can differ numerically from the live BF16 integration. Prefer `live_metrics.json`, measured from actual QD forward outputs. Two real eight-camera examples are checked for exact output equality in addition to structural branch bypass; this is not evidence of improved eight-camera accuracy.

## 第一轮结果 / First-run results

最终采用第 1000 步，268,561 个可训练参数。下表来自接回完整 QD 后的实际前向，不是缓存近似结果。
The selected checkpoint is step 1000 with 268,561 trainable parameters. These are live integrated QD results, not cached approximations.

| Split / 划分 | Original F1@2m | Fine-tuned F1@2m | Original precision | Fine-tuned precision | Original recall | Fine-tuned recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development / 开发 (16 frames) | 0.1237 | 0.1830 | 0.1607 | 0.2263 | 0.1006 | 0.1536 |
| Holdout / 保留 (32 frames) | 0.1398 | 0.2098 | 0.1812 | 0.2586 | 0.1137 | 0.1765 |

实际验证：48 个五相机帧的 Map/Occ 输出不变；两个真实八相机样本的 boxes/scores/labels/map/occ 均逐项完全一致。6 项测试通过，包括投影方向、有效视域、忽略不可见查询的梯度、原始八相机路由、零更新恒等性以及 Waymo→QD 框尺寸方向。
Live checks: map/occupancy outputs are unchanged on 48 five-camera frames. Boxes, scores, classes, map and occupancy are exactly equal to the original model on two eight-camera examples. Six tests pass, covering projection/visibility, masked gradients, original eight-camera routing, zero-update identity and box-dimension axes.

有改善，但绝对检测水平仍低。尚未扩大数据、训练整个 BEV 主干或测官方 mAP/RFS。不要把这轮称为感知训练已经完成或八相机 E2E 已提升。
There is improvement, but absolute detection quality remains low. Larger-scale training, shared BEV adaptation and official mAP/RFS evaluation remain outstanding. This run does not establish completed perception training or improved eight-camera E2E performance.

产物 / Artifacts:

- 权重 / Checkpoint: `outputs/perception_finetune/run_lr1e-05_replay10_protected-five/best.pt`
- 入口指针 / Selected checkpoint metadata: `outputs/perception_finetune/selected_checkpoint.json`
- 真实前向指标 / Live metrics: `outputs/perception_finetune/live_metrics.json`
- 标定核对 / Calibration audit: `outputs/perception_finetune/calibration_audit.json`
- 回归检查 / Regression checks: `outputs/perception_finetune/live_verification.json`
- 英文输入与预测/GT图 / English input and prediction/GT figures: `outputs/perception_finetune/figures/` (4 scenes)

下一阶段应先扩大五相机数据并以框 IoU/AP 验证几何质量，再研究共享分支向八相机迁移；保留原始八相机和规划器作为回退，使用独立 E2E/RFS 对照决定是否启用共享适配。
Next, expand five-camera data and validate box geometry with IoU/AP, then study shared transfer to eight cameras. Keep original eight-camera perception and the planner as fallbacks, and require independent E2E/RFS evidence before enabling shared adaptation.

<!-- data-scale-results -->

## 数据量与训练步数对照 / Data size and update-budget comparison

保持初始化、模型、Loss、学习率、seed 43、八相机回放，以及开发/保留场景不变。扩大数据时完整保留旧训练场景，只加入 48 个新训练场景；不移动原开发场景。新增数据共 6221 个可见标注框（训练范围筛选前）。
Initialization, model, loss, learning rate, seed 43, eight-camera replay, and development/holdout scenes are fixed. Add 48 new training scenes without moving development scenes into training. The expanded training set has 6221 visible annotated boxes before detection-range filtering.

| Training scenes / 训练场景 | Frames / 帧 | Update budget / 步数预算 | Selected update / 选中步数 | Cached development F1 | Cached holdout F1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 64 | 1000 | 1000 | 0.1903 | 0.2150 |
| 64 | 256 | 1000 | 1000 | 0.1868 | 0.2201 |
| 16 | 64 | 4000 | 4000 | 0.2757 | 0.2768 |
| 64 | 256 | 4000 | 3750 | 0.2823 | 0.3017 |

增加数据但只训练 1000 步没有明确开发集改善。原小数据增加训练步数也能明显提高指标，因此不能把此前低分都归因于数据少。4000 步预算下扩大数据的开发集改善较小，保留集也有提高；当前只支持“训练预算不足是明显因素，更多场景可能进一步帮助泛化”，不支持“数据量是唯一瓶颈”。这些是单种子、小规模验证结论，尚不能宣称统计显著。
More data at 1000 updates does not clearly improve development performance. Longer training also helps the small dataset, so insufficient data alone cannot explain the earlier result. At 4000 updates, the larger dataset has a small development gain and a higher held-out score. The evidence supports insufficient training budget as a clear contributor and possible generalization benefit from more scenes, not data quantity as the sole bottleneck. These one-seed, small-evaluation-set findings do not establish statistical significance.

开发集选出的当前候选 / Development-selected candidate: `outputs/perception_finetune/data_scale_64/steps4000/best.pt`.

真实完整 QD 前向 / Live integrated QD:

| Split / 划分 | Original F1@2m | Adapted F1@2m |
| --- | ---: | ---: |
| development | 0.1237 | 0.2768 |
| holdout | 0.1398 | 0.2881 |

八相机仍使用原分支；本轮改善仅针对五相机检测，不代表八相机 E2E/RFS 已提高。保留集已经多轮使用，需要另设最终测试集。
Eight-camera inference still uses the original branches. Gains concern five-camera detection, not established eight-camera E2E/RFS improvement. Reserve a fresh final test set because this research holdout has been reused.

结果 / Results: `outputs/perception_finetune/data_scale_64/comparison.json`

英文曲线 / English plot: `outputs/perception_finetune/data_scale_64/data_scale_comparison.png` (also PDF)

复现新增场景 / Prepare the expanded split:

```bash
research/perception/run.sh data --output outputs/perception_finetune/data_scale_64 --reference-manifest outputs/perception_finetune/manifest.json --train-scenes 64
# Export with the same two-worker commands, adding --output for the new root.
# 按之前的双进程方式导出，指定新的 --output 路径。
research/perception/run.sh train --output outputs/perception_finetune/data_scale_64 --steps 1000 --run-name steps1000
research/perception/run.sh train --output outputs/perception_finetune/data_scale_64 --steps 4000 --run-name steps4000
research/perception/run.sh train --output outputs/perception_finetune --steps 4000 --run-name data_scale_16_steps4000
research/perception/run.sh report_scale
```
