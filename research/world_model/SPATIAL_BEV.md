# Spatial BEV world model / 空间 BEV 世界模型

## Data and model / 数据与模型

使用 Waymo Perception 的五相机序列，复用冻结 QD 导出的原生 200×200×256 BEV。历史为 −1.5、−1、−0.5、0 秒，未来监督为 1、2、3、5 秒。实际时间戳偏差须小于 61 ms。历史和未来目标通过实测位姿对齐到当前自车坐标系。越界像素不参与 latent 损失。未来图像和未来位姿只用于生成标签和监督或评估读出，不进入 WM。

The input cache contains native 200×200×256 BEV features from frozen QD on five-camera Waymo Perception sequences. History timestamps target −1.5, −1, −0.5 and 0 s, and future targets are at 1, 2, 3 and 5 s, with a 61 ms tolerance. Measured poses align history and targets to the current ego frame. The latent objective excludes out-of-grid pixels. Future images and poses are used to construct targets and to read out predictions for supervision and evaluation.

可学习 4×4 patch 投影产生 50×50×128 token。两层分解注意力分别沿时间、横向和纵向计算。预测头恢复原生空间形状，并将预测变化量加到当前 BEV。最后的投影零初始化，因此第 0 步精确等于同输入 Persistence。WM 只处理空间 latent，QD 检测头内部查询仅用于监督和指标计算。

A learned 4×4 patch projection produces 50×50×128 tokens. Two blocks factor attention along time and the two spatial axes. A trainable projection restores the native grid and predicts a residual relative to the current BEV. Its zero initialization makes step zero exactly equal to same-input persistence. The WM operates on spatial latents. The frozen QD detector uses its internal queries only for supervision and evaluation.

## Supervision and metrics / 监督与指标

训练损失为四时刻等权的有效区域 latent Smooth L1，加上 0.05 倍的冻结 QD 检测头监督损失。后者沿用已有 Waymo Perception 的可见性掩码、匹配、分类与框回归代码，每次更新轮换一个预测时刻，并在该时刻的原生自车坐标读出。权重和特征提取器保持冻结。推理 CUDA kernel 无 backward，因此带梯度的检测头读出使用原有 PyTorch 参考实现，普通推理仍用原 kernel。

The objective is the equally weighted valid-pixel latent Smooth L1 over four horizons plus 0.05 times the frozen detector loss. It reuses the existing Waymo Perception visibility, matching, classification and box regression code, with one rotating horizon decoded at each update in its native ego frame. The detector weights and QD feature extractor remain frozen. Gradient-enabled deformable attention uses the existing PyTorch reference because the inference kernel has no backward implementation.

占用指标是 60×30 m 区域的二维框投影并集 IoU。当前缓存提供真实 Perception 框，但未缓存 QD 占用分支另需的 UVTR 体积特征，也未提供稠密体素真值。动态与静态中心误差分别以 GT 净位移速度 >1 m/s 和 <0.25 m/s 分组。用同类、5 m 门限逐时刻匹配，同时报告召回率。没有预测对象 ID，因此中心误差按时刻计算。

Occupancy is the IoU of 2D box-footprint unions in the 60×30 m evaluation region. The cache contains real Perception boxes. Dense voxel labels and the additional UVTR volume input to the native occupancy decoder are unavailable in this cache. Dynamic and static groups use GT net displacement speeds above 1 m/s and below 0.25 m/s. Each horizon reports same-class matched center error and recall under a 5 m matching gate. The WM produces no predicted track IDs.

```bash
research/perception/run.sh qwen_drive_world_model.train_spatial_bev \
  --output outputs/world_model/spatial_bev_perception_pilot_repro
```

首轮 64 个训练场景各取一个窗口，跑 480 步。使用 24 个独立开发场景按平均框占用 IoU 选 checkpoint，再评估 8 个独立测试场景。扩展训练从首轮最佳权重继续。每个原训练场景均匀取四个窗口，合计 256 个窗口，新增 640 步。扩展阶段只查看开发集，两个阶段的场景划分一致。

The pilot used one window from each of 64 training scenes and ran 480 updates. Mean footprint IoU on 24 development scenes selected a checkpoint, followed by evaluation on eight independent test scenes. The expansion starts from the selected pilot weights, samples four evenly spaced windows from each of the original training scenes, and adds 640 updates on 256 windows. Only the development split is evaluated during expansion.

```bash
research/perception/run.sh qwen_drive_world_model.train_spatial_bev \
  --windows-per-scene 4 --steps 640 --eval-every 160 --skip-test \
  --init outputs/world_model/spatial_bev_perception_pilot/best.pt \
  --output outputs/world_model/spatial_bev_perception_expand_repro
```

| Split and method | 1 s | 2 s | 3 s | 5 s | Mean footprint IoU |
|---|---:|---:|---:|---:|---:|
| Dev, wm | 0.1543 | 0.1606 | 0.1628 | 0.1463 | 0.1560 |
| Dev, persistence | 0.1508 | 0.1579 | 0.1525 | 0.1479 | 0.1523 |
| Test, wm | 0.1724 | 0.1289 | 0.1550 | 0.1178 | 0.1435 |
| Test, persistence | 0.1592 | 0.1150 | 0.1400 | 0.1125 | 0.1317 |
| Test, future_qd | 0.2377 | 0.2070 | 0.2068 | 0.2163 | 0.2169 |
| Expanded dev, final step, wm | 0.1582 | 0.1534 | 0.1606 | 0.1399 | 0.1530 |
| Expanded dev, final step, persistence | 0.1508 | 0.1579 | 0.1525 | 0.1479 | 0.1523 |
| Dev, prior joint object WM | 0.1924 | 0.2032 | 0.2010 | 0.1876 | 0.1960 |
| Dev, legacy Motion adapter | 0.1824 | 0.1935 | 0.1994 | 0.1900 | 0.1913 |

两条旧方案使用同一组开发场景和同类框占用指标，读出及 Presence 筛选方式不同。扩展阶段最佳权重仍是起点（首轮第 480 步）。首轮与扩展阶段峰值 GPU allocated 显存分别为 1.86 和 1.86 GiB。首轮 WM 单窗口生成四时刻 native latent 用时 5.33 ms，为 GPU 热启动均值，计时范围仅为 WM 前向。

The prior object models use the same development scenes and footprint metric, with different readout and presence filtering. Expansion selects its starting weights, the pilot step-480 checkpoint. Peak allocated GPU memory is 1.86 GiB for the pilot and 1.86 GiB for expansion. The pilot WM generates four native latent maps in 5.33 ms per window, measured over warm GPU forwards. The timing covers the WM forward alone.

## 全缓存批训练 / Full cache batch training

重新枚举训练缓存中的每个场景和锚点时间戳。每个窗口要求八个不同帧都在 61 ms 容差内。验证了 FP16 BEV 的尺寸和有限值，检查了框标签、相机辅助监督字段以及刚体位姿。每个窗口独立计算相对于当前帧的坐标变换。最终得到 64 个训练场景、640 个窗口和 1,495 个独立帧，每个 epoch 读取 5,120 个帧引用。沿用首轮清单中的 24 个 expanded_dev 窗口。

Enumeration uses each cached training scene and anchor timestamp. All eight slots must resolve to distinct frames within 61 ms. The audit checks FP16 BEV dimensions and finite values, box labels, fields needed by camera supervision, and rigid poses. Each window computes its own transforms relative to its anchor. The final dataset contains 640 windows and 1,495 unique frames from 64 scenes, with 5,120 frame references per epoch. Validation reuses the exact 24 expanded_dev windows from the pilot.

每个 epoch 打乱全部窗口并完整遍历。冻结 QD 检测头逐样本计算几何梯度，按 batch 平均后经坐标变换传给 WM。每步轮换一个未来时刻。保留 latent Smooth L1 加 0.05 倍几何损失、学习率 2e-4 和梯度裁剪 1。对象 Precision 与 Recall 使用原评估的类别和 5 米匹配门限。

Each epoch shuffles and visits every window. The frozen QD detector computes geometry gradients per sample. The batch mean gradient passes through the coordinate warp into the WM. The supervised forecast horizon rotates at each update. The objective remains latent Smooth L1 plus 0.05 times geometry loss, with learning rate 2e-4 and clipping at norm 1. Object precision and recall use the existing class-aware matching and 5 m gate.

```bash
research/perception/run.sh qwen_drive_world_model.spatial_bev_expand \
  --output outputs/world_model/spatial_bev_fullcache_repro
```

| Batch | Windows/s | Peak allocated GiB |
|---:|---:|---:|
| 4 | 13.86 | 5.73 |
| 8 | 13.47 | 11.40 |
| 16 | 13.66 | 22.74 |

使用 batch 4 完成 10 个完整 epoch，共 1,600 个 optimizer steps，训练及每轮验证耗时 8.05 分钟。开发集最佳为 epoch 0。是否从 10 扩展到 20 个 epoch 取决于 epoch 8–10 有无开发集 IoU 新高。

Batch 4 completed 10 full epochs and 1,600 optimizer steps in 8.05 minutes including validation. Epoch 0 was selected by development IoU. The run extends from 10 to 20 epochs only if epoch 8–10 sets a new development IoU best.

| Development | IoU 1 s | 2 s | 3 s | 5 s | Mean IoU | Mean latent loss | Mean precision | Mean recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Persistence | 0.1508 | 0.1579 | 0.1525 | 0.1479 | 0.1523 | 0.1729 | 0.6964 | 0.4386 |
| Starting checkpoint | 0.1543 | 0.1606 | 0.1628 | 0.1463 | 0.1560 | 0.1374 | 0.7110 | 0.4253 |
| Best subsequent epoch | 0.1684 | 0.1653 | 0.1475 | 0.1310 | 0.1531 | 0.1164 | 0.7390 | 0.3672 |
| Final epoch | 0.1675 | 0.1529 | 0.1342 | 0.1144 | 0.1422 | 0.1140 | 0.7212 | 0.3446 |
