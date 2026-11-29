# Qwen-Drive + Waymo LiDAR 特权监督项目笔记

> 项目一句话：在 Qwen-Drive（Qwen3.5-4B VLM + 1.1B flow-matching Planning Expert + BEV 感知头）上，用 Waymo 的 LiDAR 做训练期特权监督，提升视觉规划；目标是 Waymo vision-based E2E 榜单，推理只能输入相机。

## 一、约束（这些决定了所有方案）

| 约束 | 内容 |
| --- | --- |
| 推理 | 只能用相机；LiDAR 只做训练标签 |
| 训练数据 | 只用 Waymo（Perception 有传感器；Motion 没有图像/LiDAR） |
| 显存 | 合计 64GB，实际是 2×32GB，单卡约 32GB |
| 磁盘 | 1.8T，已用约 1.7T，剩约 100GB（10/19 状态） |
| 代码 | 仓库是纯推理，没有训练循环、loss、dataloader |

## 二、你问过的核心技术问题与结论

### 1. 本地代码是训练还是推理？

纯推理。`pyproject.toml` 写明 `"Inference code"`；无 optimizer/backward；感知包标注 inference-only。有完整网络结构、权重、预处理、评测，但训练要自己写。

### 2. 感知头为什么能从 2D 出 BEV？

两条路：

- `F^v`（ViT pre-merge，1024 维）：DepthNet 预测 118 个深度 bin → UVTR 反投影成 3D 体素 `[256,16,200,200]` → 占据 + BEV query 初始化
- `F^m`（LLM 后 image token，2560 维）：4 级 FPN → BEVFormer 跨注意力 → BEV 特征 `[200,200,256]`
- 融合：`bev_queries = embedding + uvtr_bev_feat`
- 三个头：检测（900 queries，top-300）、占据（200×200×16，10 类）、地图（60×30m，0.15m，6 类）

> `F^v` = 细节，`F^m` = 理解。

### 3. Planning 的输入

3 视角 × 4 帧图像 + 文本 prompt（含历史轨迹、nav command）+ history `[16,3]` + 速度/加速度 `[16,2]`×2 + ego_status `[8]` + nav_command `[3]`。

- nav_command = 直/左/右，没有 stop；driving_command 第 4 类是 unknown。
- 原因是它是路线级指令，不是低层动作；Waymo EgoIntent 也只有直/左/右。

### 4. Planning Expert 是 anchor-based 吗？

不是。纯 flow matching，从高斯噪声积分 10 步，`num_samples` 只是不同噪声种子。没有 anchor、没有 refinement。这一点你纠正过我，我后来已更正。

### 5. 技术报告怎么加 3D 监督？

`L_perc = L_det + L_occ + L_map`，标签是统一后的 3D 框/占据/栅格地图。深度网络明确是 “without depth supervision”——报告没有用 LiDAR 做深度监督。Stage 2 联合训 VLM，梯度经 `F^m` 回传。

报告 Table 8：加 3D 监督 RFS 7.91 → 7.96（+0.05），VQA 还掉约 1 分。报告自己说 “不能证明是 3D 监督带来的”。

### 6. 三篇论文

| 论文 | 核心 | 对你 |
| --- | --- | --- |
| VLGA | 几何作为 MoT 第 4 个专家；LiDAR pointmap 监督；decoder 训练后丢弃 | 方案 A/B 的原型 |
| DVGT-2 | 1.8B streaming 驾驶几何模型；MoGe-2 伪深度；48? 不，24 block | 几何主干，但太重 |
| GeoWAM | 预测未来几何当状态；inverse dynamics + stop-gradient；数据 scaling | 未来状态 + 递推的思想 |
| WoTE | 先出 N 条轨迹 → BEV world model 逐条想象 → reward 选 | 在线轨迹评估的框架 |

### 7. 磁盘/数据

- E2E：1.53T = training 877G + test 433G + val 226G
- Motion 没有 LiDAR/图像，不能单独训 VLM；只有 Perception 有传感器
- 后来实际下载了 20 个 Perception segment（19GB）
- E2E 的 scene_token 与 Perception segment 的映射未验证；我早前说 “形式上可 join” 过于乐观，后来已收回
- 不需要 join：几何头用 Perception 自己的场景训，planner 用 E2E/Perception 训，两阶段解耦

### 8. 延迟

论文表里 Qwen-Drive 1181ms，Alpamayo 940ms，LTFv6 23ms。但 WOD-E2E 是 open-loop，延迟不计分；如果做闭环才需要优化。便宜的优化：direct 模式、减少 Euler 步数、减少采样数。

### 9. 开源几何模型（联网查过）

| 项目 | License | 规模 | 适合 |
| --- | --- | --- | --- |
| DVGT | Apache-2.0 | 1.7B/1.8B | 驾驶专用、官方训练代码 |
| MoGe | MIT | ViT-L | 米制 pointmap，60ms，最适合当老师 |
| Metric3D v2 | BSD-2 | ViT-S/B/L | 轻量、可微调 |
| Depth Anything V2 | Apache-2.0 | ViT-S/B/L | 最轻，只有深度 |
| UniDepth | CC-BY-NC | ViT-L | ⚠️ 非商用 |
| VGGT / MapAnything | 需核实/Apache | 1.2B/大 | 太重，通用非驾驶 |

**关键：没有现成的“接在 `F^v` 上的 head”。** 两条路：老师蒸馏到 `F^v` 头，或当冻结主干（VLGA 式）。

## 三、架构设想的演化（你画过 5 版）

| 版本 | 内容 | 问题 |
| --- | --- | --- |
| v1 | Pointmap / BEV map 二选一 | 点图太重、BEV map 离散太窄 |
| v2 | BEV latent + 点图辅助 | 图里几何头没接回 BEV（断点） |
| v3 | 几何头 → BEV 头 | 仍然没有动作条件 |
| v4 | BEV latent 直接进 WM（WoTE） | ✅ 正确，但 planner 与 BEV 解耦 |
| v5（最终） | 几何头 → BEV 头 → BEV latent → WM；`F^m` 也进 BEV 头；planner 出 N 候选；WM+reward 选 | 当前最合理，只需补 ego status 到 WM |

最终流程：

```text
Images → Qwen 3.5 4B
   ├─ F^v → Geometry Head → 点图（LiDAR 监督）→ BEV Head
   ├─ F^m → BEV Head → BEV latent
   ├─ KV cache → Planning Expert → N 候选轨迹
   └─ BEV latent + N 候选 → BEV World Model + Reward → 最终轨迹
```

> 注意：BEV latent 不进 planner，这是刻意绕开混合注意力——生成归 planner，评估归 WM。好处是 planner 可冻结，不用重训。

## 四、已经实际做完的工作

我写的 `lidar_supervision/`（1226 行，完全独立）：

| 文件 | 作用 |
| --- | --- |
| `geometry.py` | LiDAR→相机投影 + z-buffer |
| `data.py` | demo 数据加载 |
| `model.py` | 0.26M 小深度头 |
| `losses.py` | masked log-L1 / AbsRel / δ1.25 |
| `verify_targets.py` | 投影可视化 + 深度图 |
| `train_geometry.py` | smoke / overfit |
| `waymo_perception.py` | Waymo Perception tfrecord 解码器（range image + 官方 per-cell 投影） |
| `prepare_waymo.py` | tfrecord → 紧凑 npz |
| `train_waymo.py` | 15/5 训练 + 基线 |

### 验证结果

Demo（nuScenes/nuPlan）：44 张投影图，点云贴合；单 batch 过拟合 AbsRel 0.018。

Waymo Perception（20 段，11,898 样本，15/5 按 segment）：

| 指标 | 几何头 | 常数基线 |
| --- | --- | --- |
| AbsRel | 0.269 | 0.530 |
| δ1.25 | 0.575 | ~0.30 |

> 结论：LiDAR→相机→深度目标的管线是通的，几何头能跨 segment 泛化。

## 五、我的评价（把所有信息合起来）

### 哪些是 solid 的

1. LiDAR 监督信号本身有效：已用真实 Waymo Perception 验证，AbsRel 好 49%。
2. WoTE 的评估范式成熟：200+ 引用、18.7ms、有清晰消融，适合作为论文框架。
3. 两阶段解耦可行：几何头用 Perception 训，planner 用 E2E/Perception 训，不需要 ID join。
4. 冻结 planner 做后置选择可行：`num_samples` 已支持 N 条独立采样，`eval_waymo.py` 已有 oracle 选择，替换成 learned selector 即可。
5. 代码工程已起步：数据管线、Perception 解码、训练/评估脚本都跑通了。

### 哪些是 risky 的

6. GH 的规划收益是间接的：除非把监督直接加在 BEV 的 DepthNet 上，否则要靠 ViT→LLM→`F^m` 这条弱通道（报告只有 +0.05）。
7. WoTE 在 Waymo 没有仿真器：未来 BEV 标签和 reward 都要自己造（扰动 + 伪仿真 + 规则项），这是最大的工程量。
8. 候选多样性未知：flow 采样可能不够散，选择器没有可选空间。必须先测。
9. BEV 头域差：Qwen 的 BEV 头在 nuScenes/OpenScene 上训，Waymo-only 必须微调/重训。
10. 延迟与算力：stage 3 训练每步要跑 4B VLM，KV 约 100MB/样本，无法全量缓存；单卡 32GB 很慢。
11. 论文 scope 偏大：GH + WM + reward + Waymo 适配 + 多 seed 消融，硕士一年会很紧。

### 我之前说错、后来纠正的三处

| 我的错 | 更正 |
| --- | --- |
| “E2E scene_token 形式上可 join Perception” | ID 是 32 位十六进制，本地无映射表，未验证 |
| “WoTE 式选择器不用重训 planner” | 只对后置选择成立；anchor 提案/未来 token 注入都要重训 |
| “先做 R3 伪深度” | 既然你能删数据换数据集，R3 不必要，直接用 Perception LiDAR |

## 六、我现在推荐的最终路线

### 核心主张

> LiDAR 特权监督的相机几何头 → 更准的 BEV latent → 更准的 BEV world model → 更好的在线轨迹评估。

### 分阶段（带 go/no-go）

| 阶段 | 做什么 | 通过线 |
| --- | --- | --- |
| 0 | 规则确认（训练期 LiDAR 是否允许） | 必须允许 |
| 1 | Waymo BEV 头微调（map+occ） | mIoU 明显高于常数 |
| 2 | 造候选轨迹 + 未来 BEV 标签 | 可视化正确 |
| 3 | 训 BEV WM，对比 copy-current | 2s mIoU +5 点 |
| 4 | 训 reward，对比 random/rule | Top-1 ADE −10% |
| 5 | 接入 QD（冻结 planner） | Learned > N=1、> Random |
| 6 | 加 GH，重跑 3–5 | GH 让 3/4 更好 |

### 论文消融

- 2×2：qd / qd+gh / qd+wm / qd+gh+wm
- 基线：N=1、Random@N、Rule@N、Oracle@N
- 组件：无未来状态、无动作条件、K 步、有/无蒸馏、≥3 seeds

### 投稿目标

- 最现实：AD workshop（CVPR/ICCV/NeurIPS）、IV、ITSC
- 结果强：WACV/BMVC/ICRA
- 顶会主会：概率低，除非 claim 和实验都很扎实

## 七、下一步最该做的三件事

1. 先测候选多样性：用冻结 planner 采 16 条，看两两端点距离。太集中 → 后面全白做。
2. 确认规则：WOD-E2E 是否允许训练期用 LiDAR；不允许则整个项目要换方向。
3. 跑通 BEV 头的 Waymo 微调：这是 GH 和 WM 的共同前提。

## 八、一句话总结

> 这个窗口从一个“加 LiDAR 模态”的想法，收敛成了一个“WoTE 式在线轨迹评估 + LiDAR 特权几何监督”的系统。最有价值的已验证结果是 LiDAR 几何头能泛化（AbsRel 0.269 vs 0.530）；最大的未验证风险是候选多样性和 Waymo 上的 reward 监督。建议以 WM 为核心、GH 为增量，先过 go/no-go gate，再谈论文。

## 九、时间计划（2026-11 起）

### 2026-11｜基线 + 多样性（不变）

- W1：E2E val 上跑 planner-sft 和 planner-rl，N=1 基线
- W2：N=16 oracle + 多样性
- W3–4：Perception 数据 + WM 代码

> **Gate A：** Oracle@16 是否显著高于 N=1。

### 2026-12｜BEV 头 + WM v0（不变）

- BEV 头微调、WM 无条件预测、copy-current 基线

### 2027-01｜考试月：动作条件 WM（小步）

- 只写代码 + 小规模训练

### 2027-02｜WM + reward（不变）

- 动作条件 WM 全量训练
- reward 标签 + reward model

### 2027-03｜接入 E2E（加入 RL 对比）

| 周 | 任务 |
| --- | --- |
| W1 | 冻结 planner，写选择 wrapper |
| W2 | planner-sft vs planner-rl 两套 backbone × N=1/16/64 |
| W3 | 基线：Random / Rule / Oracle |
| W4 | 主表 + 多 seed |

> **Gate E：** Learned@N > N=1 且 > Random；RL backbone 是否更好。

### 2027-04｜消融（不变）

- 动作条件、K 步、N、reward 类型
- 误差分析

### 2027-05｜可选 Flow-GRPO + 写作

| 周 | 任务 |
| --- | --- |
| W1 | Flow-GRPO 实现 + 小规模验证 |
| W2 | Flow-GRPO 训练（如果 W1 通过） |
| W3 | 最终实验 / 图表 |
| W4 | 论文主体 + arXiv |

> 如果 Flow-GRPO 在 W2 结束还没稳定，立刻放弃，转写作。

### 2027-06｜定稿 + 答辩

## 十、加 RL 要砍什么

| 原计划 | 加 Flow-GRPO 后 |
| --- | --- |
| 5 月写 GH | ❌ 砍掉 GH |
| 4 月完整消融 | ⚠️ 只保留核心 3 组 |
| 5 月 arXiv | ✅ 保留（内容以 WM + selector 为主） |
| 多 seed | ⚠️ 从 3 个减到 2 个 |

> 优先级：WM + reward + E2E 主表 > planner-rl 对比 > Flow-GRPO > GH。

---

# 更新日志：截至 2026-11-16

> 本节覆盖并补充前文。前方的历史分析保留，但涉及数据来源、GT 定义和
> BEV world model 的结论，以本节为准。

## 1. 2026-11-08：完成正式 N=20 RFS 评测

协议：

- 完整 478 个 WOD-E2E validation scenes；
- 每场景 `N=20`；
- Qwen 使用 reasoning mode；
- Waymo 官方绝对 4 Hz 网格；
- 主指标为官方 RFS，ADE 仅作辅助。

| Method | RFS↑ | ADE↓ | DDv2 Div↑ | Oracle RFS↑ | RFS gap↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| QD-SFT-reasoning | 7.9548 | 2.3167 | 3.96% | 8.0928 | 0.1380 |
| QD-RL-reasoning | 8.4432 | 1.2807 | 3.25% | 8.5433 | 0.1001 |
| KM-step500 | 7.4854 | 2.5139 | 20.81% | 8.6552 | 1.1698 |
| SKM-step250 | 7.5319 | 2.6305 | 21.85% | 8.6606 | 1.1287 |

结论：

- 原版 QD 候选多样性明显不足；
- anchor offset 能显著恢复候选覆盖；
- 当时的 KM/SKM 生成器实际是 BaseResidual，score head 选择失败；
- 当前核心瓶颈已经从“候选不够”转为“选不出正确候选”。

## 2. 2026-11-09：完成 SFT / RL direct+anchor 对比

| Method | RFS↑ | ADE↓ | DDv2 Div↑ | Oracle RFS↑ | RFS gap↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| SFT direct+anchor | 7.7928 | 2.3657 | 27.33% | 8.7703 | 0.9775 |
| RL direct+anchor | 8.2372 | 1.4260 | 27.43% | 8.9623 | 0.7251 |

结论：

- RL direct+anchor 仍是最有价值的候选生成器；
- 其 Oracle RFS 最高，但第一条轨迹选择质量不够；
- 后续收益主要应来自 learned selection / Reward Model；
- Oracle RFS 是使用 validation 标签分析得到的上限，不可部署。

## 3. 方法命名已更正：当前不是严格 AFM

现有 KM/SKM 模型实际是：

```text
candidate_k =
    base
  + lambda * centered_anchor_k
  + learned_residual_k
```

它不是严格的 Anchor-Based Flow Matching，不能继续称为 AFM。

当前 BaseResidual 特征：

- LoRA 加在 Planning Expert 的 32 层；
- LoRA rank 16、alpha 32、dropout 0.05；
- LoRA 参数量 14,942,208；
- 独立 residual head 预测有界修正；
- 在 `t=0.9` 查询共享 base，没有完整的 flow integration 循环。

严格 AFM 至少需要：

```text
anchor-conditioned noisy trajectory
→ 随机采样 flow time
→ Planner + LoRA 直接预测候选
→ 多步 flow integration
```

在严格 AFM 尚未实现前，BaseResidual 只能作为独立消融。

## 4. Loss 需要与 DiffusionDrive 对齐后再比较

当前有效权重约为：

```text
L1 : Focal : Ranking = 8 : 1 : 5
```

再加上外层乘 12，ranking 常数项主导日志 loss。严格 DD-style 对照应先使用：

```text
trajectory_weight = 1
regression_weight = 8
classifier_weight = 10
ranking_weight = 0
```

ranking 只能作为后续消融，不能把自定义 GT-L1 软排序结果称为官方 RFS。

## 5. 早期 E2E BEV WM v0：完成但目标定义有限

已完成：

- 从 WOD-E2E 打包 current/future 相机窗口；
- 使用 frozen QD Perception 输出 `map/occ/boxes`;
- 压缩 BEV latent 为 `128×16×32`;
- 训练 action-conditioned world model；
- 对 `0.5/1/2/3/5 s` 导出 teacher latent；
- 生成 BEV 地图 decoder 和对比图。

重要更正：

- 该阶段的 `GT BEV map` 实际是 frozen 相机 teacher 的输出；
- E2E 打包器写出的 `gt.npz` box 为空；
- 因此它只能作为 teacher-latent distillation baseline，不能作为 LiDAR GT
  world model。

## 6. 2026-11-15：切换到 Waymo Perception 真值数据

原因：

- WOD-E2E 只有相机与轨迹，没有 LiDAR 标注；
- E2E scene token 是匿名哈希，timestamp 又被写成 0，不能直接映射到已经下载的
  Perception segment；
- Waymo Perception 原始 TFRecord 确实包含 3D LiDAR labels、map features、
  LiDAR range image 和每帧 ego pose。

已实现 Perception GT 数据管线：

```text
Waymo Perception TFRecord
→ map features + 3D LiDAR labels + ego pose
→ future ego-frame GT BEV
→ world-model training windows
```

数据规则：

- 20 个 Perception segment；
- 每段 40 个 5 秒 anchor；
- 共 800 个样本，640 train / 160 val；
- 按 segment 切分，最后 4 个 segment 作为 validation；
- 地图使用官方 Waymo map features；
- 动态障碍使用官方 3D LiDAR label footprints；
- 自车轨迹由 frame pose 推导，10 Hz；
- BEV 窗口为前方 30m、左右各 15m，分辨率 0.15m。

每个时间点保存：

- 200×400、8 类语义地图 GT；
- 200×400 LiDAR box occupancy；
- 最多 64 个 3D boxes；
- 压缩后的 9 通道 GT tensor：8 类地图 + 1 通道 occupancy；
- 1/3/5 秒等未来 horizon。

## 7. GT World Model 已加入 box 预测

当前结构：

```text
current GT BEV + full 5 s ego trajectory
→ GT BEV world model
   ├─ future semantic map
   ├─ future occupancy
   └─ future object queries
        → vehicle / pedestrian / cyclist / sign boxes
```

box 分支使用：

- DETR-style object queries；
- Hungarian set matching；
- trajectory/map/occupancy/box 多任务 loss；
- map Dice、occupancy 正样本权重和 occupancy Dice。

目前 box 是逐 horizon 预测，没有稳定 tracking ID，因此还不是连续目标轨迹。

## 8. 完整 160 样本验证集指标

选择标准：每个 horizon 的 best validation-loss checkpoint。

| Horizon | Best step | Val loss | Map mIoU | Map pixel acc. | Occupancy IoU | Box precision | Box recall | Matched center MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 s | 600 | 3.414 | 0.374 | 0.905 | 0.188 | 0.056 | 0.122 | 1.304 m |
| 3 s | 200 | 3.575 | 0.324 | 0.894 | 0.090 | 0.051 | 0.112 | 1.310 m |
| 5 s | 500 | 3.610 | 0.301 | 0.897 | 0.079 | 0.061 | 0.131 | 1.225 m |

说明：

- 这是完整 160 个 validation 样本；
- box precision/recall 使用 score `>=0.3`、同类、中心距离 `<=2m`；
- 5 张可视化图上的均值不是完整验证集指标；
- 5 图子集的 map mIoU 为 `0.348 / 0.310 / 0.272`；
- 5 图子集的 occupancy IoU 为 `0.155 / 0.076 / 0.064`。

当前判断：

- 1 秒地图预测已经能学到道路结构；
- occupancy 和 boxes 仍明显偏弱；
- 3/5 秒动态状态随时间快速退化；
- 目前结果足以验证数据与训练管线，不足以支撑论文性能结论。

## 9. 最新可视化产物

已生成 5 张 Perception GT 对比图：

```text
outputs/world_model/perception_gt_v1/bev_comparisons/
```

每张图包含：

- `FRONT_LEFT / FRONT / FRONT_RIGHT` 三路相机；
- 1s / 3s / 5s 三个 horizon；
- 每个 horizon 左侧为 WM prediction，右侧为 LiDAR/map GT；
- 语义地图、occupancy、3D boxes 和自车轨迹叠加。

相关文件：

```text
outputs/world_model/perception_gt_v1/dataset.json
outputs/world_model/perception_gt_v1/VALIDATION_METRICS.md
outputs/world_model/perception_gt_v1/validation_metrics.csv
outputs/world_model/perception_gt_v1/train_h1_v2/best.pt
outputs/world_model/perception_gt_v1/train_h3/best.pt
outputs/world_model/perception_gt_v1/train_h5/best.pt
outputs/world_model/perception_gt_v1/bev_comparisons/summary.json
```

## 10. 当前明确的结论

已完成：

- 严格区分 BaseResidual 与 AFM；
- 完成正式 N=20 RFS 评测；
- 证明 anchor 能恢复候选覆盖，但 selection 是主要瓶颈；
- 建立 Waymo Perception GT BEV 数据管线；
- 训练 map + occupancy + box 的 GT world model；
- 生成 1/3/5 秒三路相机对比图。

仍待解决：

1. 严格 AFM 尚未实现；
2. 是否放弃严格 AFM、冻结 RL direct+anchor 作为主生成器，尚未最终决定；
3. Perception 数据目前只有 20 个 segment，规模不足；
4. box 没有 tracking ID，不能保证跨 horizon 的实例一致性；
5. occupancy 与 box 的验证质量较弱；
6. Reward Model 尚未接到新的 GT BEV world model；
7. 尚未完成 learned selection 相对 N=1、Random、Oracle 的最终闭环。

## 11. 下一步优先级

1. 决定生成器路线：严格 AFM，或冻结 RL direct+anchor；
2. 扩大 Perception segment 数量，建立更大的 scene-level split；
3. 引入 tracking ID，训练连续多 horizon 3D box trajectories；
4. 在 GT world model 的 future BEV 上训练 Reward Model；
5. 用同一 N 比较 N=1、Random、Rule、Oracle 和 Learned selection；
6. 只有在候选多样性与 selection 都通过 gate 后，再讨论最终论文主表。

## 12. 2026-11-15 当日工作总结

这一天的工作重点从“继续堆 WM”转向“先把候选、基线、selector 和 Reward
Model 的比较协议校正清楚”。最终得到的是一个偏负面的证据链：候选覆盖和当前
BEV 有价值，但现有 future-BEV WM 还不能稳定提升最终选轨。

### 12.1 CUDA 与执行环境

确认 CUDA 不可用不是驱动或 GPU 故障，而是 Codex 沙箱没有暴露
`/dev/nvidia*`。

宿主机实际情况：

- 2 × NVIDIA RTX PRO 4500 Blackwell；
- 驱动 `595.99.02`；
- GPU 0 基本空闲，后续 QD 推理统一使用 GPU 0；
- GPU 1 当时已有其他 Python 任务满载。

后续 GPU 命令通过沙箱外执行，并复用已有的 QD CUDA 扩展编译缓存。

### 12.2 全 validation 候选集与当前 BEV 缓存

候选来源为 frozen RL Planner + direct anchor `K=20, N=20`。

完成内容：

- 共 `478` 条候选记录，覆盖 `477` 个 scene group；
- 修正切分为严格 scene-group split；
- 补齐 `478/478` 个场景的 QD current BEV cache；
- 当前 BEV 缓存约 `117 MB`；
- 生成 5 个 horizon 的 QD future latent：

```text
21 candidates × 5 horizons × 128 × 16 × 32
```

QD future latent cache 约 `5.7 GB`。

### 12.3 关键基线校正：不能只和 anchor 候选 0 比较

anchor 集合不包含原始 RL base，因此直接和 anchor 候选 0 比较会夸大 selector
收益。

21 候选协议：

```text
candidate 0: frozen RL base
candidate 1..20: RL direct-anchor K20/N20
```

正确基线：

| Quantity | RFS |
| --- | ---: |
| RL base | **8.4432** |
| anchor candidate 0 | 8.2372 |
| 21 candidates mean | 8.1744 |
| 21 candidates Oracle | **8.9623** |

重要结论：

- 早期 20-candidate selector 的 `8.3770` 只超过 anchor 候选 0，没有超过
  RL base；
- 后续所有 selector / RM 实验都必须以 RL base 作为部署基线；
- Oracle RFS 只能用于分析，不是可部署成绩。

### 12.4 Linear / pairwise selector 结果

先用纯轨迹和手工 WM 特征训练 selector。点式 MLP 明显过拟合。

Pairwise ranking 在 20 个 anchor 上曾经有效：

| Selector | OOF RFS |
| --- | ---: |
| anchor candidate 0 | 8.2372 |
| pairwise base | 8.3770 |
| pairwise current | 8.3811 |
| pairwise independent WM max-risk | 8.3862 |
| pairwise shared WM max-risk | 8.3818 |

加入 RL base 并做 baseline fallback 后：

| Selector | OOF RFS | 相对 RL base |
| --- | ---: | ---: |
| pairwise base | 8.4240 | -0.0192 |
| pairwise current | 8.4504 | +0.0072 |
| pairwise independent max | 8.4514 | +0.0082 |
| pairwise shared max | 8.4154 | -0.0278 |

结论：

- current / independent 的微小提升不显著；
- shared WM 没有超过 independent 或 RL base；
- 手工 corridor mean/max 特征不足以支撑未来 BEV claim。

详细报告：

```text
outputs/selector_fullval/README.md
outputs/selector_fullval/cv_wm21_baseline_guard/metrics.json
```

### 12.5 第一版完整 Reward Model

训练了同一套候选级 Reward Model，输入分别为：

- trajectory-only；
- trajectory + current QD BEV latent；
- current + 5-horizon QD future BEV latent。

全 478 场景结果：

| RM | Top-1 RFS | 相对 RL base |
| --- | ---: | ---: |
| trajectory | 8.4093 | -0.0339 |
| current | **8.4491** | +0.0059 |
| current + future | 8.4007 | -0.0424 |

配对结论：

- `current - trajectory = +0.0398 RFS`，95% CI
  `[+0.0005, +0.0843]`；
- `future - current = -0.0483 RFS`，95% CI
  `[-0.0959, -0.0062]`；
- current RM 相对 RL base 仍不显著。

报告：

```text
outputs/selector_fullval/reward_model_qd_v1/README.md
```

### 12.6 日志未来 oracle 实验

构建了 logged-future oracle：

- 使用真实 future camera frames 经 QD Perception 提取未来 BEV；
- 将同一段日志交通演化变换到每条候选的 future ego frame；
- 最终在 213 个具备完整 future frames 的场景上比较。

结果：

| RM 输入 | Top-1 RFS |
| --- | ---: |
| RL base | 8.7170 |
| current | 8.7276 |
| predicted future | 8.7070 |
| logged-future oracle | **8.7449** |

配对结果：

- `logged future - current = +0.0173`，95% CI
  `[-0.0117, +0.0497]`；
- `logged future - predicted future = +0.0380`，95% CI
  `[-0.0106, +0.0899]`；
- 即使直接看到日志真实未来，提升仍不显著。

结论：

- 当前证据不能证明 future BEV 能稳定改善选轨；
- 也不能把“WM 预测显著更差”写成确定结论，只能说 logged 点估计更高；
- WM 预测质量、BEV 表示和 RFS 对齐都仍是候选瓶颈。

产物：

```text
outputs/selector_fullval/rm_oracle213_predicted/
outputs/selector_fullval/rm_oracle213_truth/
outputs/selector_fullval/oracle_candidates/
```

### 12.7 候选余量与切换诊断

在 213 场景中：

- current RM 选到 Oracle 候选：159 次；
- 仍有正 RFS 余量：54 个场景；
- 平均候选余量：`0.4003 RFS`；
- 最大余量：约 `3.97 RFS`；
- current 与 logged-future RM：
  - 候选 ID 相同 150 次；
  - ID 改变 63 次；
  - 最终 RFS 相同 199 次；
  - RFS 改变仅 14 次。

说明：

- 候选集确实还有可学空间；
- 大量“平局”其实是换了同分候选；
- 不能把候选 ID 变化率当成实际选轨收益。

诊断产物：

```text
outputs/selector_fullval/rm_oracle213_diagnostics/summary.json
outputs/selector_fullval/rm_oracle213_diagnostics/per_scene.csv
```

### 12.8 显式未来几何 Reward Model

在 200 个具备完整 logged occupancy cache 的场景上，比较了三类输入。

未来几何接口固定为 6 类 × 5 horizon = 30 维：

1. 自车 footprint 平均占用；
2. 自车 footprint 最大占用；
3. 最近障碍距离，50 m 归一化；
4. 前方净空，30 m 归一化；
5. 10 m 内占用格数量；
6. 全图占用比例。

名称、顺序、单位和缺失值规则：

```text
outputs/selector_fullval/logged_geometry200/feature_schema.json
outputs/selector_fullval/predicted_geometry200/feature_schema.json
```

先使用 pairwise baseline-relative loss：

| RM | Top-1 RFS |
| --- | ---: |
| RL base | 8.6782 |
| current | 8.6638 |
| current + predicted geometry | 8.6671 |
| current + logged geometry | **8.6765** |
| Oracle | 9.1011 |

配对结论：

- `predicted - current = +0.0033`，CI `[-0.0288, +0.0382]`；
- `predicted - logged = -0.0095`，CI `[-0.0689, +0.0476]`；
- 均未超过 RL base。

### 12.9 改成相对 ΔRFS 目标后的换轨模型

随后将训练目标改为直接预测：

```text
ΔRFS(anchor) = RFS(anchor) - RFS(RL base)
```

同时比较绝对几何和相对 RL base 的几何差值。

| RM 输入 | Top-1 RFS | 换轨数 |
| --- | ---: | ---: |
| RL base | 8.6782 | 0 |
| current | **8.6848** | 40 |
| current + predicted geometry | 8.6653 | 29 |
| current + logged geometry | 8.6676 | 9 |
| current + logged relative geometry | 8.6775 | 9 |
| current + predicted relative geometry | 8.6253 | 23 |
| Oracle | 9.1011 | - |

配对结论：

- `predicted - current = -0.0195`，CI
  `[-0.0557, +0.0176]`；
- `predicted relative - current = -0.0595`，CI
  `[-0.1266, -0.0009]`；
- `predicted relative - logged relative = -0.0521`，CI
  `[-0.1070, -0.0096]`；
- ΔRFS 目标本身可学习，current 有 `+0.0066`，但仍不显著；
- 未来几何没有改善选轨，相对几何反而显著变差。

完整几何消融：

```text
outputs/selector_fullval/rm_geometry200/README.md
outputs/selector_fullval/rm_delta_geometry200/comparisons.json
```

### 12.10 7 个换轨案例与 WM occupancy 诊断

旧 predicted-geometry 模型相对 RL base 只有 7 个有分差案例：

- 1 胜；
- 6 负；
- 其中 6 次选择候选 8；
- 候选 8 在所有场景中都对应固定 anchor 7；
- 该模型 39 次换轨中有 22 次选择候选 8。

因此候选 8 的集中不是偶然，anchor embedding 和训练目标都会影响选择分布。
改成 ΔRFS 目标后，候选 8 的集中消失，但性能没有改善。

几何敏感性诊断：

- predicted WM occupancy 在 **97.1%** 的 candidate-horizon 上有重叠；
- logged occupancy 只有 **28.1%**；
- logged footprint 从有重叠变无重叠时：
  - 平均 RFS 变化 `+0.117`；
  - 中位数 `0`；
  - 25% 分位数 `-0.690`；
- 小于 0.3 m 的前方净空改善，平均 RFS 收益只有 `+0.0366`。

解释：

- predicted WM occupancy 接近饱和，候选间区分度很低；
- RFS 对微小净空改善并不敏感；
- 当前 future geometry 更像是在放大微小噪声，而不是提供稳定的安全排序信号。

逐案例产物：

```text
outputs/selector_fullval/rm_geometry200/switch_cases/summary.json
outputs/selector_fullval/rm_geometry200/switch_cases/cases.csv
outputs/selector_fullval/rm_geometry200/switch_cases/geometry_summary.json
```

### 12.11 当日最终结论

已验证：

1. RL + direct anchor 提供较高候选 Oracle，但正式基线必须是 RL base；
2. current QD BEV 对 Reward Model 有一定帮助；
3. future-BEV WM 的预测未来没有稳定提升最终选轨；
4. 即使使用 logged-future oracle，提升也不显著；
5. explicit future geometry 没有超过 current RM 或 RL base；
6. predicted WM occupancy 过饱和，RFS 对微小几何变化不敏感；
7. 候选集仍有 54/213 个场景存在正余量，问题确实包括 RM 选不出来。

目前不应继续：

- 盲目增加 WM 训练规模；
- 盲目扩大 Reward Model 容量；
- 继续调全局 margin；
- 再用 anchor candidate 0 作为部署基线。

### 12.12 下一步建议

1. 先校准 QD/Motion WM occupancy 的输出阈值和 PR 曲线，使 predicted
   overlap rate 更接近 logged future，而不是接近饱和；
2. 用校准后的 occupancy 重新提取同一套 30 维几何特征；
3. 继续使用 `ΔRFS(anchor) - ΔRFS(RL base)` 目标，并保留每折训练侧 OOF
   阈值校准；
4. 重点检查有正余量的 52/200 个场景，区分“救回收益”和“其他场景损失”；
5. 若校准后的 predicted geometry 仍不能超过 current，则停止 future-BEV
   post-hoc selection 路线，转向 WM critic / generator shaping，或先重新设计
   候选集与 RFS 对齐目标。

### 12.13 当日验证状态

world-model 单元测试最终为 `22/22` 通过。

## 13. 2026-11-16：QD-domain WM 改进与交接

> 本节是给下一个 agent 的接手说明。前面的 11/15 selector / RM 结果仍是基础，
> 本节补充 11/16 最新完成的 WM 改进、失败消融和下一步。

### 13.1 一句话现状

已经证明：

```text
RL base 是必须保留的部署基线；
current QD BEV 对 Reward Model 有很小的正增益；
future BEV / future geometry 在目前表示和 WM 质量下没有稳定正收益。
```

当前不能写成：

- “未来 BEV 已经提升选轨”；
- “WM 预测显著改善了 Reward Model”；
- “QD-domain WM 已解决未来状态问题”；
- “Oracle 是实际部署结果”。

### 13.2 已统一的重要理解

Qwen-Drive Perception 结构：

```text
camera images
→ Vision Encoder / Qwen3.5-4B
→ multi-scale features
→ view transform / BEV Transformer
→ dense BEV feature map
→ Occ head / Detection head / Map head
```

BEV Transformer 输出的是 **BEV feature**，不是最终 map/occ/box。map、occ 和
detection 是下游 head 的解码结果。

`outputs/visualizations/perception/demo/6e1c5b330852568d.png` 中间图是原始
LiDAR 点云俯视诊断，不是相机感知模型预测出来的 BEV。

LiDAR 只作为：

- 训练期 GT；
- 相机预测的对照；
- box/occupancy/map 诊断。

推理不能使用 LiDAR。

### 13.3 QD-domain future map/occupancy WM

之前使用 Motion GT WM 预测 QD E2E BEV，存在域不一致。11/16 改用 QD teacher
自己的 future `map_* / occ_*` 进行同域训练。

训练协议：

- 输入：current QD latent `z_t [128,16,32]`；
- action：完整 5 秒候选轨迹 + ego status；
- future map：QD teacher `map_* [200,400]`，下采样到训练网格；
- future occupancy：QD `occ_*` 中动态类别 `0..6` 的二值 mask；
- 训练集：781 个 QD teacher windows；
- 验证集：40 个 held-out QD windows；
- 这些 QD shards 没有 box 字段，因此 object loss 关闭；
- 5 个独立 horizon：`0.5 / 1 / 2 / 3 / 5s`。

重要代码修正：

- 旧训练器会把 latent 前几个通道误当成 map/occ；
- 现在通过 `--use-highres-targets` 使用真正的 `map_* / occ_*`；
- 支持 `--allow-missing-boxes`；
- occupancy-only 训练时发现 loss breakdown `.detach()` 后重新组合会导致梯度
  为 0，已修正；
- 支持自定义 target resolution、progressive decoder 和 `f_t` 输入。

### 13.4 QD WM 基线指标

原始 `z_t + 16×32 + map/occ` 版本：

| Horizon | Best step | Val loss | Map mIoU | Occ IoU |
| ---: | ---: | ---: | ---: | ---: |
| 0.5s | 1000 | 2.5278 | 0.2902 | 0.1191 |
| 1s | 950 | 2.5672 | 0.2853 | 0.1139 |
| 2s | 950 | 2.5991 | 0.2699 | 0.0957 |
| 3s | 750 | 2.7224 | 0.2462 | 0.0977 |
| 5s | 1000 | 2.8100 | 0.2307 | 0.1003 |

Occupancy validation 阈值校准后最佳 IoU：

| Horizon | Threshold | IoU | Precision | Recall |
| ---: | ---: | ---: | ---: | ---: |
| 0.5s | 0.50 | 0.1135 | 0.1304 | 0.4669 |
| 1s | 0.55 | 0.1181 | 0.1423 | 0.4098 |
| 2s | 0.60 | 0.1103 | 0.1601 | 0.2619 |
| 3s | 0.65 | 0.1256 | 0.1664 | 0.3389 |
| 5s | 0.55 | 0.1118 | 0.1406 | 0.3528 |

解读：

- 同域训练确实消除了之前接近 97% 的候选 occupancy 饱和；
- 但 occupancy 判别能力仍很弱；
- 阈值不是主要问题，表示本身仍不可分；
- 单靠“换 QD 域”没有解决问题。

### 13.5 1 秒 WM 架构消融

为了继续改进，连续试了 4 种方案，全部没有超过原始 16×32 `z_t` 版本：

| 1s 方案 | Best step | Val loss | Map mIoU | Occ IoU |
| --- | ---: | ---: | ---: | ---: |
| `z_t`, 16×32, map+occ | 950 | 2.5672 | **0.2853** | **0.1139** |
| `z_t`, 50×100 | 950 | 3.9414 | 0.2557 | 0.0744 |
| `z_t`, 50×100 + progressive decoder | 900 | 3.9654 | 0.2744 | 0.0640 |
| `z_t`, 16×32, occupancy-only | 1100 | 5.4029 | 0.0174 | 0.0774 |
| `f_t`, 16×32, map+occ | 950 | 2.5634 | 0.2836 | 0.1105 |

结论：

- 直接提高到 `50×100` 让稀疏小目标更难学；
- progressive decoder 没有恢复性能；
- 去掉 map loss 也没有改善 occupancy；
- `bev_feat f_t` 与 `bev_embed z_t` 接近，但略差；
- 当前瓶颈不是 decoder 容量或单纯输出分辨率。

### 13.6 QD predicted geometry 接入 Reward Model

使用 5 个 QD-domain WM 重新生成同一 200 场景、21 候选、5 horizon 的几何特征：

- footprint 平均/最大占用；
- 最近障碍距离；
- 前方净空；
- 10m 内占用格数量；
- 全图占用比例；
- 每 horizon 6 维，总计 30 维。

同一套 scene-group 5-fold、相对 ΔRFS 目标、RL base fallback：

| 输入 | Top-1 RFS |
| --- | ---: |
| RL base | 8.6782 |
| current | **8.6848** |
| current + QD predicted geometry | 8.6482 |
| current + logged future geometry | 8.6676 |
| current + QD predicted relative geometry | 8.6182 |
| Oracle | 9.1011 |

配对结果：

- `QD predicted geometry - current = -0.0366 RFS`  
  CI `[-0.0892, +0.0107]`，2/7/191
- `QD predicted geometry - logged geometry = -0.0194 RFS`  
  CI `[-0.0650, +0.0148]`，3/3/194
- `QD predicted relative geometry - current = -0.0666 RFS`  
  CI `[-0.1282, -0.0161]`，显著变差
- `QD predicted geometry - RL base = -0.0300 RFS`

因此：

- 同域 WM 是必要修正，但不是充分修正；
- current BEV 仍是最好的候选评分输入；
- 未来几何目前没有提供稳定选轨信息。

### 13.7 候选与 RFS 诊断

213 场景诊断：

- current RM 选到 Oracle：159/213；
- 仍有正余量：54 个场景；
- 平均余量：0.4003 RFS；
- 最大余量：约 3.97 RFS；
- current 与 logged-future RM 候选 ID 改变 63 次；
- 但最终 RFS 只有 14 次变化，199 次同分。

旧 predicted-geometry 的 7 个有分差案例：

- 1 胜、6 负；
- 6 次选择候选 8；
- 候选 8 固定对应 anchor 7；
- 39 次换轨中候选 8 被选 22 次。

改成 ΔRFS 目标后候选 8 集中消失，但 RFS 没改善。

几何敏感性：

- predicted occupancy candidate-horizon 重叠率约 97.1%；
- logged occupancy 约 28.1%；
- logged footprint 从有重叠变无重叠：
  - 平均 RFS +0.117；
  - 中位数 0；
  - 25% 分位 -0.690；
- 小于 0.3m 的净空改善，平均 RFS 收益仅 +0.0366。

结论：

- 候选集有选择空间；
- RFS 对微小几何变化并不敏感；
- WM 几何不能稳定识别 RFS 所奖励的差异。

### 13.8 当前推荐路线

不要继续：

- 盲目增加 WM 训练步数；
- 只提高输出分辨率；
- 继续调全局 margin；
- 扩大 RM 容量；
- 做 Planner/WM/RM 端到端联合微调。

下一轮 WM 应改成 **class-aware occupancy 多通道表示**：

```text
vehicle occupancy
pedestrian occupancy
cyclist occupancy
static obstacle occupancy
drivable/free space
unknown/visibility
```

目标：

1. 不再把所有动态障碍压成一个二值 collision mask；
2. free-space / unknown 单独监督；
3. 在候选轨迹附近保留局部高分辨率；
4. 训练同场景不同 action 的未来差异；
5. 用同一 200 场景 RM 协议复验 predicted - current 和 predicted - logged。

只有多通道 WM 同时改善：

- occupancy 校准；
- action sensitivity；
- predicted geometry RM；

才值得继续联合微调或接 Planner critic。

### 13.9 最新代码与产物

QD WM：

```text
outputs/world_model/qd_gt_v1/
outputs/world_model/qd_gt_hi/h1/
outputs/world_model/qd_gt_prog_v1/h1/
outputs/world_model/qd_occ_v1/h1_v2/
outputs/world_model/qd_gt_ft_v1/h1_v2/
outputs/world_model/qd_gt_v1/occupancy_calibration.json
outputs/world_model/qd_gt_v1/README.md
```

Reward Model：

```text
outputs/selector_fullval/rm_qd_geometry200/
outputs/selector_fullval/qd_gt_geometry200/
outputs/selector_fullval/logged_geometry200/
outputs/selector_fullval/rm_geometry200/
outputs/selector_fullval/rm_delta_geometry200/
```

关键代码：

```text
research/world_model/src/qwen_drive_world_model/perception_data.py
research/world_model/src/qwen_drive_world_model/train_perception_gt.py
research/world_model/src/qwen_drive_world_model/gt_model.py
research/world_model/src/qwen_drive_world_model/model.py
research/world_model/src/qwen_drive_world_model/build_logged_future_geometry.py
research/world_model/src/qwen_drive_world_model/build_predicted_future_geometry.py
research/world_model/src/qwen_drive_world_model/train_geometry_reward_model.py
```

### 13.10 环境与验证

- Codex 工具进程受 sandbox 限制，看不到 `/dev/nvidia*`；
- 宿主机实际有 2× RTX PRO 4500 Blackwell；
- 本轮 GPU 训练统一使用 GPU 0，并在沙箱外执行；
- QD CUDA 扩展复用已有编译缓存；
- world-model 单元测试最终 `22/22` 通过。

### 13.11 给下一个 agent 的接手优先级

1. 阅读本节的结论，不要把 `8.38` selector 当作部署提升；
2. 所有候选实验必须保留 RL base 为 candidate 0；
3. 主指标用官方 RFS，ADE 只辅助；
4. 不拿 validation label 做 test 调参；
5. future BEV 只能在 paired scene-level CI 下声称有效；
6. 下一步先实现 class-aware occupancy 多通道 WM；
7. 复验时固定同一 200 场景、21 candidates、5 folds；
8. 如果 predicted - current 仍不显著，停止 post-hoc WM/RM 路线，转向生成器或新监督数据。
