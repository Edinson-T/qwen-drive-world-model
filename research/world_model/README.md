# 对象 latent 世界模型 / Object-latent World Model

阶段验收最新状态见 [STAGED_REPAIR.md](STAGED_REPAIR.md)：Stage1恢复通过，Stage2几何通过但时间对应未通过，Stage3/4未启动。

Latest gated status: [STAGED_REPAIR.md](STAGED_REPAIR.md). Stage1 restored; Stage2 geometry passes but correspondence fails; no Stage3/4 training.

新增视觉 latent 诊断及 B/C 对照见 [VISUAL_LATENT.md](VISUAL_LATENT.md)。旧基线全部保留。

See [VISUAL_LATENT.md](VISUAL_LATENT.md) for visual-latent diagnostics and B/C experiments. Existing baselines are retained.

当前仅保留一条接入主线：**QD 共享 BEV 特征 → 对象查询 adapter → Motion 预训练对象表示 → Transformer WM → 未来 latent 与框**。不先筛选检测框，不运行手工历史关联，不用未来图像作为输入。

The active integration route is **shared QD BEV features → object-query adapter → Motion-pretrained object representation → Transformer WM → future latents and boxes**. No detector score filtering or manual tracking precedes the WM, and no future image is an input.

| 阶段 / Stage | 代码 / Code | 数据及权重 / Data and weights |
| --- | --- | --- |
| Motion 预训练 / Motion pretraining | `train_transformer_latent.py`, `transformer_latent_motion.py` | `outputs/world_model/motion_pretrain_data/`, `outputs/world_model/transformer_latent_multi_horizon/best.pt` |
| BEV 对象查询适配 / Visual object-query adaptation | `bev_object_adapter/` | `outputs/world_model/bev_object_adapter/` |
| 公共工具 / Shared utilities | `waymo/`, `object_windows.py`, `object_metrics.py`, `bev_plot.py` | Motion labels, box-footprint evaluation and figures |
| 后续 RFS 工具 / Downstream RFS utilities | `reward/` | Existing candidate/RFS datasets are retained; no old WM is required |

[Motion Transformer 说明 / Motion Transformer](TRANSFORMER_LATENT.md) · [新适配训练说明 / Adapter training](BEV_OBJECT_ADAPTER.md)

## 保留与清理 / Retention and cleanup

保留 Motion 的 MLP AE 和四时域 Transformer；其真值框输入的 1 秒 IoU 约 0.8607。该数字不代表 QD 图像输入下已经达到同等精度。

Retain the Motion MLP autoencoder and four-horizon Transformer. Its one-second GT-box-input IoU is about .8607, not established image-input accuracy.

已删除旧空间栅格 latent WM、旧 QD teacher 适配、显式框/递推 WM、旧 MLP WM、VAE/Transformer AE 对照，以及对应不用的权重、图和缓存。复用的原始相机/真实标签转移至新路线 `source/`；Motion 预训练输入改为语义明确的目录名。清理清单与预训练权重 SHA256 见 `outputs/world_model/bev_object_adapter/cleanup_manifest.json`。

Removed abandoned spatial-raster WM, QD-teacher adaptation, direct/recurrent box WM, old MLP WM and alternative-AE experiments with unused outputs. Shared camera/GT inputs moved into the active route's source folder. Motion inputs received neutral names. The cleanup manifest records removed/moved paths and the unchanged pretrained-checkpoint SHA256.

Motion 缓存中仍有计算 IoU 的目标框占用栅格，这是评测数据，不是旧的栅格输入 WM。原始 Waymo 数据、QD 源码、论文和 RFS 候选标签未删除。

Retained footprint rasters are evaluation targets, not a raster-input WM. Raw Waymo data, QD source, papers and RFS candidate labels are untouched.

## 常用入口 / Main commands

```bash
# New route: prepare true labels and four historical camera timestamps.
# 新路线：准备真实监督和四个历史相机时刻。
research/perception/run.sh qwen_drive_world_model.bev_object_adapter.prepare
CUDA_VISIBLE_DEVICES=0 research/perception/run.sh qwen_drive_world_model.bev_object_adapter.export --worker 0 --workers 2
CUDA_VISIBLE_DEVICES=1 research/perception/run.sh qwen_drive_world_model.bev_object_adapter.export --worker 1 --workers 2
# Wait for both export jobs / 两个导出任务都完成后：
CUDA_VISIBLE_DEVICES=0 research/perception/run.sh qwen_drive_world_model.bev_object_adapter.train --proposal-init --seed 43 --run-name reproduction_seed43 --warm-steps 1000 --joint-steps 2000
```

训练拒绝覆盖同名 run；独立复现实验请修改 `--run-name`。所有训练输出被 Git 忽略，没有上传操作。

Training refuses an existing run directory; choose a new run name for independent reproduction. Outputs are Git-ignored; no upload is performed.
