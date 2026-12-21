# Perception-Guided Qwen-Drive-RL / 感知特征增强规划实验

## Status / 当前状态 (2026-11-29)

真实 QD-RL 权重和 Waymo E2E 样本的 **preflight 已通过**。沙箱内看不到 GPU，但沙箱外两张 RTX PRO 4500 Blackwell 32GB 正常可用。缓存准备已完成，自动流水线正在 `outputs/perception_guided/run4` 执行 pilot 训练，随后进行完整训练和配对评估；任一步失败会停止。Baseline 的 478 样本评估已完成，Proposed 验证结果尚未产生。

Real-checkpoint preflight passed: exact zero-gate solver parity, correct gradients and frozen base, 200-step real-sample overfit from 0.00150332 to 0.000106373. Training-only planner peak was 3.34 GiB, frozen-feature GPU peak 13.99 GiB, fixed-sample throughput 9.52 steps/s. These do not measure full online training throughput. The automatic training/evaluation pipeline is running; no RFS improvement is claimed. The original native-BF16 VLM cache and native-BF16 solver were also compared against the shared-prefill/zero-gated implementation with exactly zero error.

Two implementation/environment failures were identified and fixed before scaling: the frozen BEV head needs explicit BF16 without autocast, and this host advertises CUDA P2P but direct GPU1→GPU0 copies return zeros. CPU-staged transfers reproduce source tensors exactly. The earlier run3 loss decrease used corrupted copied context and is **invalid**, retained only as failure evidence. Run4 uses verified CPU-staged context and passed all checks. No system P2P settings were changed.

Artifacts / 已保存证据:

- [results/tests.json](results/tests.json), [test log](results/tests.log): eight passing checks, including a real two-GPU transfer regression. Earlier CPU-only checks are retained separately.
- [results/parameter_counts.json](results/parameter_counts.json): actual released-architecture parameter counts, calculated on the meta device.
- [results/data_audit.json](results/data_audit.json): existing E2E split census and disjointness.
- [results/calibration_check.json](results/calibration_check.json): calibration parsed from a real E2E validation TFRecord.
- [results/environment.json](results/environment.json): real hardware status; unmeasured metrics are null.
- [results/real_preflight.json](results/real_preflight.json): successful real-weight, real-E2E preflight.
- [results/cross_gpu_transfer.json](results/cross_gpu_transfer.json): reproducible failed direct P2P copy and exact staged-copy workaround.
- [results/original_prefill_parity.json](results/original_prefill_parity.json): original native-BF16 VLM cache parity, exact on one training and one validation scene.
- [results/original_solver_parity.json](results/original_solver_parity.json): original native-BF16 solver vs proposed autocast solver, 16 candidates × 10 steps, zero difference.
- [results/verified_real_features.json](results/verified_real_features.json): nonzero raw BEV and all eight KV shapes verified after transfer.
- `outputs/perception_guided/run4/source_snapshot/`: exact original and proposed source/config snapshot, with SHA256 manifest; no model-weight duplication.
- Live status: `outputs/perception_guided/run4/pipeline_status.json`; log: `outputs/perception_guided/run4/pipeline.log`.
- `outputs/perception_guided/online_train/manifest.json` and `online_val/manifest.json`: prepared full available split manifests, checkpoint hashes and original data paths; no full-size tensor caches were written.

Original tracked code, world-model/Anchor code, weights, datasets and prior outputs were not edited. Existing uncommitted changes elsewhere were preserved. Runtime code does not import either research experiment.

原版代码、世界模型、Anchor、权重、数据及旧结果均未修改；保留了开始本任务时已存在的未提交修改。新包不依赖世界模型或 Anchor 实现。


### Measured baseline / 已完成的原版对照

478 validation samples, direct planning, seed=42, 16 candidates, 10 Euler steps; candidate 0 is the primary prediction.

| Model | RFS | ADE (m) | FDE (m) | Oracle RFS | DDv2 diversity (%) | Trainable parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Qwen-Drive-RL | 8.392777 | 1.254222 | 3.179538 | 8.480126 | 3.527516 | 0 |
| Proposed | pending / 待验证 | pending | pending | pending | pending | 21,263,364 |

Full per-scene output: `outputs/perception_guided/run4/baseline_early/baseline.json`. Cached planner latency was 692 ms per scene for 16 candidates, measured concurrently with cache production; this is not the definitive complete-inference latency benchmark. Baseline/proposed final paired scoring and the warmed online latency benchmark are automatic later stages of the running pipeline.

## Source audit / 实际架构核查

| Component / 部件 | Actual source interface / 实际接口 |
| --- | --- |
| Shared BEV | `src/qwen_drive_perception/perception_transformer.py::get_bev_features`, returned by `head(..., latent_only=True)['bev_embed']` before all task output decoders |
| Shape / 形状 | `[B,40000,256]`, reshape `[B,200,200,256]`; rows Y, columns X |
| Coordinates / 坐标 | current ego; X forward, Y left, Z up; X/Y `[-51.2,51.2]` m, 0.512 m cells; encoder projection Z `[-5,5.4]` m |
| Branches / 感知分支 | detection directly reads BEV; map reads its 2D reshape; OCC reshapes/crops it and additionally fuses the UVTR volume. Shared BEV is real, but is not the entire OCC branch input |
| Planner | `src/qwen_drive/planning_expert.py`: 32 layers, hidden=1024, 16 query heads, 4 KV heads, head_dim=256 |
| Original attention | joint attention over VLM cache + trajectory K/V, not replaced; fused **`qkv_proj`** includes query output gates, plus **`o_proj`** |
| Cache / 缓存 | eight full-attention VLM caches; one shared by four consecutive planner layers; `[1,S,4,256]` each K/V |
| Output / 输出 | 50 points at 10 Hz, `(x,y,heading)` in current ego coordinates |
| Loading / 权重 | `QwenDriveForPlanning.from_pretrained(root, planner=root/'planner-rl')`; planner `model.safetensors`, strict loading before adapter insertion |
| Original trainer / 原训练接口 | repository releases inference, not a native `forward(labels=...)` planning trainer; Anchor's regression training is not reused |

原感知 `infer` 自行调用 VLM，使用 `use_cache=False`，并默认对 latent 做压缩和转 NumPy，不能原样作为本实验接口。它还假设当前相机在末尾；规划输入实际按 view-major 排列。新接口按 `[3,7,11]` 提取三路当前图像（四帧/相机），处理各图像不同的历史分辨率，保持原规划预处理，不输入未来图像。

The new extractor hooks the ViT patch merger and requests VLM hidden states and KV cache in **one** direct-planning prefill. It preserves the released perception tap's explicit language-model final norm and merger norm. Current-camera slices are selected by actual image token counts, rather than by taking the trailing image tokens. Calibration is converted from Waymo camera coordinates to optical coordinates and scaled to each processed current image size. Unequal current-camera grids fail explicitly rather than being silently reshaped. The existing pinhole calibration convention is preserved; no new distortion correction is introduced.

The UVTR implementation has a fixed 896×512 frustum and an implicit default CUDA device. The independent extractor explicitly builds the same pixel/depth sampling grid for the actual current-image resolution on the feature GPU, preserving depth bins, BEV coordinates and all learned weights. No learned feature is spatially resampled. This necessary runtime geometry adaptation was CPU-tested and its GPU encoder path was verified on real E2E training and validation images in run4.

Head weights were released for different camera rigs and fixed 896×512 images; this experiment uses the original Waymo planning image preprocessing and three front cameras. Cross-rig/resolution transfer is an unvalidated limitation, not a claimed pretrained Waymo perception result. The transformer source docstring's “10.4 cm” comment is inconsistent with its actual constants: the implemented XY cell size is **51.2 cm**.

感知权重跨相机配置、分辨率迁移尚待真实验证。这里的数据集始终是 Waymo **E2E**，不是名为 Waymo Perception 的数据集。

## Proposed model / 指定模型

`GuidedConfig.enabled` defaults to false; [configs/proposed.json](configs/proposed.json) explicitly enables the proposed model. Baseline is the released expert, with no injected modules.

1. Keep the **raw** 40,000×256 encoder latent. No output decoding, pooling, channel compression, autoencoder or extra rasterization.
2. Adapter: linear 256→1024, learned projection of normalized 2D cell-center coordinates, LayerNorm. All 40,000 positions remain spatial tokens.
3. Insert a separate 8-head BEV cross attention **after** original blocks 3/11/19/27 (zero-based; layers 4/12/20/28). These are uniformly spaced midpoints of four groups of eight layers.
4. Query comes from the **trajectory hidden states** after each selected original block. K/V come only from current BEV tokens. Spatial attention is unmasked and noncausal; every grid cell is a real token, so no padding mask is required. VLM joint attention remains unchanged.
5. Fusion: `hidden + tanh(gate) * cross_attention`; scalar gate per insertion starts at zero.
6. LoRA targets only original `qkv_proj` and `o_proj` in all 32 blocks: rank 8, alpha 16, dropout 0.05; B initialized to zero. Fused qkv also includes the original query gates. No nonexistent separate q/k/v layers or MLP projections are targeted.

冻结 Vision/VLM、整个 BEV Head、Planning Expert 所有原始参数。仅训练 Adapter、四组独立 Cross Attention、四个 Gate 和 LoRA。参数数量：**21,263,364** 可训练，其中 LoRA 4,194,304、Adapter 267,264、Cross Attention/归一化/Gate 16,801,796。

Only the new modules and LoRA are trainable. BEV adapter tokens are computed once per scene per sampling call and reused across all Euler steps and trajectory candidates. No mutable per-scene hooks or model-global conditioning tensors are used by the planner.

## Loss / 训练目标

核查代码接口后，依据本地官方技术报告 `papers/Qwen-Drive-1.0.pdf` 第 5–6 页式 7–8 实现原目标。原仓库没有发布官方训练器，不能声称与未发布训练实现逐位一致。

The published objective is implemented in `objective.py`, preserving clean-endpoint parameterization:

```text
scale = [165 m, 25 m, 1.5703125 rad]
tau0 ~ Normal(0, I)
tilde_t ~ Beta(1.5, 1.0); t = min(tilde_t, 0.9)
tau_t = (1-t) * tau0 + t * tau1
v_hat = (predicted_clean_endpoint - tau_t) / (1-t)
L_fm = mean((v_hat - (tau1 - tau0))**2)
L = L_fm + 2e-4 * Huber(diff(endpoint), diff(target))
         + 2e-5 * Huber(diff2(endpoint), diff2(target))
```

History uses the existing `normalize_history`; future labels use `normalize_trajectory`, including heading wrapping. Temporal penalties above belong to the original objective; no perception, reconstruction, world-model, or RL loss is added. The report does **not** disclose Huber delta; this implementation explicitly uses PyTorch Huber delta=1. Exact parity on that unpublished detail remains unverified. It is not ordinary endpoint regression: the squared error compares **induced flow velocities**, with the original remaining-time weighting.

Inference remains the original Euler solver, default 10 steps and remaining-time floor 0.1. Candidate k uses seed `42+k`.

## Data / 数据划分

Only existing Waymo Open Dataset E2E preprocessing and coordinates are used:

| Split | Available prepared samples | Unique scenes | Use |
| --- | ---: | ---: | --- |
| Training | 37,643 | 2,037 | SFT only; no rater labels |
| Validation | 478 | 477 | RFS evaluation and best checkpoint selection; all have rater labels |
| Test | not opened / 未读取 | — | sealed / 封存 |

The training index covers all 263 available raw training shards. These counts describe existing prepared windows, not a claim that every possible raw frame is a training sample. The established preprocessing's frame sampling/filtering is retained. Scene sets are disjoint. Cache builders accept only `training`/`val` and verify shard prefixes. Training rejects overlap, missing labels and invalid future masks. Future GT is only a loss/evaluation target; feature extraction receives only camera/history/navigation/ego inputs.

## Checks and execution / 检查与运行

```bash
cd /home/fractal/qwen-drive
export PYTHONPATH="$PWD/src:$PWD/research/perception_guided/src"
export WAYMO_OPEN_DATASET_SRC="$PWD/third_party/waymo-open-dataset/src"
QD_GUIDED_PY=/home/fractal/miniconda3/envs/qwen-drive/bin/python
"$QD_GUIDED_PY" -m unittest discover -s research/perception_guided/tests -v
```

CPU checks cover FP32 zero-gate exact 10-step solver parity and disabled mode, gradient/freeze checks over multiple optimizer steps with gradient checkpointing, fixed-draw overfitting, trainable checkpoint round-trip, flow equations, XY layout, and a mocked **single-prefill** current-image extraction. BF16 CPU autocast solver parity was separately checked with zero maximum difference. **Real released-weight parity, actual encoder extraction, real-sample overfitting and gradient/freeze checks additionally passed in run4. Warmed complete-inference benchmarks and validation RFS remain pending.**

零门控时 Adapter/Cross Attention 权重的梯度必然为零；LoRA B 为零时 A 的梯度也为零。测试先验证 Gate 和 B 更新，再验证后续步骤所有可训练参数获得非零梯度，不能把初始化第一步的零梯度误判成断链。

Use the already prepared online manifests with the two-GPU pipeline in a GPU-enabled execution context:

```bash
bash research/perception_guided/run.sh
# Another fresh output directory:
QD_GUIDED_OUT=outputs/perception_guided/run2 bash research/perception_guided/run.sh
```

The script stops at any failure. The active run4 was continued using `continue_pipeline.py` after its successful preflight, with bounded pilot/validation caches, one pilot validation at step 200, and full validation every 1,000 steps. For a new run, the shell script runs **real-data preflight → bounded caching → 64-sample pilot → all available training samples → matched baseline/proposed comparison → complete-inference latency benchmark**. Preflight requires exact zero-gate solver parity, finite gradients, frozen base, nonzero gradients after gating opens, and at least 20% reduction in a fixed real-sample training objective. This overfitting check uses a fixed noise/time draw to diagnose the chain, not to estimate generalization. Pilot/full choose `best.pt` strictly by validation **RFS**. Full stage runs at least one full available-data epoch, continuing from the pilot's best adapter/optimizer. `last.pt` is saved too; no claim of exact mid-epoch replay is made. Output directories must be fresh.

Defaults: BF16 autocast for VLM/planner; explicit BF16 without autocast for the frozen BEV head (its native scatter kernels require matching storage dtypes), FP32 new weights/LoRA, AdamW, LR=1e-5, weight decay=0.01, clip norm=1, gradient accumulation=8, gradient checkpointing, one scene per microbatch, seed=42, 16 candidates, 10 Euler steps. Frozen VLM/perception run on `cuda:1`, planner on `cuda:0`, transferring scene tensors once before planning through an exact CPU bridge because direct P2P copies on this host silently corrupt data. This pipeline is single-process; for **offline caches**, `torchrun --nproc_per_node=2 -m qwen_drive_guided.train ...` additionally supports planner DDP. The real preflight fits the specified 32 GB cards; full online throughput and validation still need the running experiment.

To rebuild manifests (use new output directories):

```bash
"$QD_GUIDED_PY" -m qwen_drive_guided.cache --manifest-only --split training \
  --scenes .waymo_readonly/qwen_drive_prepared/train/scenes.jsonl \
  --image-root .waymo_readonly/qwen_drive_prepared/train \
  --raw-root .waymo_readonly/waymo_e2e/waymo_open_dataset_end_to_end_camera_v_1_0_0 \
  --index .waymo_readonly/qwen_drive_prepared/train/scenes.jsonl.index.json.gz \
  --output outputs/perception_guided/online_train_new
"$QD_GUIDED_PY" -m qwen_drive_guided.cache --manifest-only --split val \
  --scenes outputs/waymo_val/scenes.jsonl --image-root outputs/waymo_val/frames_root \
  --raw-root .waymo_readonly/waymo_e2e/waymo_open_dataset_end_to_end_camera_v_1_0_0 \
  --index outputs/waymo_val/scenes.jsonl.index.json.gz \
  --output outputs/perception_guided/online_val_new
```

Remove `--manifest-only` and add `--limit 8 --device cuda:0` for a small offline cache. Do not cache the full dataset without a disk budget: one raw BF16 BEV alone is about 19.5 MiB, while VLM KV adds substantial storage. The online path holds one scene's frozen features at a time and needs no full-dataset KV storage. The active pipeline additionally caches just 64 pilot training samples and all 478 validation samples (~67 GiB at observed ~126 MiB/sample), within a 100 GiB free-disk reserve. Full training streams the remaining training samples. Cached scoring reports planner latency; a separate eight-scene matched online benchmark records complete inference latency.

## Evaluation / 评估协议

Only compare **Original Qwen-Drive-RL** and **Proposed**. The compare command loads exactly the same validation manifest, seeds, direct-planning mode, Euler steps and candidate count. No ablation or extra model is added.

- RFS/ADE/FDE use candidate 0, selected without labels; Oracle RFS is the best actual candidate RFS and is explicitly separate.
- ADE/FDE use existing trajectory conversion. `official_4hz_grid=False` preserves the repository's released normalized-index evaluation convention for both models.
- DDv2 diversity is the existing experiment's pairwise-XY/mean-distance-from-ego definition, clipped to [0,1], reported as a percentage.
- Official Waymo RFS code under `third_party/waymo-open-dataset/src` must import successfully; no substitute score is used.
- Online comparison times preprocessing, VLM, optional perception, transfer and planning, plus separately the planner. Baseline online inference runs VLM **without perception**. Each model receives a warmup. `benchmark_latency.py` forces actual online extraction on eight matched validation scenes even when scoring caches are available. Peaks are reported separately for planner and feature GPUs. Offline mode reports planner latency and leaves total inference latency null.
- Per-scene RFS, paired RFS difference, trainable count, checkpoint/config/data hashes, training loss/timing, validation metrics and best/last trainable checkpoints are saved independently under the new run directory.

Validation participates in checkpoint selection and is not a sealed generalization test. No conclusion about improved RFS is available until real training and this paired evaluation succeed. Hyperparameter/model variants are not part of this experiment.

验证集用于选权重，因此最终报告必须标明这是 Validation 比较。当前尚无真实模型结果，不能宣称空间感知或 RFS 已提升。

## Baseline comparability / 原版数字的口径核查

The local direct-planning baseline RFS 8.3928 is below the official reported validation RFS 8.45. It is a rerun of the original RL weights, not the proposed trained model. The official ADE columns are ADE@3s=0.62 and ADE@5s=1.27; the 3.1795 figure in this experiment is FDE@5s and must not be compared to official ADE@5s.

Existing `outputs/waymo_val/rl_1sample.jsonl` contains reasoning in all 478 records. Rescoring that SAME old prediction file gives RFS 8.430132 on normalized-index resampling, versus the saved 8.443186 on absolute-timestamp resampling. Current experiment uses direct planning and normalized-index resampling. Grid choice explains part of the gap; the remaining difference has not been causally isolated across reasoning, seeds and other historical inference parameters. Both current model groups retain exactly the same fixed protocol. See `results/baseline_protocol_audit.json`.

本地 8.3928 应标为“原版 QD-RL、本地 Direct Planning 重测”，不能写成官方 8.45 已被精确复现，也不是 Proposed 模型退化的证据。
