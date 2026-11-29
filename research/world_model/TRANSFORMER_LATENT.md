# Transformer 对象 latent 世界模型 / Transformer Object Latent World Model

预测器采用 Transformer Encoder–Decoder。历史对象框经已有对象编码器得到四个 latent token，加入历史时间编码和运动条件。Encoder 提取历史特征，Decoder 用 1、2、3、5 秒的未来查询预测 latent 和标注有效性。未来查询使用因果注意力，因此后面的查询可以利用前面查询的隐状态。未来真值仅用于训练损失。

The predictor uses a Transformer encoder–decoder. The existing object encoder produces four historical latent tokens, augmented with timestamps and motion context. The decoder predicts latents and annotation validity for 1, 2, 3, and 5 seconds. Causal self-attention lets later future queries use earlier query representations. Future ground truth enters the loss only.

对象编码器与框解码器沿用小型 MLP。先在训练场景上重建历史和未来框状态，再冻结 AE，训练 Transformer。每个对象独立进行时间注意力，物体之间的交互需要后续增加场景注意力。该模型输出对象 latent 和框。

The object encoder and box decoder retain the small MLP autoencoder. It first reconstructs historical and future box states from training scenes, then remains frozen during Transformer training. Temporal attention operates independently for each object. Scene attention is a further extension for object interactions. Outputs are object latents and boxes.

## Loss / 训练目标

四个时域等权平均。每个时域的损失为归一化 latent Smooth L1，加解码框中心、朝向、尺寸与标注有效性损失。框几何和 latent 误差按框面积平方根加权，仅对未来标注有效的对象计算。有效性使用所有当前对象的 BCE。

The loss averages equally over four horizons. Each horizon combines normalized latent Smooth L1 with decoded center, heading, size, and annotation-validity losses. Geometry and latent errors use square-root box-area weights and valid future annotations. Validity BCE covers all current query objects.

## 数据与评测 / Data and Evaluation

复用 Motion 的 16 帧因果关联缓存，预测器读 −1.5、−1、−0.5、0 秒四个对象状态，输入范围为 120×60 米。多时域标签按相同场景、锚点和当前框进行唯一匹配，核对类别及 1 秒标签，避免直接按不同对象缓存的行号拼接。

The model reuses the causal 16-frame Motion association cache. Predictor timestamps are −1.5, −1, −0.5, and 0 seconds within a 120×60 m input area. Multi-horizon labels are joined by scene, anchor, and uniquely matched current box, with category and one-second target checks.

每个时域在日志未来自车坐标中评估完整未来标注对象的框占用 IoU，并报告同条件 GT 速度 CV。使用原固定开发场景选择四时域平均 IoU 最好的权重，随后才评测保留集。这个单日志自车位姿协议和原 1 秒三候选协议存在差异，跨协议分数需要区分。历史输入与未来监督均为 Motion 标注框。

Each horizon reports full future-population box-footprint IoU and a GT-velocity CV baseline in the logged future ego frame. The fixed development scenes select the checkpoint by mean four-horizon IoU. Holdout evaluation follows selection. This single logged-pose protocol differs from the original one-second three-candidate protocol. Inputs and targets are Motion annotations.

## 运行 / Run

从仓库根目录运行。正式训练需可用的 CUDA 环境。CPU smoke 只验证数据配对、反向传播、选模和评测流程。

Run from the repository root. Full training requires a working CUDA environment. A CPU smoke run checks label matching, backpropagation, checkpoint selection, and evaluation.

```bash
export PYTHONPATH=src:research/world_model/src:tools/waymo_e2e
python -m qwen_drive_world_model.train_transformer_latent \
  --output outputs/world_model/transformer_latent_multi_horizon \
  --device cuda:0 --ae-steps 2000 --steps 3000 --eval-every 300 --batch-size 512

python -m qwen_drive_world_model.train_transformer_latent \
  --output outputs/world_model/transformer_latent_smoke \
  --device cpu --smoke --ae-steps 2 --steps 2 --eval-every 1 --batch-size 32
```

代码见 [Transformer](src/qwen_drive_world_model/transformer_latent_motion.py)和[训练入口](src/qwen_drive_world_model/train_transformer_latent.py)。

See the [Transformer](src/qwen_drive_world_model/transformer_latent_motion.py) and [training entry point](src/qwen_drive_world_model/train_transformer_latent.py).

五个保留场景的英文对比图按“历史输入、GT、预测”三行展示，包含 1、2、3、5 秒。见 [PDF](../../outputs/world_model/transformer_latent_multi_horizon/gt_comparisons/comparison.pdf) 和[场景与逐图指标](../../outputs/world_model/transformer_latent_multi_horizon/gt_comparisons/index.json)。

English comparison figures show history inputs, ground truth, and predictions in three rows for five held-out scenes, at 1, 2, 3, and 5 seconds. See the [PDF](../../outputs/world_model/transformer_latent_multi_horizon/gt_comparisons/comparison.pdf) and [scene and figure metrics](../../outputs/world_model/transformer_latent_multi_horizon/gt_comparisons/index.json).

```bash
PYTHONPATH=src:research/world_model/src:tools/waymo_e2e \
python -m qwen_drive_world_model.multi_horizon.visualize_transformer_latent \
  --output outputs/world_model/transformer_latent_multi_horizon/gt_comparisons
```

重新生成时使用新的输出目录。

Use a new output directory when regenerating the figures.

## 首轮结果 / First Training Run

单种子 seed 43，AE 预训练 2,000 步、Transformer 训练 3,000 步。6,492 个训练窗口、428 个开发窗口，128 个保留场景的 512 个窗口。按开发集四时域平均 IoU 选中第 2,700 步。

Seed 43 used 2,000 AE updates and 3,000 Transformer updates, with 6,492 training windows, 428 development windows, and 512 holdout windows from 128 scenes. Development mean IoU selected step 2,700.

| 时域 / Horizon | Transformer holdout IoU | GT-velocity CV |
|---|---:|---:|
| 1 s | 0.8607 | 0.8441 |
| 2 s | 0.7147 | 0.6298 |
| 3 s | 0.5679 | 0.4926 |
| 5 s | 0.4017 | 0.3858 |

这是单种子初步结果。评测使用日志未来自车坐标，原 0.8738 使用三候选坐标协议与两种子平均，需要统一协议才能作结构对比。

These are initial single-seed results. Evaluation uses logged future ego poses. The earlier 0.8738 used three candidate frames and two seeds, so architecture comparisons require a matched protocol.

[原始指标 / Metrics](../../outputs/world_model/transformer_latent_multi_horizon/metrics.json) · [权重 / Checkpoint](../../outputs/world_model/transformer_latent_multi_horizon/best.pt)


当前 BEV 对象查询接入见 [adapter](BEV_OBJECT_ADAPTER.md)。旧目录已清理；Motion 数据迁移到 `motion_pretrain_data/{development_dense,holdout_dense,instances_train,instances_holdout,targets_train,targets_holdout}`，预训练权重未改变。

See the adapter document for current visual integration. Motion input arrays moved to the listed neutral directories without changing the pretrained checkpoint.
