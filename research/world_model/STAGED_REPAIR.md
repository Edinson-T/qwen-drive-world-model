# 阶段式修复记录 / Gated repair report

当前停在 **Stage 2：几何读出通过，时间对应未通过**。Stage 3/4 没有启动，本轮 WM 梯度更新次数为零。所有旧实验、失败候选和权重保留。

Current status: **Stage 2, geometry accepted but temporal correspondence rejected**. Stages3/4 were not started; there were zero WM training updates in this task. Existing experiments and failed candidates remain intact.

## 数据、模型与门槛 / Data, models and gates

复用上一轮200×200缓存、64个训练场景的640窗口、4个开发及8个保留窗口；不移动场景。Perception真实激光框提供监督，非QD未来伪标签。所有当前/过去/真实未来图像都只用于感知/表示重建，不进行未来预测训练。

Reuse native200² caches,640 windows from64 training scenes,4 development and8 research-held-out windows with unchanged scene assignments. Supervision is real Perception laser labels, not predicted QD boxes. Actual future images are representation-reconstruction inputs/targets, not evidence of future forecasting.

Stage1预设门槛：相同4个开发窗口，当前框占用IoU不低于完整200²的native检测链。双方使用相同3类条件softmax、候选阈值0.15/0.3/0.5、60×30m ROI及0.6m框占用评测；不是官方mAP。native基线含之前已选定的五相机最后分类/回归分支。它不等于原发布模型的七类sigmoid/top-K输出策略。

Stage1 gate: current footprint IoU on the same4 development windows must reach the native200 detector. Both use the same3-class conditional-softmax interface, thresholds .15/.3/.5,60×30m ROI and0.6m footprint evaluation. This native baseline includes the previously selected five-camera last branches; it is not the released seven-class sigmoid/top-K policy or official mAP.

Stage2几何门槛：32个真实历史/当前/未来开发图像的几何重建IoU达到同条件native读出，且原4个当前锚点达到Stage1基线。时间门槛在训练前设为：至少10个对象时刻，正确GT身份且中心误差<2m的比例≥80%。GT ID只用于训练监督和诊断配对，不进入对象Attention前向。

Stage2 geometry gate: reconstruct32 real development images at native readout quality and retain the Stage1 current-anchor baseline. The predeclared temporal gate requires at least10 object-time pairs and≥80% correct identity with center error<2m. GT IDs are supervision/diagnostic labels only, never attention-forward inputs.

开发集和研究保留集已经重复使用，不能当作未见过的论文最终测试集。保留集不用于选择本轮检查点；小样本开发集增益也不等于泛化增益。

These repeatedly used development/research-held-out scenes are not an untouched final paper test. Holdout was not used to select checkpoints; small development gains do not establish generalization.

## Stage1：实际修复 / Actual Stage1 repairs

- 恢复原生256×200×200特征到Detection Decoder，当前帧不先warp或降采样。
- 原192个冷启动槽即使使用原生200²局部采样，单独训练当前读出仍未过native门槛；把900查询作为额外memory也未通过，因此不采纳。
- 最终直接恢复完整native900-query Deformable Attention对象提取链，保留预训练的对象特征和内部attention参考位置，不重新丢给192槽重学定位。
- 当前置信度与presence分开验证，避免未经校准的相乘削弱当前检测；负例可见性使用−1/0.5/2m三个高度的支持，未知/不可见框不当负例。

Restore full native200 input, without current-frame resampling. Training the original cold192 slots, with or without additional native-query memory, failed and was rejected. Restore native900-query deformable object extraction instead of relearning localization through192 slots. Current confidence is checked separately from presence, and conservative multiheight visibility avoids a ground-plane-only negative mask. Unknown/invisible labels are ignored.

| Current extraction | Development IoU | Held-out IoU | Accepted? |
| --- | ---: | ---: | --- |
| Native200 baseline | 0.3448 | 0.3180 | Reference |
| Existing B, current-only training6000 steps | 0.3248 | 0.2429 | No |
| B + native-query memory6000 steps | 0.2850 | 0.2585 | No |
| Restored native200 extraction | 0.3448 | 0.3180 | Stage1 restoration |

最后一行是恢复原生接口后的恒等验收，不是训练增益。此时尚未证明128D表示保留几何，必须进入下一项独立探针，不能直接训练WM。

The last row is identity restoration, not learned improvement. It does not certify128D geometry preservation; a separate probe must pass before WM work.

原生900查询的类别无关2m覆盖率（逐场景平均）为97.5%，GT周围重复命中占比73.4%。这些是未筛选候选诊断，不是部署Recall或最终重复检测率。原生当前P/R为0.417/0.400；128D读出为0.458/0.440。完整指标与窗口分解均在JSON。

Unfiltered native-query coverage is97.5%, with73.4% redundant near-GT hits. These are candidate diagnostics, not deployment recall/duplicate rates. Current native P/R is0.417/0.400, versus0.458/0.440 for the128D probe.

652个窗口均检查了8个时间角色不重复，最大时间误差低于60ms，场景划分不交叉；数据审计见`results/staged_latent/data_alignment_audit.json`。

All652 windows have distinct8 time-role records, timestamp error below60ms and disjoint scene splits; see the data audit JSON.

## Stage2：冻结特征几何探针 / Frozen-feature geometry probe

保持native视觉/BEV/对象Decoder冻结。沿用B的rank128线性视觉Feature AE架构，只在训练场景的native视觉查询上重新拟合协方差；没有训练Geometry AE，没有改WM架构。对象token为126个主要视觉分量加2个归一化attention位置标签。这两个标签来自native attention内部参考点，不是最终解码框；没有速度、加速度或CV输入。

Freeze native image/BEV/object decoding. Refit B's existing rank128 linear visual-feature AE on training native-query features only. No Geometry AE or WM architecture was introduced. Object tokens contain126 leading visual components plus2 normalized internal-attention position tags, not final decoded boxes. There are no velocity/acceleration/CV inputs.

旧B框头绑定192槽锚点，不能直接读取900个native token。因此使用同规模轻量两层MLP读出中心、尺寸、朝向及类别，并独立监督presence。位置残差不再有±4m限制。只训练读出750步就通过几何门槛，无需为当前几何解冻共享BEV Encoder。

The old head was tied to192 anchors. A lightweight two-layer MLP readout supports900 native tokens, with center/size/yaw/class and supervised presence. Center residuals have no±4m cap.750 readout-only updates passed geometry gates, without unfreezing the shared BEV encoder.

| Geometry reconstruction | Native development | Probe development | Native holdout | Probe holdout |
| --- | ---: | ---: | ---: | ---: |
| Original current anchors (4/8) | 0.3448 | 0.3719 | 0.3180 | 0.3150 |
| Actual historical/current/future images (32/64) | 0.2954 | 0.3272 | 0.3276 | 0.3227 |

开发集提高，但保留集略低，不能宣称普遍提升。可确认的是：冻结的视觉查询压成128D后仍包含足够几何信息，原先低分不能全部归因于冻结AE或共享BEV完全没有信息。

Development improves, holdout is slightly lower: there is no established general gain. Frozen native visual queries still support useful128D geometry reconstruction; poor prior forecasts cannot all be blamed on a frozen AE or absence of shared-BEV information.

共同坐标检查：用实测完整位姿和真实3D框变换GT；BEV在200²上按z=0平面对齐后再进入native Decoder，不降到100²/20²。对齐teacher重建IoU为0.3242，同输入native读出为0.2678。未来位姿只用于teacher/标签，不作为未来预测输入。这仍是实际图像重建，不是预测成绩。

Coordinate audit uses measured poses/full3D GT transforms and planar z=0 feature alignment at200². Aligned-teacher reconstruction IoU is .3242 versus .2678 for the same-input native readout. Future poses are teacher/label-only. These are actual-image reconstruction scores, not forecasts.

离线缓存不支持共享BEV Encoder反传。本轮没有声称做了共享Encoder微调；该昂贵步骤暂未必要，因为冻结特征的几何探针已经通过。

Offline caches do not support shared-BEV backpropagation. No shared-encoder fine-tuning is claimed; frozen-feature geometry already passed.

## 时间对应：未修复到验收水平 / Temporal correspondence remains below gate

重要诊断修正：Hungarian选中的query编号是否相同，不等于对象身份正确率。同对象有重复query，匹配编号可以变化而对象仍正确。最初43%/26%的代理统计不能直接当身份准确率。已经增加回归测试，并按实际GT身份及2m中心误差重新验收。

Important correction: equality of Hungarian-selected query indices is not identity accuracy. Duplicate queries can change the selected index while still covering the same object. Earlier43%/26% proxy rates must not be interpreted as tracking accuracy. A regression test now covers this distinction.

同一116个GT配对对象时刻：

| Past reconstruction method | Identity correct AND center<2m | Gate |
| --- | ---: | --- |
| Exact Hungarian query-index equality (invalid accuracy proxy) | 25.0% | Not an identity metric |
| Same native slot, actual object test | 64.7% | Fail |
| Existing B objectAttention, past-only reconstruction | 53.4% | Fail |
| Multi-positive object-ID Attention supervision | 47.4% | Fail |
| Joint objectAttention + Geometry Head, current-IoU guard | 47.4% | Fail |
| Predeclared threshold | 80.0% | — |

只训练已有Object Attention/FFN，未设计新WM或AE。身份监督允许一个对象的多个query作为正例，避免强迫拟合任意单个重复query；联合读出也守住当前IoU门槛。所有候选均未通过，因此都不替换已接受的瞬时几何读出。

Only existing objectAttention/FFN and readouts were trained, with no new WM/AE. Multi-positive supervision avoids arbitrary single-query targets. Joint readout training retains a current-IoU guard. None passed; no temporal candidate replaces the accepted instantaneous geometry probe.

低成本误差分离：Attention最强key指向正确对象为74/116=63.8%，但分配给正确对象的总权重仅约25%–26%；软混合后的几何读出更差。说明问题不只是最终框头，也包括特征对应与跨对象混合。联合框头未解决，不应继续将混合错误送入WM。

The strongest attention key is correct in74/116 cases, but correct-object probability mass is only about25%–26%. Mixed-token geometry is worse. Correspondence and cross-object mixing, not merely the box readout, are limiting. Joint head tuning did not fix them.

## 动态/静态审计 / Dynamic/static audit

正式分组采用GT位移除以实测时间差：动态>1m/s，静态<0.25m/s，中间组单列。GT速度仅用于诊断，不输入模型。较早日志按位移>1m划分的28.6%不与下表混用。

Use measured-time GT speed: dynamic>1m/s, static<.25m/s, intermediate separately. GT speed is diagnostic-only. Earlier displacement-based28.6% is not mixed with this speed-based table.

| Method | Dynamic correct (>1m/s,25 pairs) | Static correct (<.25m/s,85 pairs) | Dynamic teacher / extracted latent RMS | Static teacher / extracted latent RMS |
| --- | ---: | ---: | --- | --- |
| Native same-slot | 44.0% | 71.8% | 1.194 / 1.575 | 1.139 / 1.040 |
| Learned objectAttention | 64.0% | 50.6% | 1.194 / 0.878 | 1.139 / 0.832 |
| Multi-positive identity | 60.0% | 42.4% | 1.194 / 0.865 | 1.139 / 0.788 |
| Joint GeometryHead | 60.0% | 43.5% | 1.194 / 0.907 | 1.139 / 0.861 |

学习式Attention把动态组从44%提高到64%，但静态从71.8%降到50.6%，整体未达标，不能采纳。25个动态配对仍是很小的诊断样本。

Learned attention improves the dynamic subset from44% to64%, but static falls from71.8% to50.6%; the overall gate fails.25 dynamic pairs remain a small diagnostic sample.


完整数字见 `results/staged_latent/stage2_motion_audit.json`。这里predicted latent指读取真实历史图像的Object Attention输出，不是未来WM预测。Teacher的动态和静态feature差异都较大，不能把非零方差当作有效运动监督；需同时看身份与几何。

See the JSON for complete numbers. Predicted latent here means historical-image object extraction, not future-WM prediction. Nonzero teacher variance is not proof of useful motion information; inspect identity and geometry together.

## 门禁结论与复现 / Gate decision and reproduction

**Stage2整体未通过。Stage3过拟合/时间编码/delta/Persistence/CV实验及Stage4正式WM训练均未启动。** 因此本轮新future-IoU、matched-future-IoU、future Persistence/CV指标为未执行，不能用真实未来图像的重建分数替代。

**Stage2 fails overall. Stage3 overfit/time/delta/Persistence/CV tests and Stage4 formal WM training were not started.** New forecast/matched-forecast/baseline scores are not available; actual-future-image reconstruction must not be substituted.

本轮已修复输入压缩/冷启动对象提取造成的退化，并验证视觉token能读出几何；尚未修复的是可靠的时序实例对应。没有干净的时序表示之前，不能把旧B/C时间近恒定单独归咎于WM，更不应继续训练未来预测来掩盖问题。

Native extraction and geometry are restored; reliable temporal instance correspondence remains unresolved. Until that is clean, old B/C temporal invariance cannot be attributed solely to the WM, and more future training would obscure the input failure.

从仓库根目录运行；已存在的run会拒绝覆盖。下列是本轮实际入口，不是要求把失败候选重新全部跑一遍。

Run from repository root. Existing runs refuse overwrite. These reproduce the actual stages; there is no need to rerun all rejected candidates.

```bash
# Stage1 reference/current-only check (generates the native reference file).
CUDA_VISIBLE_DEVICES=0 research/perception/run.sh qwen_drive_world_model.visual_latent.stages 1 --steps 6000
# Cache native visual queries, then restore the native extraction contract.
CUDA_VISIBLE_DEVICES=1 research/perception/run.sh qwen_drive_world_model.visual_latent.stages cache
# Optional rejected memory experiment, retained for the complete audit/report.
CUDA_VISIBLE_DEVICES=0 research/perception/run.sh qwen_drive_world_model.visual_latent.stages 1 --steps 6000 --native-memory --run-name stage1_native_memory
CUDA_VISIBLE_DEVICES=0 research/perception/run.sh qwen_drive_world_model.visual_latent.stages_native restore
# Stage2 checks Stage1's accepted gate before it can run.
CUDA_VISIBLE_DEVICES=0 research/perception/run.sh qwen_drive_world_model.visual_latent.stages_native 2 --steps 4000 --joint-steps 4000
CUDA_VISIBLE_DEVICES=1 research/perception/run.sh qwen_drive_world_model.visual_latent.stages_native verify
# No downsampled input to the native decoder.
CUDA_VISIBLE_DEVICES=1 research/perception/run.sh qwen_drive_world_model.visual_latent.stages_temporal cache --split development
CUDA_VISIBLE_DEVICES=1 research/perception/run.sh qwen_drive_world_model.visual_latent.stages_temporal cache --split train --history-only
CUDA_VISIBLE_DEVICES=1 research/perception/run.sh qwen_drive_world_model.visual_latent.stages_temporal audit
# Past-only association; no WM forward or future prediction loss.
CUDA_VISIBLE_DEVICES=0 research/perception/run.sh qwen_drive_world_model.visual_latent.stages_association --steps 3000
CUDA_VISIBLE_DEVICES=0 research/perception/run.sh qwen_drive_world_model.visual_latent.stages_association --steps 3000 --identity-supervision --run-name stage2_association_identity
CUDA_VISIBLE_DEVICES=0 research/perception/run.sh qwen_drive_world_model.visual_latent.stages_association --steps 3000 --identity-supervision --joint-geometry --resume-association outputs/world_model/staged_latent/stage2_association_identity/best.pt --run-name stage2_association_joint
# Diagnostic figures/JSON; Stage3 is rejected by the stage gate.
CUDA_VISIBLE_DEVICES=1 research/perception/run.sh qwen_drive_world_model.visual_latent.stages_slot_audit
CUDA_VISIBLE_DEVICES=1 research/perception/run.sh qwen_drive_world_model.visual_latent.stages_attention_audit
CUDA_VISIBLE_DEVICES=1 research/perception/run.sh qwen_drive_world_model.visual_latent.stages_motion_audit
CUDA_VISIBLE_DEVICES=1 research/perception/run.sh qwen_drive_world_model.visual_latent.stages_report
```

主要文件 / Main artifacts:

- Accepted geometry readout: `outputs/world_model/staged_latent/stage2_geometry/accepted.pt`.
- Gate/status: `outputs/world_model/staged_latent/stage_status.json`.
- Small JSON for GitHub/cloud review: `research/world_model/results/staged_latent/`.
- English figures: `outputs/world_model/staged_latent/figures/current_geometry.png`, `identity_gate.png`.
- Sources: `src/qwen_drive_world_model/visual_latent/stages*.py`.

原始QD、Motion预训练和旧A/B/C权重均未覆盖；没有Git推送、Critic、RFS或Action Conditioning。本轮的28项测试包括门禁拒绝、当前分支等价/不调用WM，以及重复query不等于身份错配的回归检查。

Original QD, Motion and A/B/C weights were not overwritten. No Git push, Critic, RFS or action conditioning.28 tests include gate rejection, current-branch equivalence/no WM call and duplicate-query identity regression.

## Stage 2 补充诊断 / Stage 2 follow-up

复用四个开发窗口和原 Attention 权重。116 个时刻有配对视觉 token，其中动态 25、静态 85、中间速度 6。以当前已配对且历史仍有 GT 的 126 个对象时刻为分母，原始候选配对覆盖为 116/126。下表候选覆盖以 116 为分母，允许同一 GT 的重复 query。空间方法的覆盖指四个最高分候选中存在正确对象，最终只选择首个。误差为全部配对的平均中心误差。

The frozen comparison uses four development windows and 116 paired object times, including 25 dynamic, 85 static and six intermediate samples. Native pairing covers 116 of 126 object times with a current match and an available past GT. Table coverage is conditional on the 116 pairs and accepts duplicate queries for the same object. Spatial coverage checks the top four candidates, with only the highest-scoring token selected. Center error is averaged over all pairs.

| Method | Overall identity | Dynamic | Static | Candidate coverage | Center error (m) | Paired latent RMS |
|---|---:|---:|---:|---:|---:|---:|
| Original soft | 53.4% | 64.0% | 50.6% | 100.0% | 2.372 | .901 |
| Raw top-1 | 63.8% | 60.0% | 64.7% | 63.8% | 2.118 | .802 |
| Per-head top-1 | 25.0% | 24.0% | 25.9% | 80.2% | 3.871 | 1.061 |
| Per-head top-4 | 36.2% | 48.0% | 32.9% | 94.0% | 2.948 | .915 |
| Spatial direct | 69.8% | 64.0% | 71.8% | 90.5% | 1.975 | .768 |
| Spatial adjacent-frame | 73.3% | 80.0% | 69.4% | 92.2% | 1.653 | .742 |

空间关联使用 126D 余弦相似度与按时间缩放的软距离惩罚，在全候选池搜索。逐帧传播保留原始视觉 token。逐头稀疏仍会把各头选中的不同对象混在一起。Latent RMS 对比单个 GT 配对 query，可能受同对象重复 query 影响。整体未过 80%，本轮不启动空间关联训练。四个开发窗口上的结果应先在更多独立开发场景复核。

Spatial association combines 126D cosine similarity with a time-scaled soft spatial penalty over the full candidate bank. Adjacent-frame propagation preserves the selected raw visual token. Per-head sparsity can still mix different objects across heads. Latent RMS uses one GT-paired query as the reference and can penalize other valid queries for the same object. Overall association remains below 80%. We deferred spatial training pending confirmation on more development scenes.

Oracle 在固定的首个开发窗口训练、评估同一窗口，共 400 步。只用标注 ID 选取真实图像产生的历史和未来视觉 token。保持 Geometry Head 冻结，原 Transformer 只用 latent Smooth L1 训练。Persistence 复制当前 token。下表为配对子集 IoU，5 秒仅一个对象。

The Oracle fits and evaluates the first development window for 400 steps. Annotation IDs select historical and future tokens from real image features. The existing Transformer uses latent Smooth L1 and the frozen geometry readout is used for evaluation. Persistence repeats the current token. IoU is restricted to the paired subset, with one object at five seconds.

| Future | Paired objects | Persistence | Oracle WM | Future teacher readout |
|---|---:|---:|---:|---:|
| 1 s | 8 | .333 | .654 | .725 |
| 2 s | 8 | .259 | .669 | .630 |
| 3 s | 5 | .458 | .534 | .500 |
| 5 s | 1 | .000 | .353 | .353 |

Oracle 表明模型可以拟合这一窗口的时序变化，独立场景泛化仍待验证。正式 WM 门槛维持原状。/ The Oracle demonstrates that the model can fit temporal changes on this window. Generalization remains unmeasured, and the production training gate remains unchanged.

```bash
research/perception/run.sh qwen_drive_world_model.visual_latent.stages_followup \
  --output outputs/world_model/staged_latent/followup_repro
```

## 独立场景复核 / Independent scene replication

新增 24 个 Waymo Perception 验证场景，每场景一个窗口，与原 WM 三个划分及现有感知微调清单无重叠。固定原空间规则。524 个当前已配对且有历史标注的对象时刻中，495 个有历史视觉配对，其中动态 114、静态 359、中间速度 22。

The replication uses one window from each of 24 new Waymo Perception validation scenes. They are disjoint from the original WM splits and the available perception fine-tuning manifests. The spatial rules are fixed. Of 524 current-matched object times with historical labels, 495 also have a historical visual match, including 114 dynamic, 359 static and 22 intermediate samples.

| Method | Overall identity | Dynamic | Static | Top-4 coverage | Center error (m) |
|---|---:|---:|---:|---:|---:|
| Spatial direct | 64.4% | 48.2% | 70.8% | 85.3% | 2.15 |
| Spatial adjacent-frame | 69.1% | 49.1% | 76.3% | 87.7% | 1.95 |
| Trained shortlist scorer | 46.3% | 33.3% | 49.9% | 85.9% | 1.91 (accepted only) |

逐帧方法的错误包括 92 个已覆盖但排错的对象时刻、61 个候选未覆盖的时刻。动态子集正好相反，25 个已覆盖但排错、33 个未覆盖。因此只改排序无法覆盖动态对象的主要缺口。用原训练场景训练 400 步的轻量打分头允许多个正候选和拒绝匹配。整体拒绝率 22.8%，动态拒绝率 41.2%。拒绝计为未对应，中心误差只在接受项计算。保留固定空间基线。

Adjacent-frame errors include 92 covered cases ranked incorrectly and 61 cases missing from the shortlist. The dynamic split has 25 covered ranking errors and 33 shortlist misses. A 400-step scorer trained on original training scenes supports multiple positives and a no-match option. Rejection reaches 22.8% overall and 41.2% for dynamic objects. Rejections count as identity failures. Center error is conditional on acceptance for this model. The fixed spatial baseline remains preferred.

跨场景 Oracle 使用原训练场景中的 24 个预选窗口，其中 21 个具备监督，训练 800 步。新开发集有 17/24 个窗口具备完整历史配对和至少一个未来配对。GT ID 仅选取冻结图像特征生成的 token。IoU 汇总配对子集的栅格交集与并集。

The cross-scene Oracle trains for 800 steps on 21 usable windows from 24 preselected original training scenes. Evaluation includes 17 of the 24 new windows with complete historical pairing and at least one future pair. GT IDs select frozen image tokens. Reported IoU pools intersections and unions on paired objects.

| Future | Pairs | WM | Persistence | Future image token readout |
|---|---:|---:|---:|---:|
| 1 s | 125 | .225 | .445 | .560 |
| 2 s | 110 | .216 | .408 | .542 |
| 3 s | 99 | .224 | .412 | .489 |
| 5 s | 69 | .191 | .387 | .498 |

同窗口拟合的改善未能迁移到新场景。独立场景的 teacher 直接读出仍超过 Persistence，说明视觉目标保留了可读出的未来几何。当前训练下，时间变化的泛化仍待解决。未通过正式 Stage 2 门槛。

The same-window fit did not transfer to the new scenes. Future-token readout still exceeds Persistence, showing that the targets retain decodable future geometry. Learning temporal changes that generalize remains unresolved under this budget. The formal Stage 2 gate remains closed.

```bash
root=outputs/world_model/staged_latent/expanded_dev_repro
research/perception/run.sh qwen_drive_world_model.visual_latent.prepare --root "$root" --reference research/world_model/results/staged_latent/expanded_dev/reference.json --windows 1
research/perception/run.sh qwen_drive_world_model.visual_latent.export --root "$root" --workers 1
research/perception/run.sh qwen_drive_world_model.visual_latent.stages_expanded --root "$root"
```

## Oracle 损失对照 / Oracle objective comparison

在 24 个固定验证场景的 17 个可配对窗口上，逐元素验证零初始化 Transformer 的输出等于 Persistence。用原 21 窗口、800 步协议复现历史 Oracle。1 秒时，WM 的视觉 RMS 为 1.262，低于 Persistence 的 1.314，但内部参考点误差升至 3.04 m（Persistence 1.84 m），解码中心误差升至 2.83 m（Persistence 1.48 m）。静态组中心误差从 0.75 m 增至 2.69 m，动态组从 3.79 m 降至 3.33 m。真实未来 teacher 同时作为 latent 误差参考和解码对照，1 秒解码中心仍有 0.86 m 误差。各时刻、动静分组的尺寸和朝向误差见诊断 JSON。

Zero-initialized Transformer outputs were exactly equal to Persistence on all 17 usable windows from the fixed 24 validation scenes. The original 21-window, 800-step Oracle was reproduced. At one second, vision RMS improved from 1.314 to 1.262, but reference-point error increased from 1.84 to 3.04 m and decoded center error from 1.48 to 2.83 m. Static center error rose from 0.75 to 2.69 m while dynamic center error fell from 3.79 to 3.33 m. The real future teacher serves as the latent reference and a readout baseline. Its one-second decoded center error is 0.86 m. The diagnostic JSON includes size and heading errors by horizon and motion group.

同帧内用同类、距标注中心不足 2 m、最近标注相同来识别重复 query，以被选中的 query 作参考。956 个未来重复对的视觉 RMS 为 1.345，内部参考点平均相差 1.80 m，解码中心平均相差 1.58 m。这个离线估计表明同一 GT ID 内仍有明显的目标波动。

Within each frame, duplicate candidates share class and nearest GT and fall within two meters of its center. Relative to the selected query, the 956 future duplicate pairs have visual RMS 1.345, a mean internal reference difference of 1.80 m and mean decoded center difference of 1.58 m. The selected target can vary substantially within a GT identity.

从 640 个旧训练窗口获得 506 个有效窗口和 16,592 个对象未来配对。A/B 共用 seed 43、随机打乱的窗口顺序、相同初始 Transformer、AdamW 学习率 0.0003 和 1,600 步。Motion 权重采用 16D 框 latent 及显式运动输入，本轮两组均使用随机初始化。B 使用 126D 视觉平均 Smooth L1、独立位置 Smooth L1（以 2 m 为单位）、冻结 Geometry Head 上的 GT 框损失，权重为 1/1/0.25。几何损失只更新 WM。最佳 checkpoint 按四时刻平均验证 IoU 选取。Persistence 为零步参考。

The 640 original training windows yield 506 usable windows and 16,592 future object pairs. Both arms share seed 43, shuffled window order, Transformer initialization, AdamW at 0.0003 and 1,600 steps. The Motion checkpoint uses 16D box latents and explicit motion inputs. Both arms start from random visual Transformer weights. B uses separately averaged Smooth L1 on the 126 visual channels and the references in units of 2 m, plus GT box geometry loss through the frozen readout. The weights are 1/1/0.25. Only the WM is updated. Checkpoints are selected by mean validation IoU over four horizons, with Persistence as step zero.

| Method | 1 s | 2 s | 3 s | 5 s | Mean |
|---|---:|---:|---:|---:|---:|
| Persistence | .445 | .408 | .412 | .387 | .413 |
| A, best at step 1 | .415 | .386 | .380 | .360 | .385 |
| B, best at step 1 | .425 | .394 | .396 | .373 | .397 |
| Future teacher readout | .560 | .542 | .489 | .498 | .522 |

B 在每个验证点都领先 A，1,600 步时为 .271 对 .166。两组均未超过 Persistence。第 800 步 B 的视觉、位置、几何原始梯度范数约为 .325、31.65、13.48（单个共享训练样本）。加权几何范数约 3.37，位置项仍明显较强。单样本梯度快照不能代表全训练平均。结果支持目标拆分有帮助，但当前目标与预算仍未学到可泛化的预测残差。

B leads A at every logged evaluation, including .271 versus .166 at step 1,600. Both trail Persistence. In the shared sample at step 800, B's unweighted visual, reference and geometry gradient norms are approximately .325, 31.65 and 13.48. The weighted geometry norm is about 3.37 and the reference term remains dominant. These are single-sample snapshots. Splitting the loss improves this comparison, while generalization remains below the baseline.

```bash
module=qwen_drive_world_model.visual_latent.stages_oracle_loss
research/perception/run.sh "$module" cache
research/perception/run.sh "$module" diagnose
research/perception/run.sh "$module" A
research/perception/run.sh "$module" B
```

## Motion 权重迁移 / Transfer of Motion weights

新入口严格加载原 Motion Transformer 的 79 项状态和 Geometry AE 的 8 项状态，校验源权重 SHA-256，训练前后核对冻结模块的状态。576/640 个原训练窗口有有效视觉与未来配对。只训练小 Adapter，共 2,400 步。训练用 GT ID 建立视觉历史配对，未来 GT 框用于几何损失。评估使用相同 checkpoint，分别运行 GT ID 和固定逐帧空间关联。实际关联直接从 900 个原生候选传播，现有 Top-1 规则始终返回候选，因此实际路径的四帧 mask 全为有效，错误匹配仍会进入 Adapter。八个原 holdout 场景保留为独立测试集。

The new entry point strictly loads all 79 Motion Transformer states and all eight Geometry AE states, records the source SHA-256, and checks frozen module state before and after training. Of 640 training windows, 576 have usable visual and future pairs. Only the small adapter was trained, for 2,400 steps. GT IDs pair training histories and GT future boxes supervise geometry. Both association evaluations use the same checkpoint. Spatial propagation uses 900 native candidates and the existing Top-1 rule always returns a candidate, so the actual path uses a fully valid four-frame mask and can still pass association errors downstream. The eight original holdout scenes remain reserved.

运动输入监督使用 Motion 的原始历史时间、车体坐标、15D 条件、AE neutral state 和 1/2/3/5 秒编码先验。每组输入的 Smooth L1 以训练集通道标准差校准，标准差下限为 0.1。未来 GT 几何损失通过冻结的 Motion WM 和 AE 解码器更新 Adapter。原始随机初始化 A/B 仍为损失诊断对照。此次没有解冻 WM。

Motion supervision follows the original history times, body coordinates, 15D condition, AE neutral state and encoded priors at 1/2/3/5 seconds. The input Smooth L1 terms use training channel standard deviations with a floor of 0.1. Future GT geometry backpropagates through the frozen Motion WM and AE decoder to the adapter. The earlier random-initialization A/B remains a loss diagnostic. The WM stayed frozen in this run.

| Method | Matched 1 s | 2 s | 3 s | 5 s | Matched mean | Full mean |
|---|---:|---:|---:|---:|---:|---:|
| GT to frozen Motion WM | .877 | .806 | .711 | .586 | .745 | .490 |
| Adapter, GT ID | .426 | .384 | .380 | .337 | .382 | .147 |
| Adapter, spatial | .428 | .387 | .392 | .364 | .393 | .194 |
| Original A | .402 | .358 | .344 | .308 | .353 | .200 |
| Visual Persistence | .431 | .387 | .393 | .379 | .398 | .194 |
| CV, GT history | .900 | .773 | .719 | .650 | .761 | .500 |

配对指标在 169 个双方当前匹配对象上计算，忽略置信度筛选，要求同一时刻 GT 有标注。全场景指标以缓存中具有正 LiDAR 点数的全部未来车辆、行人和骑行者为目标，在未来自车坐标系 60×30 m 区域计算，保留各方法的固定阈值及漏检影响。GT ID 版本只输出当前可配对对象，故全场景低于实际空间路径并不表示其关联更差。最佳 checkpoint 为第 1 步，随机初始化的 Adapter 输出仍接近 neutral。后续各检查点实际关联 IoU 均低于它，第 2,400 步为 .349。配对 IoU 高于原 A，仍未超过视觉 Persistence。Geometry 梯度始终到达 Adapter，快照范围约 1.37–8.35。

Matched metrics use 169 common current detections and ignore confidence filtering, requiring GT at each evaluated horizon. Full metrics score all cached future vehicle, pedestrian and cyclist annotations with positive LiDAR returns in a 60×30 m logged future ego ROI. Fixed method thresholds and missed detections affect this metric. GT ID evaluates only currently pairable predictions, so lower full IoU does not diagnose poorer association. The selected step-one adapter remains close to the neutral initialization. All later measured checkpoints were lower and step 2,400 scored .349. The adapter beats A on the matched subset but trails visual Persistence. Sampled geometry gradient norms were about 1.37–8.35.

```bash
module=qwen_drive_world_model.visual_latent.motion_transfer
run=outputs/world_model/staged_latent/motion_transfer_repro
research/perception/run.sh "$module" --output "$run"
research/perception/run.sh "$module" --output "$run" --image-benchmark-only
```

逐项使用 GT 替换历史、运动和先验，平均配对 IoU 分别为 .356、.367 和 .227，全部替换为 .209。替换使用相同视觉当前框和同一 GT 配对历史掩码。额外检查显示，用真实当前参考和相同历史掩码，冻结 WM 达 .735。保持三组输入不变，单独换成视觉框读出降至 .444，动态 ADE 由 2.58 m 升至 14.40 m。仅以 GT 选择视觉朝向的 π 分支，动态 ADE 恢复至 5.69 m。Geometry Head 的半角解码只给出框的轴向，原 Motion WM 则使用有方向的车体坐标。这个差异会将运动位移旋转近 π。全部替换到视觉坐标约定时，视觉当前框还参与生成目标运动条件，可能放大历史和当前参考之间的不一致。首要问题是恢复有向参考并验证三组目标的坐标一致性。

Replacing predicted history, motion, and prior individually with GT gives matched mean IoU of .356, .367 and .227. Replacing all gives .209. These comparisons use the same visual current box and paired history mask. With the true current reference and the same mask, the frozen WM reaches .735. Keeping all inputs fixed and changing only the readout box to the visual reference reduces IoU to .444 and increases dynamic ADE from 2.58 m to 14.40 m. Using GT solely to choose the π branch of the visual heading restores dynamic ADE to 5.69 m. The probe decodes an undirected box axis, while Motion uses a directed body frame. This can rotate a displacement by nearly π. In visual-reference target construction, the current visual box also affects the target motion conditions and can introduce inconsistency with earlier GT frames. The reference contract should be resolved before adapting the WM.

实际空间路径的输入 RMSE 为 history .399、motion .328、prior 1.104（原输入单位）。当前中心误差 .829 m，配对历史解码中心误差 1.642 m，动态 ADE/FDE 12.92/22.36 m，静态 .89/1.04 m。四帧五相机已预处理图像到预测耗时中位数 1.94 s、峰值约 15.2 GiB；预计算 native BEV 到预测约 17 ms，已关联 token 到预测约 1.4 ms。整段训练的显存峰值未从首轮日志恢复，显存数字来自推理基准。

For the spatial path, input RMSE is .399, .328 and 1.104 in native history, motion and prior units. Current center error is .829 m and the decoded past center error is 1.642 m. Dynamic ADE/FDE is 12.92/22.36 m and static ADE/FDE is .89/1.04 m. Starting from four preprocessed five-camera frames, inference took a median 1.94 s and peaked at about 15.2 GiB. Native BEV to forecast took about 17 ms and preassociated tokens to forecast about 1.4 ms. The initial run did not persist peak training VRAM. These memory figures are from inference.

## 有向朝向修复 / Directed heading repair

现有 128D→6D 几何头保留。新 checkpoint 标记单角度编码，以 Perception 真实 heading 的 sin/cos 做回归，读出使用完整 atan2。旧 checkpoint 按原双角度约定读取。使用 18,848 个训练匹配对。只更新朝向输出时，动态 ADE 改善但当前框 IoU 下降。加入框轴约束后仍未过门槛，因此在同一几何 MLP 上联合微调，用原输出约束中心和尺寸。按当前指标和固定 GT 运动输入约束选出第 14 轮。门槛要求当前 IoU 降幅至多 .002，中心和尺寸误差增幅至多 .02 m，同时改善有向朝向误差、固定 GT 输入的未来 IoU 和动态 ADE。

The existing 128D-to-6D geometry head regresses Perception GT sin/cos and decodes with full atan2. Legacy checkpoints retain their double-angle interpretation. Training uses 18,848 matched samples. Updating only the heading outputs improves dynamic ADE but harms current footprint IoU. The axis regularizer alone still misses the gate. Joint fine-tuning of the existing geometry MLP uses the original center and size outputs as constraints. Epoch 14 passes the gate. It requires current IoU within .002, center and size errors within .02 m, and improvements in directed heading error, frozen GT-input future IoU and dynamic ADE.

| Metric | Legacy | Accepted directed |
|---|---:|---:|
| Directed heading MAE | 88.70° | 48.98° |
| Opposite direction rate (>90°) | 50.25% | 23.88% |
| Current IoU | .3732 | .3751 |
| Current center MAE | .865 m | .854 m |
| Size MAE | .581 m | .579 m |
| Fixed GT Motion inputs, visual readout IoU | .4296 | .4345 |
| Fixed GT Motion inputs, visual readout dynamic ADE | 17.92 m | 8.19 m |

真实当前参考的同协议 IoU/ADE 为 .7429/2.61 m。车辆朝向误差从 86.37° 降至 39.09°，行人从 101.15° 到 103.21°。GT 连续性检查按类别使用 175/46/2 个车辆/行人/骑行者配对，均未发现超过 90° 的翻转。骑行者样本只有两个，且无当前检测配对，无法判断模型对该类的有向预测。行人方向也未改善。

The same-input true current reference scores .7429 IoU and 2.61 m dynamic ADE. Vehicle heading error improves from 86.37° to 39.09°, while pedestrian heading error changes from 101.15° to 103.21°. The GT consistency audit finds no step above 90° in 175 vehicle, 46 pedestrian and two cyclist pairs. The cyclist sample and absence of current cyclist matches preclude a model-level conclusion. Pedestrian heading remains weak.

定向参考下重新生成三组输入监督。以视觉当前框为原点对齐整段 GT 历史，保留自车坐标下的历史位移和相对尺寸、朝向变化，避免只替换末帧制造虚假运动。未来几何目标继续使用真实标注，训练和推理解码均用新的视觉当前框。复用相同顺序的 576 个窗口，2,400 步，纳入零步选择。

Adapter supervision rebases the entire GT history to the directed visual current box. It preserves ego-frame historical displacements and relative size/heading changes, avoiding artificial motion from replacing only the final observation. Future geometry uses the real annotation. Both training and inference decode with the directed visual current box. The same 576 windows were reused in the same order for 2,400 steps, with step zero eligible.

| Method, same 166 actors | 1 s | 2 s | 3 s | 5 s | Mean |
|---|---:|---:|---:|---:|---:|
| GT to frozen WM | .877 | .806 | .711 | .587 | .745 |
| GT history CV | .900 | .772 | .718 | .651 | .760 |
| Original A | .404 | .360 | .345 | .310 | .355 |
| Legacy spatial adapter | .429 | .387 | .392 | .366 | .393 |
| Directed spatial adapter | .411 | .379 | .378 | .360 | .382 |
| Directed GT ID adapter | .409 | .376 | .363 | .333 | .370 |
| Directed visual Persistence | .425 | .386 | .381 | .382 | .394 |

最佳 Adapter 仍为第 1 步。用于选型的 native 配对 IoU 在第 0/1/2400 步是 .3679/.3815/.3631。统一有向视觉参考和历史掩码的替换诊断中，GT ID Adapter 的配对 IoU .369，替换 history/motion/prior 时为 .380/.379/.426，全部替换为 .439。Prior 替换将动态 ADE 从 12.91 m 降至 5.71 m。冻结 WM 在 GT 输入下保留较强表现，当前视觉条件到先验的转换仍是主要瓶颈。原独立测试集保留。

The adapter still selects step one. On the native matched selection population, IoU is .3679/.3815/.3631 at steps 0/1/2400. Using the same directed visual reference and history mask, the GT ID adapter scores .369. Replacing history/motion/prior scores .380/.379/.426. Replacing all scores .439. Prior substitution reduces dynamic ADE from 12.91 m to 5.71 m. The frozen WM retains strong GT-input performance, and visual conversion to the prior remains a major bottleneck. The independent test split remains reserved.

```bash
root=outputs/world_model/staged_latent
head=qwen_drive_world_model.visual_latent.motion_heading
transfer=qwen_drive_world_model.visual_latent.motion_transfer
research/perception/run.sh "$head" --output "$root/heading_only_repro"
research/perception/run.sh "$head" --output "$root/heading_axis_repro" --axis-preserving "$root/heading_only_repro/best.pt"
research/perception/run.sh "$head" --output "$root/heading_gated_repro" --axis-preserving "$root/heading_axis_repro/best.pt" --joint-box-head
research/perception/run.sh "$transfer" --output "$root/transfer_directed_repro" --heading-checkpoint "$root/heading_gated_repro/best.pt" --training-protocol "$root/motion_transfer_frozen/protocol.json"
```

## 仅用历史 latent 的 Motion 预训练 / History-only Motion pretraining

新版读取 Motion 缓存中通过标注 ID 匹配的 `oracle_history` 与 `oracle_mask`。逐窗口核对了旧缓存和新版的当前对象框及类别，排序后完全一致。旧 `wide_objects` 的历史来自采用速度外推的几何关联，新版只从该文件读取每窗口的对象数量来检查范围。未来标签按原缓存中的 1/2/3/5 秒索引读取。训练、开发和独立测试分别为 6492/428/512 个窗口，场景互斥。

The new model reads GT-ID-aligned `oracle_history` and `oracle_mask` from the Motion cache. Current boxes and categories match the legacy cohort exactly after sorting within each window. The legacy `wide_objects` histories were generated by a tracker with velocity extrapolation. The new loader reads only its per-window counts. The original future annotations are indexed at 1/2/3/5 seconds. The scene-disjoint training, development and holdout splits contain 6492/428/512 windows.

输入状态为当前自车坐标下的 x/y、朝向 sin/cos 和对数尺寸。XY 固定按 10 m 缩放，朝向不旋转位移。相同结构的 16D AE 用训练集拟合 2000 步后冻结。Transformer 继承原 encoder、decoder 和时间投影的 66 项状态，在 Motion 上优化 3000 步。它只接收四帧 16D latent 和 mask。未来 query 由预测时刻和已有的 future-role 向量构造，输出预测 latent 相对当前 latent 的残差。训练同时使用 latent Smooth L1、冻结解码器上的未来框辅助损失和原有存在性输出。评估中的 CV 单独使用 GT 速度，Persistence 复制当前 GT 框。实测被 mask 的 token 改值不影响输出，改变对象朝向不改变输入 XY。

The state uses x/y in the current ego frame, sin/cos heading and log dimensions. XY is scaled by 10 m and does not rotate with object heading. The same 16D AE architecture was fit for 2000 steps and frozen. The Transformer inherits 66 encoder, decoder and time-projection states before 3000 Motion updates. It accepts four 16D latents and a validity mask. Future queries use forecast times and the existing future-role vector. The model predicts latent residuals relative to the current observation. Training uses latent Smooth L1, auxiliary box geometry through the frozen decoder, and the existing presence output. Evaluation-only CV uses GT velocities, and Persistence copies current GT boxes. Runtime checks verified that changing a masked token leaves predictions unchanged and that actor yaw leaves encoded XY unchanged.

| Holdout metric | 1 s | 2 s | 3 s | 5 s | Mean |
|---|---:|---:|---:|---:|---:|
| History-only WM | .690 | .529 | .435 | .345 | .500 |
| Persistence | .500 | .452 | .430 | .385 | .442 |
| GT-velocity CV | .844 | .628 | .495 | .386 | .588 |
| Legacy Motion WM, reported run | .861 | .715 | .568 | .402 | .636 |

IoU 使用未来自车坐标 60×30 m 区域内的完整标注对象。新版以开发集 IoU 选第 1200 步，独立测试动态 ADE/FDE 为 4.42/8.83 m，静态为 .46/.69 m。新版在 1–3 秒超过 Persistence，5 秒仍低于它。旧 WM 同时使用不同历史关联、不同状态编码和显式运动条件，表格不能隔离单项改动的影响。

IoU covers the full annotated object population in the logged future ego frame within a 60×30 m region. Development IoU selected step 1200. Holdout dynamic ADE/FDE is 4.42/8.83 m and static ADE/FDE is .46/.69 m. The new model beats Persistence at 1–3 seconds and trails it at five seconds. The legacy model also differs in association, representation and explicit motion conditioning, so the table does not isolate individual changes.

```bash
CUDA_VISIBLE_DEVICES=0 research/perception/run.sh qwen_drive_world_model.train_history_latent \
  --output outputs/world_model/motion_history_latent_repro
```

## History-only WM 的 Perception 接入 / Perception adaptation of the history-only WM

严格加载 Motion 预训练的 16D AE 和 Transformer。使用 native200、900 个原生 query 和冻结视觉 AE 生成 128D token。共享 128→128→16 MLP 独立处理每帧。GT ID 仅用于建立训练匹配和 GT ID 诊断。实际推理使用固定逐帧空间关联。现有 Top-1 规则始终选择一个候选，因此实际关联四帧 mask 均为有效。错配可能进入 WM。

The 16D AE and Transformer are loaded strictly from the Motion pretraining checkpoint. Native200, 900 native queries and the frozen visual AE provide 128D tokens. A shared 128→128→16 MLP processes frames independently. GT IDs provide training matches and the diagnostic association. Inference uses fixed adjacent-frame spatial association. The existing top-one policy always returns a candidate, so all four mask entries are valid and association errors can reach the WM.

Perception 历史和未来框都用当前自车坐标。监督直接按 Motion AE 的绝对 XY 编码，预测解码不叠加视觉中心或按对象朝向旋转。用真实历史框编码的 latent Smooth L1 和冻结解码器上的未来框损失训练 Adapter。只在评估中单独生成 GT 历史 CV。使用原 576 个训练窗口、24 个开发窗口，保留原 8 个独立测试场景。联合微调的门槛是在配对和全场景均超过复制视觉框与复制 Adapter 当前 latent 的两个 Persistence 对照。

Historical and future Perception boxes share the current ego frame. Supervision uses the Motion AE's absolute XY convention. Forecast readout does not add the visual current center or rotate by actor heading. The adapter uses latent Smooth L1 against encoded true histories and future box loss through the frozen decoder. GT-history CV is computed separately for evaluation. The original 576 training windows and 24 development windows are reused, with eight independent test scenes reserved. Joint tuning requires the spatial path to beat both visual-box and adapted-latent Persistence on matched and full-population IoU.

```bash
base=outputs/world_model/staged_latent
module=qwen_drive_world_model.visual_latent.history_adaptation
CUDA_VISIBLE_DEVICES=0 research/perception/run.sh "$module" --output "$base/history_adaptation_repro"
CUDA_VISIBLE_DEVICES=0 research/perception/run.sh "$module" --output "$base/history_adaptation_calibrated_repro" --normalize-input --windows-per-step 8
```

The frozen adapter runs completed 2,400 steps each. The initial run peaks at step 1,600 with .081 matched and .080 full IoU. The single follow-up standardized each visual input channel on the training split and used eight windows per update. It peaks at step 2,400 with .234 matched and .159 full IoU. Both changes were made together. Neither run clears the joint-tuning gate.

两次冻结适配均运行 2,400 步。首轮在第 1,600 步达到 .081 配对和 .080 全场景 IoU。唯一一次复跑同时用了训练集视觉通道标准化及每步八个窗口，在第 2,400 步达到 .234 配对和 .159 全场景 IoU。两项改动一起验证，无法分离各自收益。两轮均未通过联合微调门槛。

| Method on 24 development scenes | Matched 1 s | 2 s | 3 s | 5 s | Matched mean | Full mean |
|---|---:|---:|---:|---:|---:|---:|
| GT history to history-only WM | .740 | .644 | .603 | .557 | .636 | .427 |
| GT ID association to calibrated adapter | .297 | .267 | .246 | .218 | .257 | .106 |
| Spatial association to calibrated adapter | .262 | .249 | .226 | .200 | .234 | .159 |
| Visual box persistence | .412 | .390 | .381 | .387 | .392 | .194 |
| Adapted latent persistence | .279 | .272 | .270 | .265 | .272 | .169 |
| Legacy Motion adapter, spatial association | .397 | .386 | .379 | .364 | .381 | .191 |
| GT-history CV | .899 | .775 | .720 | .664 | .765 | .500 |

Matched comparisons use the same 201 current visual matches and do not threshold predictions by confidence. Full-population comparisons retain thresholding and include all cached future annotated boxes with positive LiDAR point counts. The GT ID route forecasts only currently matchable objects, which limits its full coverage. The calibrated spatial run's current center error after decoding the adapted token is 1.58 m, compared with 0.84 m for the frozen visual head. Its dynamic ADE/FDE is 11.59/19.55 m and static ADE/FDE is 2.33/3.05 m. The association gap is larger in dynamic ADE than in mean IoU.

配对对照使用相同的 201 个当前视觉匹配对象，不按置信度筛选。全场景对照按置信度筛选，并覆盖缓存中具有正 LiDAR 点数的未来标注框。GT ID 路线只预测当前可配对的对象，全场景结果受输出覆盖限制。校准后实际关联路径把当前 token 通过 Adapter 和 AE 读出时，中心误差为 1.58 m，冻结视觉头为 0.84 m。实际关联动态 ADE/FDE 为 11.59/19.55 m，静态为 2.33/3.05 m。关联误差在动态 ADE 上比在平均 IoU 上更明显。

## 继续冻结适配和联合微调 / Continued frozen adaptation and joint fine-tuning

两组从 calibrated 第 2,400 步的 Adapter 和同一个 Motion 预训练 WM 开始，在同一批 Waymo Perception 576 个训练窗口上继续 2,400 步，每步 8 个窗口，种子 43。A 仅更新 Adapter，B 同时更新 WM。Adapter 学习率为 3e-4，B 的 WM 学习率为 3e-5，梯度范数裁剪为 1。正式对照两组均使用原有 0.1 Transformer dropout。首跑关闭 dropout 的冻结组保存在单独目录。冻结 QD、Visual AE、Geometry Head 和 Motion AE。24 个开发场景用于选取配对平均 IoU 最佳的 checkpoint，另外 8 个场景留作独立测试。

Both runs start from the calibrated adapter at step 2,400 and the same Motion checkpoint. They train for 2,400 additional updates on the same 576 Waymo Perception windows, with eight windows per update and seed 43. A updates the adapter at 3e-4. B also updates the pretrained WM at 3e-5. Both use gradient clipping at norm 1 and the original Transformer dropout of 0.1. The first frozen run used evaluation mode and is stored separately. QD, the Visual AE, the Geometry Head and the Motion AE are frozen. Checkpoint selection uses actual-association mean matched IoU on 24 development scenes. Eight independent scenes remain reserved.

从 native200 的缓存复用 900 个 query。实际时序关联沿用视觉余弦减平方距离惩罚，接受分数严格大于 0 的候选。拒绝时将该帧标为无效，并保留上一个接受的 query 用于更早帧搜索。历史 latent 和几何损失用 GT ID 配对，未来 latent、几何和 presence 用实际关联预测和真实未来框计算。未来各项沿用 Motion 的归一化，包括 0.1 的 presence 权重。几何损失通过冻结的解码器回传。训练和评估采用当前自车坐标编码，IoU 在对应未来自车区域由框栅格化计算。

The cached native200 features supply 900 queries. Actual association scores each candidate by visual cosine minus the squared distance penalty. Scores strictly above zero are accepted. A rejected historical frame is masked and the last accepted query is reused to search earlier frames. GT ID association supplies the history latent and geometry targets. Actual association supplies the input for future latent, geometry and presence supervision against annotated futures. Future losses follow Motion pretraining, including the 0.1 presence weight. Geometry gradients pass through the frozen decoder. Box states use the current ego frame. Footprint IoU is evaluated in the corresponding future ego region.

开发集的 GT 可用历史槽有 518 个，接受 510 个，其中 339 个与当前对象身份一致（66.5%）。训练集接受的 21,884 个 GT 可用槽中有 11,542 个身份一致（52.7%）。身份由离线同类最近框在 2 m 内计算，允许同一对象的重复 query，以当前可配对对象为范围。开发集全部 query 的历史帧接受率为 94.6%。

Of 518 annotated history slots in development, 510 are accepted and 339 agree with the current actor identity (66.5%). In training, 11,542 of 21,884 accepted slots agree (52.7%). This offline diagnostic uses nearest same-class labels within 2 m among actors present at the anchor, allowing duplicate queries for the same actor. Across all development queries the history acceptance rate is 94.6%.

```bash
module=qwen_drive_world_model.visual_latent.history_adaptation_refine
base=outputs/world_model/staged_latent/history_adaptation_refine_repro
research/perception/run.sh "$module" --mode frozen --device cuda:0 --output "$base/frozen"
research/perception/run.sh "$module" --mode joint --device cuda:1 --output "$base/joint"
```

A 最佳为第 2,400 步，B 最佳为第 2,200 步。两组第 0 步的预测 IoU 和采样序列一致。下表使用同一批 201 个当前匹配对象；全场景指标使用所有缓存中的未来标注框及固定置信度规则。

A peaks at step 2,400 and B at 2,200. Both start with the same IoU and sample order. Matched scores use the same 201 anchor matches. Full-population scores include all cached future annotations and apply fixed confidence rules.

| Method | Matched 1 s | 2 s | 3 s | 5 s | Mean | Full 1 s | 2 s | 3 s | 5 s | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Step 0, actual association | 0.263 | 0.251 | 0.230 | 0.199 | 0.236 | 0.164 | 0.169 | 0.163 | 0.144 | 0.160 |
| Previous calibrated run | 0.262 | 0.249 | 0.226 | 0.200 | 0.234 | 0.166 | 0.165 | 0.161 | 0.143 | 0.159 |
| A: Frozen WM, actual association | 0.332 | 0.305 | 0.290 | 0.274 | 0.300 | 0.190 | 0.194 | 0.188 | 0.168 | 0.185 |
| B: Joint tuning, actual association | 0.365 | 0.349 | 0.336 | 0.321 | 0.343 | 0.192 | 0.203 | 0.201 | 0.188 | 0.196 |
| A: GT ID association | 0.357 | 0.325 | 0.310 | 0.279 | 0.318 | 0.132 | 0.132 | 0.119 | 0.094 | 0.119 |
| B: GT ID association | 0.369 | 0.360 | 0.337 | 0.328 | 0.349 | 0.134 | 0.144 | 0.124 | 0.115 | 0.129 |
| A: Latent persistence | 0.321 | 0.319 | 0.314 | 0.316 | 0.318 | 0.176 | 0.188 | 0.189 | 0.185 | 0.184 |
| B: Latent persistence | 0.339 | 0.332 | 0.320 | 0.321 | 0.328 | 0.180 | 0.195 | 0.195 | 0.188 | 0.189 |
| QD box persistence | 0.412 | 0.390 | 0.381 | 0.387 | 0.392 | 0.186 | 0.197 | 0.201 | 0.190 | 0.194 |
| GT history to frozen Motion WM | 0.740 | 0.644 | 0.603 | 0.557 | 0.636 | 0.446 | 0.447 | 0.435 | 0.379 | 0.427 |
| GT history to jointly tuned WM | 0.350 | 0.298 | 0.252 | 0.236 | 0.284 | 0.229 | 0.216 | 0.197 | 0.173 | 0.204 |
| Legacy Motion adapter | 0.397 | 0.386 | 0.379 | 0.364 | 0.381 | 0.182 | 0.193 | 0.199 | 0.190 | 0.191 |
| GT history CV | 0.899 | 0.775 | 0.720 | 0.664 | 0.765 | 0.521 | 0.526 | 0.509 | 0.445 | 0.500 |

| Actual association | Dynamic ADE/FDE (m) | Static ADE/FDE (m) | Current center error (m) | History center error (m) |
|---|---:|---:|---:|---:|
| A: Frozen WM | 7.99/14.11 | 2.23/3.08 | 1.28 | 1.83 |
| B: Joint tuning | 8.44/14.92 | 1.77/2.23 | 1.19 | 1.75 |

GT 框经 AE 重建的当前中心误差为 0.11 m，QD Geometry Head 为 0.84 m，B 的 Adapter 读出为 1.19 m。B 的 GT ID 与实际关联历史中心误差为 1.16 / 1.75 m。B 的未来中心误差从 1 秒的 1.85 m 增至 5 秒的 4.90 m，5 秒的配对 IoU 与同一 Adapter 的 Persistence 几乎持平。完整有向朝向误差高于 QD 读出（77.7° 对 49.0°），与采用模 π 的占用几何损失应分开解读。

GT AE reconstruction has 0.11 m anchor center error. The QD Geometry Head has 0.84 m and B's adapter readout has 1.19 m. B's historical center error is 1.16 m with GT ID and 1.75 m with actual association. Its future center error grows from 1.85 m at one second to 4.90 m at five seconds, where matched IoU is almost tied with its latent persistence. Directed heading error is 77.7° after B's adapter and 49.0° from the QD head. Footprint supervision uses axial heading and measures a different quantity.

B 在配对平均与全场景平均上均高于自己的 latent Persistence。相对 QD 当前框 Persistence，B 配对低 0.049，全场景高 0.002。联合训练后，真实历史输入的配对得分从 0.636 降至 0.284，显示该 checkpoint 在视觉输入上的收益伴随对干净 Motion latent 预测能力的退化。B 的 Adapter 梯度范数中位数为 0.190（历史 latent）、1.801（历史几何）、0.169（未来 latent）、3.959（未来几何）和 0.019（presence）。WM 的未来几何梯度中位数为 4.443，未来 latent 为 0.269。损失比例在本轮固定。B 的实际关联 presence 在 1/2/3/5 秒的精确率为 99.0/100/98.0/96.5%，但 804 个已配对未来位置仅有 14 个负样本，5 秒只识别出 8 个负样本中的 1 个。

B beats its own latent persistence on both mean IoU metrics. Compared with QD box persistence, its matched score is 0.049 lower and its full score is 0.002 higher. On clean GT histories, joint tuning reduces matched IoU from 0.636 to 0.284. The camera-domain improvement comes with reduced forecast accuracy on clean Motion latents. Median gradients into the adapter are 0.190 (history latent), 1.801 (history geometry), 0.169 (future latent), 3.959 (future geometry) and 0.019 (presence). The WM receives median gradients of 4.443 from future geometry and 0.269 from future latent. The loss weights were fixed. B's actual-association presence precision is 99.0/100/98.0/96.5% at 1/2/3/5 s. Only 14 of 804 paired future slots are negative, and the five-second head rejects only one of eight negatives.


## 冻结几何转换诊断 / Frozen geometry readout diagnostic

复用 B 的 24 个开发场景及 201 个当前配对对象。交叉比较 B 的 Adapter 与已有 Geometry Head → 冻结 Motion AE Encoder，以及原始 Motion WM 与 B 第 2,200 步 WM。每种关联复用 B 原有的有效帧掩码、对象类别和全场景保留列表（QD 置信度 × B 在 Adapter 输入下的 presence）。用 footprint 计数逐项验证原 B 结果精确复现。坐标仍为当前自车系，按原评估在未来自车区域计算 IoU。独立测试集保留。

The diagnostic reuses B's 24 development scenes and 201 matched anchor objects. The learned B adapter and the existing Geometry Head followed by the frozen Motion AE encoder are crossed with the original Motion WM and B's step-2,200 WM. Each association uses the same valid frames, categories and full-population keep list as B (QD confidence multiplied by B's presence on adapter inputs). Footprint counts reproduce B exactly. Encoding uses the current ego frame and IoU uses the logged future ego region. The independent test scenes remain reserved.

| Association / input / WM | Matched 1 s | 2 s | 3 s | 5 s | Mean | Full 1 s | 2 s | 3 s | 5 s | Mean | Dynamic ADE/FDE (m) | Static ADE/FDE (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gt_id/adapter/motion | 0.369 | 0.321 | 0.276 | 0.267 | 0.308 | 0.147 | 0.140 | 0.113 | 0.097 | 0.124 | 5.63/10.51 | 2.37/3.40 |
| gt_id/adapter/joint | 0.369 | 0.360 | 0.337 | 0.328 | 0.349 | 0.134 | 0.144 | 0.124 | 0.115 | 0.129 | 7.00/12.14 | 2.06/2.73 |
| gt_id/adapter/persistence | 0.339 | 0.332 | 0.320 | 0.321 | 0.328 | 0.121 | 0.130 | 0.121 | 0.119 | 0.123 | 14.66/25.27 | 1.21/1.22 |
| gt_id/geometry/motion | 0.409 | 0.329 | 0.266 | 0.242 | 0.311 | 0.162 | 0.137 | 0.111 | 0.100 | 0.128 | 6.63/12.42 | 3.06/5.15 |
| gt_id/geometry/joint | 0.215 | 0.163 | 0.117 | 0.103 | 0.149 | 0.093 | 0.077 | 0.046 | 0.035 | 0.063 | 11.94/21.75 | 10.24/18.63 |
| gt_id/geometry/persistence | 0.404 | 0.389 | 0.384 | 0.386 | 0.391 | 0.143 | 0.152 | 0.148 | 0.142 | 0.146 | 14.86/25.48 | 0.83/0.83 |
| gt_id/qd_box_persistence | 0.412 | 0.390 | 0.381 | 0.387 | 0.392 | 0.144 | 0.152 | 0.148 | 0.143 | 0.147 | 14.86/25.48 | 0.82/0.82 |
| spatial/adapter/motion | 0.332 | 0.287 | 0.245 | 0.219 | 0.271 | 0.190 | 0.185 | 0.177 | 0.162 | 0.178 | 10.16/17.28 | 2.40/3.44 |
| spatial/adapter/joint | 0.365 | 0.349 | 0.336 | 0.321 | 0.343 | 0.192 | 0.203 | 0.201 | 0.188 | 0.196 | 8.44/14.92 | 1.77/2.23 |
| spatial/adapter/persistence | 0.339 | 0.332 | 0.320 | 0.321 | 0.328 | 0.179 | 0.195 | 0.195 | 0.189 | 0.190 | 14.66/25.27 | 1.21/1.22 |
| spatial/geometry/motion | 0.357 | 0.273 | 0.225 | 0.209 | 0.266 | 0.186 | 0.177 | 0.152 | 0.141 | 0.164 | 12.22/21.05 | 3.04/5.01 |
| spatial/geometry/joint | 0.193 | 0.126 | 0.104 | 0.099 | 0.131 | 0.121 | 0.123 | 0.098 | 0.083 | 0.106 | 13.97/24.46 | 9.72/17.59 |
| spatial/geometry/persistence | 0.404 | 0.389 | 0.384 | 0.386 | 0.391 | 0.185 | 0.199 | 0.202 | 0.193 | 0.195 | 14.86/25.48 | 0.83/0.83 |
| spatial/qd_box_persistence | 0.412 | 0.390 | 0.381 | 0.387 | 0.392 | 0.185 | 0.198 | 0.203 | 0.193 | 0.195 | 14.86/25.48 | 0.82/0.82 |

| Readout | Current center (m) | GT ID history center (m) | Spatial history center (m) | Current heading MAE |
|---|---:|---:|---:|---:|
| GT boxes → Motion AE | 0.106 | 0.102 | 0.103 | 0.4° |
| QD Geometry Head | 0.844 | 0.823 | 1.588 | 49.0° |
| QD Geometry Head → Motion AE | 0.851 | 0.830 | 1.595 | 48.9° |
| B Adapter → Motion AE Decoder | 1.192 | 1.163 | 1.753 | 77.7° |

同掩码对照使用两种关联都可用的 679 个四帧位置。原始 WM 的配对 IoU 在实际关联几何、GT ID 关联几何和同掩码真实框输入时，分别为 0.285、0.314、0.632。B 在对应输入上为 0.129、0.149、0.286。修复身份匹配可以提升视觉预测，但正确身份下的视觉几何仍与真实框有显著差距。B 的 WM 对几何编码的输入表现也明显下降。几何转换路径改善了当前框，但实际关联未来 IoU 未超过 Adapter，暂不启动蒸馏。后续联合更新的对照应同时记录干净 GT 输入性能，并固定训练预算比较 Motion replay 和随机初始化基准。梯度平衡和 replay 未在本次低成本诊断中实施。

The shared-mask control uses 679 slots available under both associations. Matched IoU for actual geometry, GT ID geometry and clean GT boxes is 0.285, 0.314 and 0.632 with the original WM, and 0.129, 0.149 and 0.286 with B. Fixing actor identity helps, but correctly associated visual geometry still falls far short of annotated geometry. B is also sensitive to switching its input to geometry-encoded latents. Geometry conversion improves anchor readout but fails to beat the adapter on future IoU with actual association, so distillation was deferred. A subsequent joint run should track clean-input performance, with budget-matched Motion replay and random-initialization controls. Gradient balancing and replay are outside this frozen diagnostic.

```bash
research/perception/run.sh qwen_drive_world_model.visual_latent.history_geometry_diagnosis \
  --output outputs/world_model/staged_latent/history_geometry_diagnosis_repro
```
