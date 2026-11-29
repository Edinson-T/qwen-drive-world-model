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
