# NAVSIM · 162-drive RM 实验交接 / Results and handoff

当前问题是 RM 在 16 条 Smooth Frenet 候选中何时应替换 QD-RL 原轨迹。两份历史报告都使用当前帧 QD BEV。开发只用 navtrain 按 drive 分组的验证集，navtest 仅保留历史里程碑结果。

Both selectors use current-frame QD BEV. Use drive-disjoint navtrain validation for development. Keep navtest sealed.

## 数据与协议 / Protocol

- [分层采样报告](navsim_stratified_6k/stratification_report.json) · 6,000 个窗口来自 162 个 drive。162 是训练与验证的合计。
- 新消融划分为训练 4,748 个窗口（129 drives），验证 1,252 个窗口（33 drives）。冻结 QD，使用原生 128×128 latent，分辨率 0.512 m。复用已缓存的候选评分。
- 新实验默认 1-fold，patience=3，单任务 GPU 0。历史实验沿用各自的早停与选轨配置。不要用旧训练集结果补齐缺失项。

## 历史里程碑 / Archived navtest results

NAVSIM v1.1，12,146 帧。表中 PDMS 和增益为百分制，JSON 中相应数值乘 100。置信区间对应各模型相对 QD-RL 的增益。

| Model | Argmax | Calibrated | Δ vs QD-RL [95% CI] | Rule (risk weight, margin, cap) |
|---|---:|---:|---:|---|
| QD-RL | 90.569 | 90.569 | — | — |
| [Current RM](current_qd_128_strat6k_clean/navtest_v2_results.json) | 88.695 | 90.799 | +0.230 [+0.048, +0.407] | (0, 0.02, 0.05) |
| [Upgraded Current RM](upgraded_current_rm_strat6k/navtest_results.json) | 90.566 | 90.801 | +0.232 [−0.373, +0.856] | (0, 0, 0.2) |

两组换轨规则不同，无法据此归因模型改动。旧交接中的 90.935 尚未找到对应报告，暂不作为已核实结果。The policies differ. These scores do not isolate the effect of architecture or loss.

## 训练证据 / Training evidence

### Current RM

[逐轮 CSV](current_qd_128_strat6k_clean/fold0_metrics.csv) · [模型与校准配置](current_qd_128_strat6k_clean/locked.json)

![Current RM training curves](current_qd_128_strat6k_clean/fold0_curves.png)

### Upgraded Current RM

[训练记录与评分](upgraded_current_rm_strat6k/navtest_results.json) · [历史训练代码](../../research/current_bev_reward/train_upgraded_current_rm.py)（含测试入口，开发时不要直接运行）

![Upgraded Current RM training curves](upgraded_current_rm_strat6k/train_curves.png)

### Loss ablation · incomplete

[训练记录](rm_loss_strat6k_v1/official_s42/done.json) · [实验代码](../../research/current_bev_reward/strat6k_loss_ablation.py)

仅有 official loss、seed 42 的训练记录。共 18 轮，按验证 BCE 选中第 15 轮。缺少这一轮实验的 PDMS 报告及匹配的 BCE 对照，不能据此替换正式 RM。Only one training arm is archived. No matched loss comparison is available.

## 文件来源 / Provenance

原始文件按本地 `outputs/` 下的相对路径归档。[SHA256SUMS](SHA256SUMS) 覆盖全部 8 个原始文件。未包含模型权重、逐帧数据或感知缓存。该目录可供审阅结果，独立复现实验仍需本地数据。
