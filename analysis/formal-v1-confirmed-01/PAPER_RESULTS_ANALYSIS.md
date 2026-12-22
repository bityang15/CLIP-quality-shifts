# CLIP 图像退化评测的论文结果分析

正式运行采用 `formal-v1-confirmed-01`。本报告整理 RQ1、RQ2、RQ3 的描述性证据，供论文和 PPT 取材。所有统计数据均来自已验收的正式运行，分析日期为 2026 年 11 月 17 日。

## 1 数据范围、统计口径与核验

### 1.1 证据范围

正式验收包含 576 份退化导出、48 份复用的 Clean 导出，覆盖两个数据集、四种方法、三个 seed、Base/New 分组。优先读取的四张 CSV 共含 104 行条件汇总、96 行退化强度汇总、312 行逐 seed 指标和 78 行 MaPLe/TCPT 配对结果。原始 logits 的独立复算证据沿用正式验收报告，本轮重新计算了汇总均值、样本标准差和配对差值。[正式验收记录](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/execution/formal-v1-confirmed-01/audit/verification_report.json>)，[正式独立复算报告](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/execution/formal-v1-confirmed-01/audit/INDEPENDENT_RECOMPUTATION_REPORT.md>)，[本轮统计复核](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/analysis_facts.json>)。

本轮核对了两个正式来源目录中的 2517 个文件，分析前后 SHA256 一致。逐 seed 表重算后，与正式汇总表的最大绝对差为 2.84e-14。分析交付均保存在本目录，绘图依赖单独保存在 `env/paper-libs`。[本轮验收记录](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/ANALYSIS_VALIDATION.json>)，[正式来源哈希快照](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/formal_source_hashes_before.json>)。

### 1.2 度量与聚合

- Base Accuracy、New Accuracy、H 采用百分数。H 在每个 seed、每个条件下按 `2 × Base × New / (Base + New)` 计算，再汇总三个 seed。
- Accuracy Drop 与 H Drop 采用百分点，定义为同方法、同数据集、同 seed 的 Clean 值减去退化值。负值完整保留。
- 每个 seed 先对一种退化的三个等级各取 1/3 权重，再对四种退化各取 1/4 权重。均值和样本标准差均由完成聚合后的三个 seed 数值计算，`ddof=1`。
- New ECE 使用 10 bins，表中绝对 ECE 采用百分数，配对 ΔECE 采用百分点。NLL 采用自然对数，单位为 nats/图像。
- 所有配对差值采用 `MaPLe+TCPT − MaPLe`。ΔECE、ΔNLL 为负表示该指标减小，ΔNew、ΔH 为正表示该指标增加。
- 三个 seed 作为同一实验协议下的训练种子描述。Zero-shot CLIP 在三个 seed 标签下使用相同冻结模型、模板和输入，零标准差来自重复的相同预测。图中的波动表示这些 seed 的观测离散程度。
- 各退化内部的 L1、L2、L3 按协议排序。Noise 的 σ 为 0.08/0.18/0.38，Blur 的 σ 为 1/3/6 px，Gamma 的 γ 为 1.3/1.8/2.5，JPEG 的 quality 为 70/40/15。跨类型的 L 数字仅是各自协议中的等级标签。

以上聚合由独立分析脚本实现，完整保留全部方法、seed、类型和强度。排序时使用 1e-10 个百分点识别浮点数相等，原始数值保持完整精度。[统计脚本](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/build_analysis.py>)，[等权聚合的逐 seed 结果](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_equal_weight_average_per_seed.csv>)。

## 2 最重要的八个数值发现

1. **Clean Base 提升与 New 降低在 MaPLe、TCPT 的均值中同时出现。** DTD 的 MaPLe/TCPT Base 为 80.02%/80.86%，高于 CLIP 的 53.24%，New 为 58.17%/59.70%，低于 CLIP 的 60.39%。Flowers102 对应 Base 为 95.88%/96.74%，CLIP 为 71.70%，New 为 72.79%/74.54%，CLIP 为 77.45%。这些观察限定于 Clean L0。[RQ1 Clean 表](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq1_clean_results.csv>)，[正式逐 seed 表](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/execution/formal-v1-confirmed-01/audit/tables/base_new_h_metrics_per_seed.csv>)。

2. **PromptSRC 的 Clean H 在两个数据集均最高，New 的优势具有数据集差异。** DTD 的 Clean New/H 为 62.28%/71.12%，Flowers102 为 77.45%/86.51%。Flowers102 的 Clean New 均值与 CLIP 相等，逐 seed 相对 CLIP 为 +0.284/0/−0.284 个百分点。[Clean 均值与标准差](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq1_clean_results.csv>)，[Clean 逐 seed 差值](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq1_clean_seed_differences_vs_clip.csv>)。

3. **平均退化 New、H 和 Drop 的最优方法分开出现。** 12 个条件等权后，DTD 的最高 New 为 PromptSRC 50.80%，最小 New Drop 为 MaPLe 9.83 个百分点。Flowers102 的最高 New 为 CLIP 62.99%，最小 New Drop 为 TCPT 12.36 个百分点。两个数据集的最高 H 均为 PromptSRC，分别为 57.70%/70.62%，最小 H Drop 均为 CLIP，分别为 11.95/13.29 个百分点。[12 条件等权汇总](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_equal_weight_average_summary.csv>)，[四种指标的分别排序](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_average_rankings.csv>)。

4. **严重退化会改变领先方法。** DTD 的 Blur L3 (σ=6 px) 下，MaPLe 的 New/H 为 28.86%/30.00%，均最高。DTD 的 Noise L3 (σ=0.38) 下，TCPT 的 New/H 为 21.10%/23.77%，均最高。Flowers102 的 Blur L3 下，TCPT 的 New/H 为 35.65%/40.24%，均最高。[全部条件排序](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_condition_rankings.csv>)，[正式逐强度表](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/execution/formal-v1-confirmed-01/audit/tables/corruption_strength_base_new_h.csv>)。

5. **强度曲线包含小幅负 Drop。** 三 seed 均值在每种退化内部从 L1 到 L2、L2 到 L3 的 128 次 New/H 比较均未上升。Clean 到 Gamma L1 则存在四次上升，其中 DTD PromptSRC 的 New 提高 0.6441 个百分点，H 提高 0.3459 个百分点，Gamma L2 的 New Drop 仍为 −0.0805 个百分点。[逐强度变化](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_severity_transitions.csv>)，[全部负 Drop 条件](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_negative_drop_conditions.csv>)。

6. **TCPT 的校准均值改善伴随明显 seed 差异。** DTD Clean 的配对 ΔECE10/ΔNLL 为 −5.79 个百分点/−0.1396，ΔNew 为 +1.53 个百分点。seed 1 却为 ΔECE10 +0.2479、ΔNLL +0.2545、ΔNew −9.2995。DTD 的全部 13 个条件均有负的平均 ΔECE10 和 ΔNLL，其中 9 个条件的 ΔECE、12 个条件的 ΔNLL 在 seed 间出现相反方向。[配对均值及方向计数](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq3_paired_condition_summary.csv>)，[正式同 seed 配对表](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/execution/formal-v1-confirmed-01/audit/tables/maple_tcpt_paired_per_seed.csv>)。

7. **Flowers102 中存在明确的校准反转和指标分歧。** Blur L3 (σ=6 px) 的平均 ΔECE10 为 +2.5431 个百分点，ΔNLL 为 +0.08210，ΔNew/ΔH 仍为 +1.5603/+2.8597 个百分点。JPEG L1/L2/L3 的平均 ΔECE10 为 −1.3257/−1.4155/−1.2353 个百分点，ΔNLL 却为 +0.01828/+0.01445/+0.05663。JPEG L3 (quality=15) 的 ΔNew 为 −0.0709 个百分点。[逐条件配对结果](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq3_paired_condition_summary.csv>)，[正式同 seed 配对表](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/execution/formal-v1-confirmed-01/audit/tables/maple_tcpt_paired_per_seed.csv>)。

8. **ECE 差值方向对本次三个分箱选择稳定。** 78 个 seed×条件配对在 10/15/20 bins 之间没有方向翻转，26 个条件均值同样如此。数值幅度会变化，例如 DTD Blur L1 的平均 ΔECE 从 10 bins 的 −6.75 变为 20 bins 的 −4.94 个百分点。[逐 seed 分箱检查](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq3_binning_sensitivity_per_seed.csv>)，[均值分箱检查](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq3_binning_sensitivity_mean.csv>)。

## 3 RQ1 少样本适配与新类别泛化

### 3.1 Clean L0 的完整结果

数值均为均值 ± 三 seed 样本标准差。ΔNew 相对同数据集的 Zero-shot CLIP，单位为百分点。最后一列给出正式逐 seed CSV 的物理行号，表头计为第 1 行。[正式逐 seed 表](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/execution/formal-v1-confirmed-01/audit/tables/base_new_h_metrics_per_seed.csv>)。

| 数据集 | 方法 | Base (%) | New (%) | H (%) | ΔNew vs CLIP (pp) | 正式逐 seed 行 |
| --- | --- | --- | --- | --- | --- | --- |
| DTD | Zero-shot CLIP | 53.24 ± 0.00 | 60.39 ± 0.00 | 56.59 ± 0.00 | +0.00 | 2,15,28 |
| DTD | MaPLe | 80.02 ± 0.64 | 58.17 ± 4.30 | 67.29 ± 2.66 | -2.21 | 41,54,67 |
| DTD | MaPLe+TCPT | 80.86 ± 0.96 | 59.70 ± 5.78 | 68.56 ± 3.55 | -0.68 | 119,132,145 |
| DTD | PromptSRC | 82.91 ± 1.17 | 62.28 ± 2.44 | 71.12 ± 1.94 | +1.89 | 80,93,106 |
| Flowers102 | Zero-shot CLIP | 71.70 ± 0.00 | 77.45 ± 0.00 | 74.46 ± 0.00 | +0.00 | 158,171,184 |
| Flowers102 | MaPLe | 95.88 ± 0.54 | 72.79 ± 2.72 | 82.74 ± 1.94 | -4.66 | 197,210,223 |
| Flowers102 | MaPLe+TCPT | 96.74 ± 0.63 | 74.54 ± 0.56 | 84.20 ± 0.38 | -2.91 | 275,288,301 |
| Flowers102 | PromptSRC | 97.97 ± 0.20 | 77.45 ± 0.28 | 86.51 ± 0.21 | +0.00 | 236,249,262 |

六个适配方法×数据集的 Base 均值均提高，增幅为 24.18–29.67 个百分点。MaPLe 和 TCPT 的 New 均值在两个数据集均低于 CLIP，但其 H 同时高于 CLIP。该组合说明 H 的提升需要同时结合 Base、New 两列解释。PromptSRC 在 DTD 的 New 均值高于 CLIP 1.89 个百分点，在 Flowers102 与 CLIP 相等。[Clean 全指标与 CLIP 差值](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq1_clean_results.csv>)。

### 3.2 逐 seed 例外

- DTD MaPLe 的 seed 1 New 为 62.68%，较 CLIP 高 2.29 个百分点，seed 2/3 分别低 6.28/2.66 个百分点。DTD TCPT 的 seed 1/2/3 New 为 53.38%/60.99%/64.73%，相对 CLIP 为 −7.00/+0.60/+4.35 个百分点。[DTD Clean 逐 seed 对比](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq1_clean_seed_differences_vs_clip.csv>)。
- DTD PromptSRC 的平均 New 提升为 +1.89 个百分点，seed 2 的 New 为 59.66%，较 CLIP 低 0.72 个百分点。Flowers102 PromptSRC 的三个 seed 差值为 +0.284/0/−0.284 个百分点。[PromptSRC Clean 逐 seed 对比](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq1_clean_seed_differences_vs_clip.csv>)。
- Flowers102 的 MaPLe 和 TCPT 在三个 seed 下均提高 Base，同时三个 seed 的 New 均低于 CLIP。该数据集中的方向比 DTD 的对应 Clean New 观察更一致。筛选条件为 `dataset=oxford_flowers`、`method in maple,tcpt`、`corruption=clean`、`level=0`。[Flowers102 Clean 逐 seed 对比](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq1_clean_seed_differences_vs_clip.csv>)。

这些结果支持描述历史检查点在 Base 和 New 上的表现差异。当前设计未测量训练过程中两者如何相互影响。[正式逐 seed 表](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/execution/formal-v1-confirmed-01/audit/tables/base_new_h_metrics_per_seed.csv>)。

## 4 RQ2 图像退化鲁棒性

### 4.1 四类型、三级强度等权的总体结果

每行先在 seed 内平均 12 个条件，再统计三个 seed。New/H 为百分数，Drop 为相对自身 Clean 的百分点。[聚合前逐 seed 值](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_equal_weight_average_per_seed.csv>)，[聚合结果](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_equal_weight_average_summary.csv>)。

| 数据集 | 方法 | 退化 New (%) | 退化 H (%) | New Drop (pp) | H Drop (pp) |
| --- | --- | --- | --- | --- | --- |
| DTD | Zero-shot CLIP | 47.55 ± 0.00 | 44.64 ± 0.00 | 12.83 ± 0.00 | 11.95 ± 0.00 |
| DTD | MaPLe | 48.35 ± 3.93 | 55.19 ± 2.57 | 9.83 ± 0.66 | 12.10 ± 0.47 |
| DTD | MaPLe+TCPT | 48.73 ± 4.75 | 55.89 ± 2.97 | 10.97 ± 1.27 | 12.66 ± 0.59 |
| DTD | PromptSRC | 50.80 ± 1.06 | 57.70 ± 0.96 | 11.48 ± 1.42 | 13.42 ± 1.14 |
| Flowers102 | Zero-shot CLIP | 62.99 ± 0.00 | 61.17 ± 0.00 | 14.46 ± 0.00 | 13.29 ± 0.00 |
| Flowers102 | MaPLe | 60.37 ± 2.74 | 68.82 ± 2.30 | 12.42 ± 0.21 | 13.93 ± 0.55 |
| Flowers102 | MaPLe+TCPT | 62.18 ± 0.99 | 70.42 ± 0.55 | 12.36 ± 0.63 | 13.78 ± 0.52 |
| Flowers102 | PromptSRC | 62.11 ± 0.82 | 70.62 ± 0.37 | 15.34 ± 0.55 | 15.88 ± 0.24 |

Flowers102 的 TCPT 与 MaPLe 平均 New Drop 分别为 12.3582 和 12.4232 个百分点，相差仅 0.0650 个百分点。该表提供这三个 seed 的描述性点估计和离散程度。[高精度总体值](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_equal_weight_average_summary.csv>)。

### 4.2 必须随总体均值保留的逐类型结果

每种类型内部的 L1/L2/L3 各占 1/3。下表覆盖全部 32 个数据集×类型×方法组合，数值为均值 ± 三 seed 样本标准差。[逐类型逐 seed 值](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_corruption_type_per_seed.csv>)，[逐类型汇总](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_corruption_type_summary.csv>)。

| 数据集 | 退化类型 | 方法 | New (%) | H (%) | New Drop (pp) | H Drop (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| DTD | Noise | Zero-shot CLIP | 33.82 ± 0.00 | 33.57 ± 0.00 | 26.57 ± 0.00 | 23.02 ± 0.00 |
| DTD | Noise | MaPLe | 38.24 ± 4.95 | 43.59 ± 3.57 | 19.93 ± 1.62 | 23.70 ± 1.25 |
| DTD | Noise | MaPLe+TCPT | 39.35 ± 3.72 | 44.74 ± 2.66 | 20.36 ± 2.07 | 23.82 ± 1.96 |
| DTD | Noise | PromptSRC | 39.63 ± 1.12 | 45.11 ± 1.19 | 22.65 ± 1.64 | 26.01 ± 1.33 |
| DTD | Blur | Zero-shot CLIP | 39.49 ± 0.00 | 35.69 ± 0.00 | 20.89 ± 0.00 | 20.90 ± 0.00 |
| DTD | Blur | MaPLe | 44.06 ± 2.55 | 48.55 ± 1.24 | 14.12 ± 1.80 | 18.74 ± 1.46 |
| DTD | Blur | MaPLe+TCPT | 42.35 ± 4.56 | 47.94 ± 3.03 | 17.35 ± 1.64 | 20.62 ± 0.74 |
| DTD | Blur | PromptSRC | 43.30 ± 0.87 | 48.67 ± 0.60 | 18.97 ± 1.59 | 22.45 ± 1.34 |
| DTD | Gamma | Zero-shot CLIP | 59.30 ± 0.00 | 55.85 ± 0.00 | 1.09 ± 0.00 | 0.74 ± 0.00 |
| DTD | Gamma | MaPLe | 57.02 ± 4.05 | 66.21 ± 2.62 | 1.15 ± 0.27 | 1.08 ± 0.46 |
| DTD | Gamma | MaPLe+TCPT | 58.21 ± 5.33 | 67.37 ± 3.17 | 1.49 ± 0.63 | 1.18 ± 0.46 |
| DTD | Gamma | PromptSRC | 61.98 ± 1.70 | 70.61 ± 1.34 | 0.30 ± 1.04 | 0.51 ± 0.97 |
| DTD | JPEG | Zero-shot CLIP | 57.61 ± 0.00 | 53.45 ± 0.00 | 2.78 ± 0.00 | 3.14 ± 0.00 |
| DTD | JPEG | MaPLe | 54.07 ± 4.31 | 62.41 ± 2.91 | 4.11 ± 0.07 | 4.88 ± 0.28 |
| DTD | JPEG | MaPLe+TCPT | 55.01 ± 5.50 | 63.52 ± 3.58 | 4.70 ± 1.43 | 5.04 ± 0.81 |
| DTD | JPEG | PromptSRC | 58.28 ± 0.80 | 66.41 ± 0.85 | 4.00 ± 1.70 | 4.70 ± 1.12 |
| Flowers102 | Noise | Zero-shot CLIP | 50.40 ± 0.00 | 49.84 ± 0.00 | 27.04 ± 0.00 | 24.62 ± 0.00 |
| Flowers102 | Noise | MaPLe | 48.22 ± 2.94 | 55.23 ± 3.11 | 24.57 ± 0.24 | 27.51 ± 1.51 |
| Flowers102 | Noise | MaPLe+TCPT | 51.17 ± 2.48 | 57.82 ± 1.87 | 23.36 ± 2.26 | 26.38 ± 1.92 |
| Flowers102 | Noise | PromptSRC | 50.28 ± 1.93 | 57.69 ± 1.24 | 27.16 ± 1.68 | 28.82 ± 1.04 |
| Flowers102 | Blur | Zero-shot CLIP | 52.65 ± 0.00 | 50.18 ± 0.00 | 24.80 ± 0.00 | 24.29 ± 0.00 |
| Flowers102 | Blur | MaPLe | 53.09 ± 2.20 | 60.23 ± 2.04 | 19.70 ± 1.01 | 22.51 ± 0.47 |
| Flowers102 | Blur | MaPLe+TCPT | 54.96 ± 0.48 | 61.94 ± 0.39 | 19.58 ± 0.49 | 22.26 ± 0.77 |
| Flowers102 | Blur | PromptSRC | 53.31 ± 1.30 | 60.11 ± 0.72 | 24.14 ± 1.17 | 26.40 ± 0.77 |
| Flowers102 | Gamma | Zero-shot CLIP | 76.34 ± 0.00 | 73.40 ± 0.00 | 1.11 ± 0.00 | 1.06 ± 0.00 |
| Flowers102 | Gamma | MaPLe | 71.34 ± 3.13 | 81.35 ± 2.06 | 1.45 ± 0.58 | 1.39 ± 0.40 |
| Flowers102 | Gamma | MaPLe+TCPT | 73.16 ± 0.78 | 82.85 ± 0.56 | 1.38 ± 0.22 | 1.35 ± 0.27 |
| Flowers102 | Gamma | PromptSRC | 74.88 ± 0.45 | 84.51 ± 0.20 | 2.57 ± 0.17 | 2.00 ± 0.09 |
| Flowers102 | JPEG | Zero-shot CLIP | 72.58 ± 0.00 | 71.27 ± 0.00 | 4.87 ± 0.00 | 3.19 ± 0.00 |
| Flowers102 | JPEG | MaPLe | 68.82 ± 2.85 | 78.45 ± 2.15 | 3.97 ± 0.47 | 4.29 ± 0.29 |
| Flowers102 | JPEG | MaPLe+TCPT | 69.43 ± 0.96 | 79.06 ± 0.88 | 5.11 ± 0.44 | 5.14 ± 0.51 |
| Flowers102 | JPEG | PromptSRC | 69.96 ± 0.79 | 80.19 ± 0.44 | 7.49 ± 0.77 | 6.32 ± 0.54 |

DTD 的 Noise 与 Blur 类型均值均低于其 Gamma/JPEG 的对应绝对 New/H。例如 TCPT 的 Noise New 为 39.35%，Gamma 为 58.21%。Flowers102 同样呈现这一数值模式，TCPT 的 Noise New 为 51.17%，Gamma 为 73.16%。这些差异对应协议固定的各组三个参数，跨类型的参数量纲和覆盖范围各自独立。[全部类型均值](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_corruption_type_summary.csv>)。

逐类型领先方法存在数据集差异。DTD 的 New 类型均值由 PromptSRC 领先 Noise/Gamma/JPEG，MaPLe 领先 Blur。Flowers102 的 New 类型均值由 TCPT 领先 Noise/Blur，CLIP 领先 Gamma/JPEG。H 的类型均值中，DTD 四类型均为 PromptSRC 最高，Flowers102 Noise/Blur 为 TCPT 最高，Gamma/JPEG 为 PromptSRC 最高。[逐类型的 New/H 与 Drop 排序](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_type_rankings.csv>)。

### 4.3 各强度的领先方法与排序变化

下表列出全部 24 个退化条件中最高的 New/H 均值，以及最小的相对自身 Clean 的 New/H Drop。完整四方法名次、每个方法的绝对值和 Drop 均保存在链接的 CSV 中，涵盖每个等级及其实际参数。[各条件完整名次](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_condition_rankings.csv>)，[各条件绝对值、Drop 与标准差](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_condition_summary.csv>)，[正式逐强度表](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/execution/formal-v1-confirmed-01/audit/tables/corruption_strength_base_new_h.csv>)。

| 数据集 | 类型、等级与参数 | 最高 New (%) | 最高 H (%) | 最小 New Drop (pp) | 最小 H Drop (pp) |
| --- | --- | --- | --- | --- | --- |
| DTD | Noise L1 (σ=0.08) | PromptSRC 56.28 | PromptSRC 64.35 | MaPLe 3.74 | MaPLe 5.22 |
| DTD | Noise L2 (σ=0.18) | PromptSRC 42.35 | PromptSRC 47.81 | MaPLe+TCPT 17.87 | MaPLe+TCPT 21.37 |
| DTD | Noise L3 (σ=0.38) | MaPLe+TCPT 21.10 | MaPLe+TCPT 23.77 | MaPLe 37.80 | Zero-shot CLIP 38.67 |
| DTD | Blur L1 (σ px=1) | PromptSRC 59.98 | PromptSRC 68.05 | MaPLe 1.97 | MaPLe+TCPT 3.06 |
| DTD | Blur L2 (σ px=3) | MaPLe 47.10 | MaPLe 51.53 | MaPLe 11.07 | MaPLe 15.76 |
| DTD | Blur L3 (σ px=6) | MaPLe 28.86 | MaPLe 30.00 | MaPLe 29.31 | MaPLe 37.30 |
| DTD | Gamma L1 (γ=1.3) | PromptSRC 62.92 | PromptSRC 71.46 | PromptSRC -0.64 | PromptSRC -0.35 |
| DTD | Gamma L2 (γ=1.8) | PromptSRC 62.36 | PromptSRC 70.99 | PromptSRC -0.08 | PromptSRC 0.13 |
| DTD | Gamma L3 (γ=2.5) | PromptSRC 60.67 | PromptSRC 69.38 | PromptSRC 1.61 | Zero-shot CLIP 1.06 |
| DTD | JPEG L1 (quality=70) | PromptSRC 61.23 | PromptSRC 69.77 | Zero-shot CLIP 0.48 | Zero-shot CLIP 1.07 |
| DTD | JPEG L2 (quality=40) | PromptSRC 59.74 | PromptSRC 68.22 | Zero-shot CLIP 0.85 | Zero-shot CLIP 1.36 |
| DTD | JPEG L3 (quality=15) | PromptSRC 53.86 | PromptSRC 61.25 | Zero-shot CLIP 7.00 | Zero-shot CLIP 7.00 |
| Flowers102 | Noise L1 (σ=0.08) | Zero-shot CLIP 73.76 | PromptSRC 80.18 | Zero-shot CLIP 3.69 | Zero-shot CLIP 3.70 |
| Flowers102 | Noise L2 (σ=0.18) | MaPLe+TCPT 57.97 | MaPLe+TCPT 64.86 | MaPLe+TCPT 16.57 | Zero-shot CLIP 17.16 |
| Flowers102 | Noise L3 (σ=0.38) | MaPLe+TCPT 25.77 | MaPLe+TCPT 30.52 | MaPLe 48.58 | Zero-shot CLIP 53.00 |
| Flowers102 | Blur L1 (σ px=1) | Zero-shot CLIP 75.25 | PromptSRC 83.89 | MaPLe 2.10 | Zero-shot CLIP 1.58 |
| Flowers102 | Blur L2 (σ px=3) | MaPLe+TCPT 57.14 | MaPLe+TCPT 63.92 | MaPLe+TCPT 17.40 | MaPLe 20.06 |
| Flowers102 | Blur L3 (σ px=6) | MaPLe+TCPT 35.65 | MaPLe+TCPT 40.24 | MaPLe 38.70 | MaPLe+TCPT 43.96 |
| Flowers102 | Gamma L1 (γ=1.3) | Zero-shot CLIP 77.02 | PromptSRC 85.84 | MaPLe+TCPT 0.33 | Zero-shot CLIP -0.01 |
| Flowers102 | Gamma L2 (γ=1.8) | Zero-shot CLIP 76.38 | PromptSRC 84.82 | Zero-shot CLIP 1.06 | Zero-shot CLIP 0.65 |
| Flowers102 | Gamma L3 (γ=2.5) | Zero-shot CLIP 75.60 | PromptSRC 82.88 | Zero-shot CLIP 1.84 | MaPLe+TCPT 2.49 |
| Flowers102 | JPEG L1 (quality=70) | Zero-shot CLIP 75.60 | PromptSRC 83.88 | MaPLe 1.39 | Zero-shot CLIP 0.66 |
| Flowers102 | JPEG L2 (quality=40) | Zero-shot CLIP 74.68 | PromptSRC 82.28 | MaPLe 2.29 | Zero-shot CLIP 1.70 |
| Flowers102 | JPEG L3 (quality=15) | Zero-shot CLIP 67.45 | PromptSRC 74.41 | MaPLe 8.23 | Zero-shot CLIP 7.22 |

DTD Clean 的 New/H 领先者为 PromptSRC，Blur L2/L3 的两项领先者转为 MaPLe，Noise L3 转为 TCPT。Flowers102 Clean 的 New 为 CLIP 与 PromptSRC 并列，H 为 PromptSRC 最高，Noise L2/L3 和 Blur L2/L3 的 New/H 均转为 TCPT。Flowers102 的 Gamma 和 JPEG 各等级中，New 最高均为 CLIP，H 最高均为 PromptSRC。[含 Clean 的条件排序](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_condition_rankings.csv>)。

### 4.4 强度变化与负 Drop

按三 seed 均值逐条检查后，两个数据集、四方法、四类型的 New/H 曲线在 L1→L2、L2→L3 共 128 次比较中均为下降或相等。图 A 使用实际类型参数标记等级。Clean→L1 的上升集中于 Gamma，完整列于下表。[全部相邻等级差值](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_severity_transitions.csv>)。

| 数据集 | 方法 | 条件 | New Drop (pp) | H Drop (pp) | 正式汇总行 |
| --- | --- | --- | --- | --- | --- |
| DTD | PromptSRC | Gamma L1 (γ=1.3) | -0.6441 | -0.3459 | 29 |
| DTD | PromptSRC | Gamma L2 (γ=1.8) | -0.0805 | +0.1279 | 30 |
| DTD | MaPLe+TCPT | Gamma L1 (γ=1.3) | +0.2415 | -0.0764 | 42 |
| Flowers102 | Zero-shot CLIP | Gamma L1 (γ=1.3) | +0.4255 | -0.0060 | 55 |

该表包含所有负 New Drop 或负 H Drop 的条件均值。Flowers102 CLIP Gamma L1 的 H Drop 为 −0.0060 个百分点，DTD TCPT Gamma L1 的 H Drop 为 −0.0764 个百分点。保留这些小幅上升有助于准确呈现协议结果，当前数据未验证其成因。[负 Drop 原精度数据](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_negative_drop_conditions.csv>)，[正式条件汇总](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/execution/formal-v1-confirmed-01/audit/tables/clean_corrupted_metrics_summary.csv>)。

### 4.5 三种评价的对应关系

- **New Accuracy** 量化 New 候选集中的正确分类比例。平均退化结果的最优方法在 DTD 为 PromptSRC，在 Flowers102 为 CLIP。[New 的独立排序](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_average_rankings.csv>)。
- **H** 综合 Base 与 New。PromptSRC 在两个数据集的 Clean H 和平均退化 H 中均最高，Flowers102 的平均 New 同时低于 CLIP 0.88 个百分点。[Clean 与退化关键指标表](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/key_experiment_summary.csv>)。
- **New/H Drop** 量化各方法相对自身 Clean 的变化。DTD MaPLe 的平均 New 为 48.35%，低于 PromptSRC 的 50.80%，但 New Drop 为 9.83 个百分点，小于 PromptSRC 的 11.48。Flowers102 CLIP 的平均 H 为 61.17%，低于 PromptSRC 的 70.62%，H Drop 却分别为 13.29/15.88 个百分点。[绝对表现和 Drop 的分别比较](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_equal_weight_average_summary.csv>)。

## 5 RQ3 MaPLe 与 TCPT 的校准可靠性

### 5.1 Clean 和全部退化条件的绝对 ECE、NLL

全部数值为三 seed 均值 ± 样本标准差。ECE 为 10 bins、单位为百分数，NLL 为 nats/图像。条件顺序与图 C 一致。[正式条件汇总](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/execution/formal-v1-confirmed-01/audit/tables/clean_corrupted_metrics_summary.csv>)，[含绝对校准指标的条件表](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_condition_summary.csv>)。

| 数据集 | 条件 | MaPLe New ECE (%) | TCPT New ECE (%) | MaPLe New NLL | TCPT New NLL |
| --- | --- | --- | --- | --- | --- |
| DTD | Clean L0 | 14.28 ± 3.10 | 8.49 ± 4.28 | 1.5733 ± 0.1757 | 1.4337 ± 0.1967 |
| DTD | Noise L1 (σ=0.08) | 14.23 ± 4.56 | 8.74 ± 5.50 | 1.6945 ± 0.1975 | 1.5691 ± 0.1990 |
| DTD | Noise L2 (σ=0.18) | 22.04 ± 4.07 | 14.53 ± 6.95 | 2.3468 ± 0.2204 | 2.2247 ± 0.2914 |
| DTD | Noise L3 (σ=0.38) | 36.85 ± 10.99 | 31.00 ± 11.66 | 3.5599 ± 0.4026 | 3.4235 ± 0.4824 |
| DTD | Blur L1 (σ px=1) | 13.98 ± 3.49 | 7.23 ± 4.46 | 1.5644 ± 0.1428 | 1.4903 ± 0.2082 |
| DTD | Blur L2 (σ px=3) | 12.03 ± 3.13 | 9.48 ± 5.11 | 1.9686 ± 0.1062 | 1.9474 ± 0.1624 |
| DTD | Blur L3 (σ px=6) | 17.39 ± 3.37 | 13.92 ± 4.35 | 2.7486 ± 0.0894 | 2.6422 ± 0.1305 |
| DTD | Gamma L1 (γ=1.3) | 14.74 ± 2.36 | 8.51 ± 3.92 | 1.5854 ± 0.1725 | 1.4367 ± 0.2010 |
| DTD | Gamma L2 (γ=1.8) | 14.63 ± 2.17 | 8.72 ± 5.01 | 1.5927 ± 0.1640 | 1.4458 ± 0.2015 |
| DTD | Gamma L3 (γ=2.5) | 14.68 ± 2.72 | 8.72 ± 4.63 | 1.6123 ± 0.1526 | 1.4731 ± 0.2011 |
| DTD | JPEG L1 (quality=70) | 15.17 ± 3.03 | 8.92 ± 5.55 | 1.6076 ± 0.1759 | 1.4638 ± 0.1994 |
| DTD | JPEG L2 (quality=40) | 14.42 ± 2.62 | 8.50 ± 5.33 | 1.6500 ± 0.1835 | 1.5116 ± 0.1993 |
| DTD | JPEG L3 (quality=15) | 16.32 ± 2.29 | 9.57 ± 4.26 | 1.8864 ± 0.1848 | 1.7207 ± 0.1657 |
| Flowers102 | Clean L0 | 12.14 ± 3.05 | 9.93 ± 1.53 | 1.3647 ± 0.1172 | 1.3296 ± 0.0847 |
| Flowers102 | Noise L1 (σ=0.08) | 11.40 ± 3.68 | 8.66 ± 0.70 | 1.5262 ± 0.1370 | 1.5032 ± 0.1167 |
| Flowers102 | Noise L2 (σ=0.18) | 13.47 ± 3.88 | 8.03 ± 1.89 | 2.0707 ± 0.1683 | 1.9499 ± 0.1378 |
| Flowers102 | Noise L3 (σ=0.38) | 18.33 ± 2.26 | 16.72 ± 2.02 | 3.2566 ± 0.1761 | 3.0974 ± 0.1607 |
| Flowers102 | Blur L1 (σ px=1) | 11.43 ± 3.64 | 9.97 ± 2.54 | 1.4517 ± 0.1116 | 1.4085 ± 0.0915 |
| Flowers102 | Blur L2 (σ px=3) | 11.90 ± 6.24 | 11.45 ± 1.91 | 1.9971 ± 0.1416 | 1.9768 ± 0.0601 |
| Flowers102 | Blur L3 (σ px=6) | 16.47 ± 6.28 | 19.02 ± 2.18 | 2.8329 ± 0.1488 | 2.9151 ± 0.0632 |
| Flowers102 | Gamma L1 (γ=1.3) | 12.39 ± 3.32 | 10.13 ± 1.44 | 1.4102 ± 0.1232 | 1.3723 ± 0.0879 |
| Flowers102 | Gamma L2 (γ=1.8) | 12.87 ± 3.64 | 10.64 ± 1.52 | 1.4867 ± 0.1337 | 1.4476 ± 0.0859 |
| Flowers102 | Gamma L3 (γ=2.5) | 12.52 ± 3.31 | 10.68 ± 1.76 | 1.5905 ± 0.1336 | 1.5514 ± 0.0824 |
| Flowers102 | JPEG L1 (quality=70) | 11.88 ± 3.49 | 10.56 ± 2.30 | 1.3831 ± 0.1084 | 1.4014 ± 0.0931 |
| Flowers102 | JPEG L2 (quality=40) | 11.20 ± 3.46 | 9.79 ± 1.98 | 1.4343 ± 0.1485 | 1.4487 ± 0.0864 |
| Flowers102 | JPEG L3 (quality=15) | 13.07 ± 3.11 | 11.83 ± 2.16 | 1.7260 ± 0.1764 | 1.7827 ± 0.0787 |

### 5.2 同 seed 配对差值

先在同一 seed 内计算 TCPT−MaPLe，再统计三 seed 均值和样本标准差。ECE、New、H 差值采用百分点，NLL 差值采用 nats/图像。最后一列为正式配对 CSV 的物理行号。[正式同 seed 配对表](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/execution/formal-v1-confirmed-01/audit/tables/maple_tcpt_paired_per_seed.csv>)，[配对差值统计](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq3_paired_condition_summary.csv>)。

| 数据集 | 条件 | ΔECE10 (pp) | ΔNLL | ΔNew (pp) | ΔH (pp) | 正式配对行 |
| --- | --- | --- | --- | --- | --- | --- |
| DTD | Clean L0 | -5.79 ± 5.90 | -0.1396 ± 0.3451 | +1.53 ± 9.38 | +1.26 ± 5.74 | 2,15,28 |
| DTD | Noise L1 (σ=0.08) | -5.49 ± 7.44 | -0.1254 ± 0.3566 | +0.68 ± 9.99 | +1.20 ± 6.67 | 3,16,29 |
| DTD | Noise L2 (σ=0.18) | -7.51 ± 10.76 | -0.1221 ± 0.4709 | +1.89 ± 8.10 | +1.79 ± 5.43 | 4,17,30 |
| DTD | Noise L3 (σ=0.38) | -5.85 ± 22.30 | -0.1364 ± 0.7886 | +0.72 ± 7.86 | +0.46 ± 4.61 | 5,18,31 |
| DTD | Blur L1 (σ px=1) | -6.75 ± 5.02 | -0.0741 ± 0.3154 | +1.25 ± 8.35 | +1.36 ± 5.11 | 6,19,32 |
| DTD | Blur L2 (σ px=3) | -2.55 ± 3.74 | -0.0212 ± 0.2083 | -3.10 ± 8.24 | -1.64 ± 4.85 | 7,20,33 |
| DTD | Blur L3 (σ px=6) | -3.47 ± 1.06 | -0.1063 ± 0.0841 | -3.26 ± 4.45 | -1.57 ± 2.71 | 8,21,34 |
| DTD | Gamma L1 (γ=1.3) | -6.22 ± 5.04 | -0.1487 ± 0.3453 | +1.81 ± 9.00 | +1.69 ± 5.85 | 9,22,35 |
| DTD | Gamma L2 (γ=1.8) | -5.92 ± 5.39 | -0.1469 ± 0.3390 | +0.93 ± 9.07 | +0.88 ± 5.72 | 10,23,36 |
| DTD | Gamma L3 (γ=2.5) | -5.96 ± 5.54 | -0.1391 ± 0.3313 | +0.85 ± 8.61 | +0.91 ± 5.17 | 11,24,37 |
| DTD | JPEG L1 (quality=70) | -6.26 ± 6.58 | -0.1438 ± 0.3545 | +1.25 ± 9.80 | +1.07 ± 6.41 | 12,25,38 |
| DTD | JPEG L2 (quality=40) | -5.92 ± 6.41 | -0.1385 ± 0.3618 | +1.01 ± 9.88 | +1.19 ± 6.69 | 13,26,39 |
| DTD | JPEG L3 (quality=15) | -6.75 ± 6.33 | -0.1657 ± 0.3473 | +0.56 ± 9.05 | +1.04 ± 5.76 | 14,27,40 |
| Flowers102 | Clean L0 | -2.20 ± 3.06 | -0.0351 ± 0.0494 | +1.75 ± 3.03 | +1.46 ± 2.29 | 41,54,67 |
| Flowers102 | Noise L1 (σ=0.08) | -2.75 ± 3.30 | -0.0230 ± 0.0758 | +2.34 ± 3.62 | +1.74 ± 2.86 | 42,55,68 |
| Flowers102 | Noise L2 (σ=0.18) | -5.44 ± 2.36 | -0.1208 ± 0.1467 | +4.96 ± 2.54 | +3.77 ± 2.10 | 43,56,69 |
| Flowers102 | Noise L3 (σ=0.38) | -1.61 ± 0.96 | -0.1592 ± 0.1443 | +1.56 ± 1.78 | +2.24 ± 1.58 | 44,57,70 |
| Flowers102 | Blur L1 (σ px=1) | -1.46 ± 4.25 | -0.0432 ± 0.0637 | +1.39 ± 3.49 | +1.04 ± 2.51 | 45,58,71 |
| Flowers102 | Blur L2 (σ px=3) | -0.45 ± 7.74 | -0.0203 ± 0.0816 | +2.65 ± 1.97 | +1.23 ± 1.81 | 46,59,72 |
| Flowers102 | Blur L3 (σ px=6) | +2.54 ± 8.38 | +0.0821 ± 0.1904 | +1.56 ± 0.57 | +2.86 ± 1.10 | 47,60,73 |
| Flowers102 | Gamma L1 (γ=1.3) | -2.26 ± 3.49 | -0.0379 ± 0.0523 | +1.84 ± 3.41 | +1.45 ± 2.54 | 48,61,74 |
| Flowers102 | Gamma L2 (γ=1.8) | -2.23 ± 4.18 | -0.0392 ± 0.0648 | +1.91 ± 3.83 | +1.54 ± 2.57 | 49,62,75 |
| Flowers102 | Gamma L3 (γ=2.5) | -1.83 ± 4.13 | -0.0391 ± 0.0740 | +1.70 ± 3.11 | +1.52 ± 2.00 | 50,63,76 |
| Flowers102 | JPEG L1 (quality=70) | -1.33 ± 4.26 | +0.0183 ± 0.0331 | +1.04 ± 3.40 | +0.84 ± 2.41 | 51,64,77 |
| Flowers102 | JPEG L2 (quality=40) | -1.42 ± 4.41 | +0.0145 ± 0.0681 | +0.87 ± 3.98 | +0.76 ± 3.20 | 52,65,78 |
| Flowers102 | JPEG L3 (quality=15) | -1.24 ± 3.22 | +0.0566 ± 0.1138 | -0.07 ± 3.68 | +0.21 ± 3.45 | 53,66,79 |

DTD 的 13 个条件均有负的平均 ΔECE10 和 ΔNLL。Blur L2/L3 的 ΔNew 为 −3.10/−3.26 个百分点，ΔH 为 −1.64/−1.57 个百分点。因此，校准指标的均值改善与分类准确率的变化需要同时展示。其余 DTD 条件的平均 ΔNew、ΔH 均为正。[DTD 全部条件的四指标配对差值](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq3_paired_condition_summary.csv>)。

Flowers102 的 13 个条件中有 12 个平均 ΔECE10 为负，9 个平均 ΔNLL 为负。Blur L3 的两项校准指标同时上升，三个 JPEG 等级均呈 ECE 下降、NLL 上升。平均 ΔNew 在 12 个条件为正，JPEG L3 为 −0.0709 个百分点，全部 13 个条件的平均 ΔH 为正。[Flowers102 条件差值](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq3_paired_condition_summary.csv>)。

DTD 在 12 个退化条件等权后的平均 ΔECE10/ΔNLL 为 −5.72 个百分点/−0.1223，平均 ΔNew 为 +0.38 个百分点。Flowers102 对应为 −1.62 个百分点/−0.0259、+1.81 个百分点。逐条件的反转及分歧应随这些平均值保留。[退化条件等权配对结果](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq3_paired_average_summary.csv>)，[逐类型配对结果](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq3_paired_type_summary.csv>)。

### 5.3 seed 方向差异

DTD 的 13 个条件中，9 个条件的 ΔECE10 在 seed 间同时出现正值和负值，12 个条件的 ΔNLL 同时出现正值和负值。Flowers102 对应为 11/13 和 13/13。所有 78 个逐 seed 配对均保留在 CSV 和图 C，条件方向计数见汇总表。[全部 78 个配对](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq3_paired_condition_per_seed.csv>)，[逐条件 seed 方向计数](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq3_paired_condition_summary.csv>)。

下表保留对正文解释最重要的具体 seed。所有值均为 TCPT−MaPLe。[正式同 seed 配对表](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/execution/formal-v1-confirmed-01/audit/tables/maple_tcpt_paired_per_seed.csv>)。

| 数据集 | 条件 | seed | ΔECE10 (pp) | ΔNLL | ΔNew (pp) | ΔH (pp) | 正式配对行 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DTD | Clean L0 | 1 | +0.2479 | +0.25453 | -9.2995 | -5.3624 | 2 |
| DTD | Clean L0 | 2 | -11.5322 | -0.28548 | +6.8841 | +4.7247 | 15 |
| DTD | Clean L0 | 3 | -6.0787 | -0.38779 | +7.0048 | +4.4213 | 28 |
| DTD | Blur L3 (σ px=6) | 1 | -2.3565 | -0.01406 | -8.3333 | -4.6700 | 8 |
| DTD | Blur L3 (σ px=6) | 2 | -3.5875 | -0.17864 | +0.0000 | +0.2933 | 21 |
| DTD | Blur L3 (σ px=6) | 3 | -4.4749 | -0.12630 | -1.4493 | -0.3229 | 34 |
| Flowers102 | Blur L3 (σ px=6) | 1 | -4.4355 | +0.05555 | +2.1277 | +3.7562 | 47 |
| Flowers102 | Blur L3 (σ px=6) | 2 | +11.8388 | +0.28439 | +0.9929 | +1.6379 | 60 |
| Flowers102 | Blur L3 (σ px=6) | 3 | +0.2260 | -0.09362 | +1.5603 | +3.1852 | 73 |
| Flowers102 | JPEG L3 (quality=15) | 1 | -0.6984 | +0.18107 | -3.0496 | -1.2617 | 53 |
| Flowers102 | JPEG L3 (quality=15) | 2 | +1.6782 | +0.03100 | -1.2057 | -2.2567 | 66 |
| Flowers102 | JPEG L3 (quality=15) | 3 | -4.6856 | -0.04216 | +4.0426 | +4.1507 | 79 |

DTD Clean seed 1 的 ΔNew 为 −9.30 个百分点，seed 2/3 为 +6.88/+7.00。DTD Blur L3 的三个 seed 均降低 ECE 与 NLL，ΔNew 分别为 −8.33/0/−1.45 个百分点。Flowers102 Blur L3 的 ΔECE10 分别为 −4.44/+11.84/+0.23 个百分点，ΔNLL 为 +0.0555/+0.2844/−0.0936。三 seed 均值的方向不足以覆盖这些逐 seed 表现。[上述条件的逐 seed 记录](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq3_paired_condition_per_seed.csv>)。

### 5.4 10/15/20 bins 敏感性

78 个 seed×条件的 ΔECE 符号在三种分箱下均一致，26 个条件均值也均一致。Flowers102 Blur L3 的正平均 ΔECE 在 15/20 bins 下保留，DTD 全部条件的负平均 ΔECE 也保留。该检查覆盖本次三种等宽分箱选择，幅度变化见图 S1 和原精度 CSV。[逐 seed 检查](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq3_binning_sensitivity_per_seed.csv>)，[均值检查](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq3_binning_sensitivity_mean.csv>)。

## 6 跨数据集成立的观察与例外

| 观察 | 跨数据集情况 | 必须保留的条件 |
| --- | --- | --- |
| MaPLe/TCPT Clean Base 均值提高、New 均值低于 CLIP | 两数据集均成立 | DTD 部分 seed 的 New 高于 CLIP |
| PromptSRC 的 Clean H 与平均退化 H 最高 | 两数据集均成立 | 特定退化条件的 H 领先者会变化 |
| Noise/Blur 类型均值低于 Gamma/JPEG | 本协议两数据集均呈该模式 | 各类型使用不同参数量纲和范围 |
| 最小平均 New Drop 与最高平均 New 对应不同方法 | 两数据集均成立 | Flowers102 TCPT 与 MaPLe 的 Drop 差仅 0.0650 pp |
| TCPT 相对 MaPLe 平均退化 ECE/NLL 改善 | 两数据集的等权均值均成立 | Flowers102 Blur L3、JPEG 以及大量 seed 方向例外 |
| 强度内部 New/H 均值随 L1→L3 非增 | 两数据集、全部方法和类型均成立 | Clean→Gamma L1 的若干小幅上升 |

这些跨数据集判断分别对应上述 Clean、逐类型、排序、配对和强度表，全部采用同一统计口径。[Clean](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq1_clean_results.csv>)，[类型](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_corruption_type_summary.csv>)，[平均排序](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_average_rankings.csv>)，[校准例外](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq3_paired_condition_summary.csv>)，[强度变化](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_severity_transitions.csv>)。

## 7 面向 2000 字正文的取舍

### 7.1 正文优先保留

1. 约 200–250 字交代 ViT-B/16、两数据集、固定历史检查点、Base/New 候选规则、四类三级退化和三 seed 聚合。表 1 的注释交代等权与单位。
2. RQ1 约 350–450 字，使用 Clean 表说明 Base/New 表现差异，保留 MaPLe/TCPT 相对 CLIP 的 New 差值和 PromptSRC 的数据集例外。
3. RQ2 约 550–650 字，使用图 A 和表 1，同时报告绝对 New/H 与自身 Clean Drop，举 DTD Blur L3、Flowers102 的类型差异作为排序变化证据。
4. RQ3 约 450–550 字，使用图 C，说明 Clean 与平均校准差值、Flowers102 Blur L3/JPEG 的反转，以及 DTD Clean seed 1 的相反方向。
5. 约 150–200 字说明三 seed 描述性结果、有限数据集和分箱检查范围。具体篇幅可随课程正文统计规则调整。

正文图表优先采用表 1、图 A、图 C。图 B 可用于强化绝对表现和保持程度的解释，图 D 适合方法说明或 PPT。详细图注和使用顺序见图表计划。[图表计划](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/PAPER_FIGURE_PLAN.md>)。

### 7.2 附录或代码实验报告保留

- 全部 96 行数据集×方法×退化条件结果的均值、样本标准差、Base/New/H 与 Drop，以及每个条件的完整名次。[正式逐强度表](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/execution/formal-v1-confirmed-01/audit/tables/corruption_strength_base_new_h.csv>)，[全指标条件表](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_condition_summary.csv>)，[完整名次](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_condition_rankings.csv>)。
- 全部 78 个同 seed 配对、逐类型配对、三种 ECE 分箱的数值和图 S1。[全部配对](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq3_paired_condition_per_seed.csv>)，[类型配对](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq3_paired_type_summary.csv>)，[分箱数值](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq3_binning_sensitivity_per_seed.csv>)。
- 负 Drop、小幅变化、固定样例的逐像素证据、统计脚本、文件哈希和环境记录。[负 Drop](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq2_negative_drop_conditions.csv>)，[样例来源](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/assets/provenance.json>)，[分析验收](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/ANALYSIS_VALIDATION.json>)。

## 8 当前实验无法建立的解释与因果判断

- Base 与 New 的均值变化属于这些固定检查点的观测关系，训练过程中的必然权衡、过拟合成因和最佳训练策略尚未由本实验验证。
- TCPT 的改动包含历史方法和检查点差异，当前数据未分离温度、提示特征、损失或训练路径各自对结果的因果贡献。
- Noise/Blur 下的退化不能直接证明模型依赖纹理或形状，Gamma/JPEG 的表现也不足以建立语义先验或低频机制解释。
- ECE 在 10/15/20 bins 下保持差值方向，仅覆盖这三种分箱。错误样本置信度的具体分布、真实部署风险和全部校准性质尚未在本报告中建立。
- 三个历史训练 seed、共享测试集和共享退化图像形成相关观测。本轮仅报告描述性均值、样本标准差和配对方向，统计显著性及更广泛总体中的优越性需要额外设计支持。
- 每张图像的 Noise 场由协议固定，三 seed 的波动来自模型实验种子。对退化随机场分布的重复采样方差尚未测量。
- 四类型三级等权均值对应本课程协议，真实场景中的退化频率、混合退化、其他数据集、主干和检查点尚未被覆盖。
- Base/New Accuracy 采用各自历史候选集。当前数据未建立全部类别联合候选条件下的分类性能。

## 9 图像样例、复现与文件索引

### 9.1 图 D 的真实样例来源

固定选取正式 `clip/seed1/base` 导出中的首张图像，DTD 为 `dtd/images/banded/banded_0060.jpg`，Flowers102 为 `oxford_flowers/jpg/image_01030.jpg`。原 JPEG 当前未在本地备份中找到，图 D 从已有无损图像副本恢复其 Resize/CenterCrop 后的 224×224 RGB，再调用冻结 V1.0 实际退化实现。Clean 加 12 个退化的两张样例共 26 个像素 SHA256 均与正式 metadata 完全一致。恢复副本仅提供图像像素，所有数值统计均来自正式运行。[26 张样例的完整逐图证据](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/assets/provenance.json>)，[样例生成与核验脚本](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/prepare_examples.py>)。

### 9.2 复现入口

使用独立分析环境运行 `build_analysis.py`、`render_figures.py`、`write_reports.py`、`validate_analysis.py`。图像恢复脚本单独使用冻结的 `env/course-v1` CPU 环境。数值分析环境与图像处理环境版本记录均已保存，上述脚本将分析输出写入本目录。图像脚本另读取冻结退化代码及已核验的无损图像副本。[分析环境记录](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/analysis_environment.json>)，[图像处理版本](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/assets/provenance.json>)，[精确复现命令](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/REPRODUCE.ps1>)。

| 交付 | 位置 |
| --- | --- |
| 简洁关键实验表 | [可复用 CSV](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/key_experiment_summary.csv>) |
| 论文图 A–D、表 1、图 S1 | [PNG / PDF / SVG](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/figures/paper>) |
| PPT 单数据集拆分图 | [PNG / SVG](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/figures/ppt>) |
| 图表来源与 SHA256 | [图表清单](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/figures_manifest.json>) |
| 汇总与配对复核 | [验收 JSON](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/ANALYSIS_VALIDATION.json>) |
| 推荐顺序、完整图注 | [图表计划](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/PAPER_FIGURE_PLAN.md>) |

分析验收完成后即结束本轮工作，后续论文、PPT 编排和研究解释由单独阶段决定。
