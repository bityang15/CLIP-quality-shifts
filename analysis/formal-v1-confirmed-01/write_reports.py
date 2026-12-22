"""Write evidence-linked reports from the accepted, seed-level analysis tables."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
TABLES = OUT / "tables"
SOURCE = ROOT / "execution/formal-v1-confirmed-01/audit"
METHODS = ("clip", "maple", "tcpt", "promptsrc")
DATASETS = ("dtd", "oxford_flowers")
TYPES = ("gaussian_noise", "gaussian_blur", "gamma_darkening", "jpeg_compression")
METHOD_NAMES = {"clip": "Zero-shot CLIP", "maple": "MaPLe", "tcpt": "MaPLe+TCPT", "promptsrc": "PromptSRC"}
DATASET_NAMES = {"dtd": "DTD", "oxford_flowers": "Flowers102"}
TYPE_NAMES = {"clean": "Clean", "gaussian_noise": "Noise", "gaussian_blur": "Blur",
              "gamma_darkening": "Gamma", "jpeg_compression": "JPEG"}
PARAMETERS = {"gaussian_noise": ("σ", (0.08, 0.18, 0.38)), "gaussian_blur": ("σ px", (1, 3, 6)),
              "gamma_darkening": ("γ", (1.3, 1.8, 2.5)), "jpeg_compression": ("quality", (70, 40, 15))}
CONDITIONS = [("clean", 0)] + [(name, level) for name in TYPES for level in (1, 2, 3)]


def link(path, label):
    return f"[{label}](<{path.as_posix()}>)"


def derived(name, label="派生数据"):
    return link(TABLES / name, label)


def formal(name, label="正式证据"):
    return link(SOURCE / "tables" / name, label)


def markdown_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def stats(row, metric, digits=2, suffix="", signed=False):
    mean = row[metric + "_mean" + suffix]
    deviation = row[metric + "_std" + suffix]
    return f"{mean:+.{digits}f} ± {deviation:.{digits}f}" if signed else f"{mean:.{digits}f} ± {deviation:.{digits}f}"


def condition_label(corruption, level):
    if corruption == "clean":
        return "Clean L0"
    parameter, values = PARAMETERS[corruption]
    return f"{TYPE_NAMES[corruption]} L{level} ({parameter}={values[level-1]:g})"


def main():
    clean = pd.read_csv(TABLES / "rq1_clean_results.csv").set_index(["dataset", "method"])
    overall = pd.read_csv(TABLES / "rq2_equal_weight_average_summary.csv").set_index(["dataset", "method"])
    by_type = pd.read_csv(TABLES / "rq2_corruption_type_summary.csv").set_index(["dataset", "method", "corruption"])
    conditions = pd.read_csv(TABLES / "rq2_condition_summary.csv").set_index(["dataset", "method", "corruption", "level"])
    pairs = pd.read_csv(TABLES / "rq3_paired_condition_summary.csv").set_index(["dataset", "corruption", "level"])
    pair_seed = pd.read_csv(TABLES / "rq3_paired_condition_per_seed.csv").set_index(["dataset", "corruption", "level", "seed"])
    negative = pd.read_csv(TABLES / "rq2_negative_drop_conditions.csv")
    facts = json.loads((OUT / "analysis_facts.json").read_text(encoding="utf-8"))
    source_hashes = json.loads((OUT / "formal_source_hashes_before.json").read_text(encoding="utf-8"))

    clean_rows = []
    average_rows = []
    type_rows = []
    for dataset in DATASETS:
        for method in METHODS:
            row = clean.loc[(dataset, method)]
            new_difference = float(row.new_accuracy_minus_clip_mean)
            if abs(new_difference) < 1e-10:
                new_difference = 0.0
            clean_rows.append([DATASET_NAMES[dataset], METHOD_NAMES[method], stats(row, "base_accuracy"),
                               stats(row, "new_accuracy"), stats(row, "h"),
                               f"{new_difference:+.2f}", row.formal_source_rows])
            row = overall.loc[(dataset, method)]
            average_rows.append([DATASET_NAMES[dataset], METHOD_NAMES[method], stats(row, "new_accuracy"),
                                 stats(row, "h"), stats(row, "new_accuracy_drop_pp"), stats(row, "h_drop_pp")])
        for corruption in TYPES:
            for method in METHODS:
                row = by_type.loc[(dataset, method, corruption)]
                type_rows.append([DATASET_NAMES[dataset], TYPE_NAMES[corruption], METHOD_NAMES[method],
                                  stats(row, "new_accuracy"), stats(row, "h"),
                                  stats(row, "new_accuracy_drop_pp"), stats(row, "h_drop_pp")])

    winner_rows = []
    for dataset in DATASETS:
        for corruption, level in CONDITIONS[1:]:
            maxima = []
            for metric, higher_is_better in (("new_accuracy", True), ("h", True),
                                             ("new_accuracy_drop_pp", False), ("h_drop_pp", False)):
                values = {method: conditions.loc[(dataset, method, corruption, level), metric + "_mean"] for method in METHODS}
                best = max(values.values()) if higher_is_better else min(values.values())
                winners = " = ".join(METHOD_NAMES[method] for method, value in values.items() if abs(value-best) < 1e-10)
                maxima.append(f"{winners} {best:.2f}")
            winner_rows.append([DATASET_NAMES[dataset], condition_label(corruption, level), *maxima])

    negative_rows = [[DATASET_NAMES[row.dataset], METHOD_NAMES[row.method], condition_label(row.corruption, row.level),
                      f"{row.new_accuracy_drop_pp_mean:+.4f}", f"{row.h_drop_pp_mean:+.4f}", row.source_row]
                     for row in negative.itertuples()]

    absolute_pair_rows = []
    paired_rows = []
    for dataset in DATASETS:
        for corruption, level in CONDITIONS:
            maple = conditions.loc[(dataset, "maple", corruption, level)]
            tcpt = conditions.loc[(dataset, "tcpt", corruption, level)]
            absolute_pair_rows.append([DATASET_NAMES[dataset], condition_label(corruption, level),
                                       stats(maple, "new_ece_10"), stats(tcpt, "new_ece_10"),
                                       stats(maple, "new_nll", 4), stats(tcpt, "new_nll", 4)])
            row = pairs.loc[(dataset, corruption, level)]
            paired_rows.append([DATASET_NAMES[dataset], condition_label(corruption, level),
                                stats(row, "tcpt_minus_maple_new_ece_10", signed=True),
                                stats(row, "tcpt_minus_maple_new_nll", 4, signed=True),
                                stats(row, "tcpt_minus_maple_new_accuracy", signed=True),
                                stats(row, "tcpt_minus_maple_h", signed=True), row.formal_source_rows])

    seed_rows = []
    for dataset, corruption, level in (("dtd", "clean", 0), ("dtd", "gaussian_blur", 3),
                                       ("oxford_flowers", "gaussian_blur", 3), ("oxford_flowers", "jpeg_compression", 3)):
        for seed in (1, 2, 3):
            row = pair_seed.loc[(dataset, corruption, level, seed)]
            seed_rows.append([DATASET_NAMES[dataset], condition_label(corruption, level), seed,
                              f"{row.tcpt_minus_maple_new_ece_10:+.4f}", f"{row.tcpt_minus_maple_new_nll:+.5f}",
                              f"{row.tcpt_minus_maple_new_accuracy:+.4f}", f"{row.tcpt_minus_maple_h:+.4f}", int(row.source_row)])

    summary_link = formal("clean_corrupted_metrics_summary.csv", "正式条件汇总")
    seed_link = formal("base_new_h_metrics_per_seed.csv", "正式逐 seed 表")
    pair_link = formal("maple_tcpt_paired_per_seed.csv", "正式同 seed 配对表")
    strength_link = formal("corruption_strength_base_new_h.csv", "正式逐强度表")
    report = f"""# CLIP 图像退化评测的论文结果分析

正式运行采用 `formal-v1-confirmed-01`。本报告整理 RQ1、RQ2、RQ3 的描述性证据，供论文和 PPT 取材。所有统计数据均来自已验收的正式运行，分析日期为 2026 年 11 月 17 日。

## 1 数据范围、统计口径与核验

### 1.1 证据范围

正式验收包含 576 份退化导出、48 份复用的 Clean 导出，覆盖两个数据集、四种方法、三个 seed、Base/New 分组。优先读取的四张 CSV 共含 104 行条件汇总、96 行退化强度汇总、312 行逐 seed 指标和 78 行 MaPLe/TCPT 配对结果。原始 logits 的独立复算证据沿用正式验收报告，本轮重新计算了汇总均值、样本标准差和配对差值。{link(SOURCE / 'verification_report.json', '正式验收记录')}，{link(SOURCE / 'INDEPENDENT_RECOMPUTATION_REPORT.md', '正式独立复算报告')}，{link(OUT / 'analysis_facts.json', '本轮统计复核')}。

本轮核对了两个正式来源目录中的 {len(source_hashes)} 个文件，分析前后 SHA256 一致。逐 seed 表重算后，与正式汇总表的最大绝对差为 {facts['maximum_summary_recalculation_error']:.3g}。分析交付均保存在本目录，绘图依赖单独保存在 `env/paper-libs`。{link(OUT / 'ANALYSIS_VALIDATION.json', '本轮验收记录')}，{link(OUT / 'formal_source_hashes_before.json', '正式来源哈希快照')}。

### 1.2 度量与聚合

- Base Accuracy、New Accuracy、H 采用百分数。H 在每个 seed、每个条件下按 `2 × Base × New / (Base + New)` 计算，再汇总三个 seed。
- Accuracy Drop 与 H Drop 采用百分点，定义为同方法、同数据集、同 seed 的 Clean 值减去退化值。负值完整保留。
- 每个 seed 先对一种退化的三个等级各取 1/3 权重，再对四种退化各取 1/4 权重。均值和样本标准差均由完成聚合后的三个 seed 数值计算，`ddof=1`。
- New ECE 使用 10 bins，表中绝对 ECE 采用百分数，配对 ΔECE 采用百分点。NLL 采用自然对数，单位为 nats/图像。
- 所有配对差值采用 `MaPLe+TCPT − MaPLe`。ΔECE、ΔNLL 为负表示该指标减小，ΔNew、ΔH 为正表示该指标增加。
- 三个 seed 作为同一实验协议下的训练种子描述。Zero-shot CLIP 在三个 seed 标签下使用相同冻结模型、模板和输入，零标准差来自重复的相同预测。图中的波动表示这些 seed 的观测离散程度。
- 各退化内部的 L1、L2、L3 按协议排序。Noise 的 σ 为 0.08/0.18/0.38，Blur 的 σ 为 1/3/6 px，Gamma 的 γ 为 1.3/1.8/2.5，JPEG 的 quality 为 70/40/15。跨类型的 L 数字仅是各自协议中的等级标签。

以上聚合由独立分析脚本实现，完整保留全部方法、seed、类型和强度。排序时使用 1e-10 个百分点识别浮点数相等，原始数值保持完整精度。{link(OUT / 'build_analysis.py', '统计脚本')}，{derived('rq2_equal_weight_average_per_seed.csv', '等权聚合的逐 seed 结果')}。

## 2 最重要的八个数值发现

1. **Clean Base 提升与 New 降低在 MaPLe、TCPT 的均值中同时出现。** DTD 的 MaPLe/TCPT Base 为 80.02%/80.86%，高于 CLIP 的 53.24%，New 为 58.17%/59.70%，低于 CLIP 的 60.39%。Flowers102 对应 Base 为 95.88%/96.74%，CLIP 为 71.70%，New 为 72.79%/74.54%，CLIP 为 77.45%。这些观察限定于 Clean L0。{derived('rq1_clean_results.csv', 'RQ1 Clean 表')}，{seed_link}。

2. **PromptSRC 的 Clean H 在两个数据集均最高，New 的优势具有数据集差异。** DTD 的 Clean New/H 为 62.28%/71.12%，Flowers102 为 77.45%/86.51%。Flowers102 的 Clean New 均值与 CLIP 相等，逐 seed 相对 CLIP 为 +0.284/0/−0.284 个百分点。{derived('rq1_clean_results.csv', 'Clean 均值与标准差')}，{derived('rq1_clean_seed_differences_vs_clip.csv', 'Clean 逐 seed 差值')}。

3. **平均退化 New、H 和 Drop 的最优方法分开出现。** 12 个条件等权后，DTD 的最高 New 为 PromptSRC 50.80%，最小 New Drop 为 MaPLe 9.83 个百分点。Flowers102 的最高 New 为 CLIP 62.99%，最小 New Drop 为 TCPT 12.36 个百分点。两个数据集的最高 H 均为 PromptSRC，分别为 57.70%/70.62%，最小 H Drop 均为 CLIP，分别为 11.95/13.29 个百分点。{derived('rq2_equal_weight_average_summary.csv', '12 条件等权汇总')}，{derived('rq2_average_rankings.csv', '四种指标的分别排序')}。

4. **严重退化会改变领先方法。** DTD 的 Blur L3 (σ=6 px) 下，MaPLe 的 New/H 为 {conditions.loc[('dtd','maple','gaussian_blur',3),'new_accuracy_mean']:.2f}%/{conditions.loc[('dtd','maple','gaussian_blur',3),'h_mean']:.2f}%，均最高。DTD 的 Noise L3 (σ=0.38) 下，TCPT 的 New/H 为 21.10%/23.77%，均最高。Flowers102 的 Blur L3 下，TCPT 的 New/H 为 {conditions.loc[('oxford_flowers','tcpt','gaussian_blur',3),'new_accuracy_mean']:.2f}%/{conditions.loc[('oxford_flowers','tcpt','gaussian_blur',3),'h_mean']:.2f}%，均最高。{derived('rq2_condition_rankings.csv', '全部条件排序')}，{strength_link}。

5. **强度曲线包含小幅负 Drop。** 三 seed 均值在每种退化内部从 L1 到 L2、L2 到 L3 的 128 次 New/H 比较均未上升。Clean 到 Gamma L1 则存在四次上升，其中 DTD PromptSRC 的 New 提高 0.6441 个百分点，H 提高 0.3459 个百分点，Gamma L2 的 New Drop 仍为 −0.0805 个百分点。{derived('rq2_severity_transitions.csv', '逐强度变化')}，{derived('rq2_negative_drop_conditions.csv', '全部负 Drop 条件')}。

6. **TCPT 的校准均值改善伴随明显 seed 差异。** DTD Clean 的配对 ΔECE10/ΔNLL 为 −5.79 个百分点/−0.1396，ΔNew 为 +1.53 个百分点。seed 1 却为 ΔECE10 +0.2479、ΔNLL +0.2545、ΔNew −9.2995。DTD 的全部 13 个条件均有负的平均 ΔECE10 和 ΔNLL，其中 9 个条件的 ΔECE、12 个条件的 ΔNLL 在 seed 间出现相反方向。{derived('rq3_paired_condition_summary.csv', '配对均值及方向计数')}，{pair_link}。

7. **Flowers102 中存在明确的校准反转和指标分歧。** Blur L3 (σ=6 px) 的平均 ΔECE10 为 +2.5431 个百分点，ΔNLL 为 +0.08210，ΔNew/ΔH 仍为 +1.5603/+2.8597 个百分点。JPEG L1/L2/L3 的平均 ΔECE10 为 −1.3257/−1.4155/−1.2353 个百分点，ΔNLL 却为 +0.01828/+0.01445/+0.05663。JPEG L3 (quality=15) 的 ΔNew 为 −0.0709 个百分点。{derived('rq3_paired_condition_summary.csv', '逐条件配对结果')}，{pair_link}。

8. **ECE 差值方向对本次三个分箱选择稳定。** 78 个 seed×条件配对在 10/15/20 bins 之间没有方向翻转，26 个条件均值同样如此。数值幅度会变化，例如 DTD Blur L1 的平均 ΔECE 从 10 bins 的 −6.75 变为 20 bins 的 −4.94 个百分点。{derived('rq3_binning_sensitivity_per_seed.csv', '逐 seed 分箱检查')}，{derived('rq3_binning_sensitivity_mean.csv', '均值分箱检查')}。

## 3 RQ1 少样本适配与新类别泛化

### 3.1 Clean L0 的完整结果

数值均为均值 ± 三 seed 样本标准差。ΔNew 相对同数据集的 Zero-shot CLIP，单位为百分点。最后一列给出正式逐 seed CSV 的物理行号，表头计为第 1 行。{seed_link}。

{markdown_table(['数据集', '方法', 'Base (%)', 'New (%)', 'H (%)', 'ΔNew vs CLIP (pp)', '正式逐 seed 行'], clean_rows)}

六个适配方法×数据集的 Base 均值均提高，增幅为 24.18–29.67 个百分点。MaPLe 和 TCPT 的 New 均值在两个数据集均低于 CLIP，但其 H 同时高于 CLIP。该组合说明 H 的提升需要同时结合 Base、New 两列解释。PromptSRC 在 DTD 的 New 均值高于 CLIP 1.89 个百分点，在 Flowers102 与 CLIP 相等。{derived('rq1_clean_results.csv', 'Clean 全指标与 CLIP 差值')}。

### 3.2 逐 seed 例外

- DTD MaPLe 的 seed 1 New 为 62.68%，较 CLIP 高 2.29 个百分点，seed 2/3 分别低 6.28/2.66 个百分点。DTD TCPT 的 seed 1/2/3 New 为 53.38%/60.99%/64.73%，相对 CLIP 为 −7.00/+0.60/+4.35 个百分点。{derived('rq1_clean_seed_differences_vs_clip.csv', 'DTD Clean 逐 seed 对比')}。
- DTD PromptSRC 的平均 New 提升为 +1.89 个百分点，seed 2 的 New 为 59.66%，较 CLIP 低 0.72 个百分点。Flowers102 PromptSRC 的三个 seed 差值为 +0.284/0/−0.284 个百分点。{derived('rq1_clean_seed_differences_vs_clip.csv', 'PromptSRC Clean 逐 seed 对比')}。
- Flowers102 的 MaPLe 和 TCPT 在三个 seed 下均提高 Base，同时三个 seed 的 New 均低于 CLIP。该数据集中的方向比 DTD 的对应 Clean New 观察更一致。筛选条件为 `dataset=oxford_flowers`、`method in maple,tcpt`、`corruption=clean`、`level=0`。{derived('rq1_clean_seed_differences_vs_clip.csv', 'Flowers102 Clean 逐 seed 对比')}。

这些结果支持描述历史检查点在 Base 和 New 上的表现差异。当前设计未测量训练过程中两者如何相互影响。{seed_link}。

## 4 RQ2 图像退化鲁棒性

### 4.1 四类型、三级强度等权的总体结果

每行先在 seed 内平均 12 个条件，再统计三个 seed。New/H 为百分数，Drop 为相对自身 Clean 的百分点。{derived('rq2_equal_weight_average_per_seed.csv', '聚合前逐 seed 值')}，{derived('rq2_equal_weight_average_summary.csv', '聚合结果')}。

{markdown_table(['数据集', '方法', '退化 New (%)', '退化 H (%)', 'New Drop (pp)', 'H Drop (pp)'], average_rows)}

Flowers102 的 TCPT 与 MaPLe 平均 New Drop 分别为 12.3582 和 12.4232 个百分点，相差仅 0.0650 个百分点。该表提供这三个 seed 的描述性点估计和离散程度。{derived('rq2_equal_weight_average_summary.csv', '高精度总体值')}。

### 4.2 必须随总体均值保留的逐类型结果

每种类型内部的 L1/L2/L3 各占 1/3。下表覆盖全部 32 个数据集×类型×方法组合，数值为均值 ± 三 seed 样本标准差。{derived('rq2_corruption_type_per_seed.csv', '逐类型逐 seed 值')}，{derived('rq2_corruption_type_summary.csv', '逐类型汇总')}。

{markdown_table(['数据集', '退化类型', '方法', 'New (%)', 'H (%)', 'New Drop (pp)', 'H Drop (pp)'], type_rows)}

DTD 的 Noise 与 Blur 类型均值均低于其 Gamma/JPEG 的对应绝对 New/H。例如 TCPT 的 Noise New 为 39.35%，Gamma 为 58.21%。Flowers102 同样呈现这一数值模式，TCPT 的 Noise New 为 51.17%，Gamma 为 73.16%。这些差异对应协议固定的各组三个参数，跨类型的参数量纲和覆盖范围各自独立。{derived('rq2_corruption_type_summary.csv', '全部类型均值')}。

逐类型领先方法存在数据集差异。DTD 的 New 类型均值由 PromptSRC 领先 Noise/Gamma/JPEG，MaPLe 领先 Blur。Flowers102 的 New 类型均值由 TCPT 领先 Noise/Blur，CLIP 领先 Gamma/JPEG。H 的类型均值中，DTD 四类型均为 PromptSRC 最高，Flowers102 Noise/Blur 为 TCPT 最高，Gamma/JPEG 为 PromptSRC 最高。{derived('rq2_type_rankings.csv', '逐类型的 New/H 与 Drop 排序')}。

### 4.3 各强度的领先方法与排序变化

下表列出全部 24 个退化条件中最高的 New/H 均值，以及最小的相对自身 Clean 的 New/H Drop。完整四方法名次、每个方法的绝对值和 Drop 均保存在链接的 CSV 中，涵盖每个等级及其实际参数。{derived('rq2_condition_rankings.csv', '各条件完整名次')}，{derived('rq2_condition_summary.csv', '各条件绝对值、Drop 与标准差')}，{strength_link}。

{markdown_table(['数据集', '类型、等级与参数', '最高 New (%)', '最高 H (%)', '最小 New Drop (pp)', '最小 H Drop (pp)'], winner_rows)}

DTD Clean 的 New/H 领先者为 PromptSRC，Blur L2/L3 的两项领先者转为 MaPLe，Noise L3 转为 TCPT。Flowers102 Clean 的 New 为 CLIP 与 PromptSRC 并列，H 为 PromptSRC 最高，Noise L2/L3 和 Blur L2/L3 的 New/H 均转为 TCPT。Flowers102 的 Gamma 和 JPEG 各等级中，New 最高均为 CLIP，H 最高均为 PromptSRC。{derived('rq2_condition_rankings.csv', '含 Clean 的条件排序')}。

### 4.4 强度变化与负 Drop

按三 seed 均值逐条检查后，两个数据集、四方法、四类型的 New/H 曲线在 L1→L2、L2→L3 共 128 次比较中均为下降或相等。图 A 使用实际类型参数标记等级。Clean→L1 的上升集中于 Gamma，完整列于下表。{derived('rq2_severity_transitions.csv', '全部相邻等级差值')}。

{markdown_table(['数据集', '方法', '条件', 'New Drop (pp)', 'H Drop (pp)', '正式汇总行'], negative_rows)}

该表包含所有负 New Drop 或负 H Drop 的条件均值。Flowers102 CLIP Gamma L1 的 H Drop 为 −0.0060 个百分点，DTD TCPT Gamma L1 的 H Drop 为 −0.0764 个百分点。保留这些小幅上升有助于准确呈现协议结果，当前数据未验证其成因。{derived('rq2_negative_drop_conditions.csv', '负 Drop 原精度数据')}，{summary_link}。

### 4.5 三种评价的对应关系

- **New Accuracy** 量化 New 候选集中的正确分类比例。平均退化结果的最优方法在 DTD 为 PromptSRC，在 Flowers102 为 CLIP。{derived('rq2_average_rankings.csv', 'New 的独立排序')}。
- **H** 综合 Base 与 New。PromptSRC 在两个数据集的 Clean H 和平均退化 H 中均最高，Flowers102 的平均 New 同时低于 CLIP 0.88 个百分点。{derived('key_experiment_summary.csv', 'Clean 与退化关键指标表')}。
- **New/H Drop** 量化各方法相对自身 Clean 的变化。DTD MaPLe 的平均 New 为 48.35%，低于 PromptSRC 的 50.80%，但 New Drop 为 9.83 个百分点，小于 PromptSRC 的 11.48。Flowers102 CLIP 的平均 H 为 61.17%，低于 PromptSRC 的 70.62%，H Drop 却分别为 13.29/15.88 个百分点。{derived('rq2_equal_weight_average_summary.csv', '绝对表现和 Drop 的分别比较')}。

## 5 RQ3 MaPLe 与 TCPT 的校准可靠性

### 5.1 Clean 和全部退化条件的绝对 ECE、NLL

全部数值为三 seed 均值 ± 样本标准差。ECE 为 10 bins、单位为百分数，NLL 为 nats/图像。条件顺序与图 C 一致。{summary_link}，{derived('rq2_condition_summary.csv', '含绝对校准指标的条件表')}。

{markdown_table(['数据集', '条件', 'MaPLe New ECE (%)', 'TCPT New ECE (%)', 'MaPLe New NLL', 'TCPT New NLL'], absolute_pair_rows)}

### 5.2 同 seed 配对差值

先在同一 seed 内计算 TCPT−MaPLe，再统计三 seed 均值和样本标准差。ECE、New、H 差值采用百分点，NLL 差值采用 nats/图像。最后一列为正式配对 CSV 的物理行号。{pair_link}，{derived('rq3_paired_condition_summary.csv', '配对差值统计')}。

{markdown_table(['数据集', '条件', 'ΔECE10 (pp)', 'ΔNLL', 'ΔNew (pp)', 'ΔH (pp)', '正式配对行'], paired_rows)}

DTD 的 13 个条件均有负的平均 ΔECE10 和 ΔNLL。Blur L2/L3 的 ΔNew 为 −3.10/−3.26 个百分点，ΔH 为 −1.64/−1.57 个百分点。因此，校准指标的均值改善与分类准确率的变化需要同时展示。其余 DTD 条件的平均 ΔNew、ΔH 均为正。{derived('rq3_paired_condition_summary.csv', 'DTD 全部条件的四指标配对差值')}。

Flowers102 的 13 个条件中有 12 个平均 ΔECE10 为负，9 个平均 ΔNLL 为负。Blur L3 的两项校准指标同时上升，三个 JPEG 等级均呈 ECE 下降、NLL 上升。平均 ΔNew 在 12 个条件为正，JPEG L3 为 −0.0709 个百分点，全部 13 个条件的平均 ΔH 为正。{derived('rq3_paired_condition_summary.csv', 'Flowers102 条件差值')}。

DTD 在 12 个退化条件等权后的平均 ΔECE10/ΔNLL 为 −5.72 个百分点/−0.1223，平均 ΔNew 为 +0.38 个百分点。Flowers102 对应为 −1.62 个百分点/−0.0259、+1.81 个百分点。逐条件的反转及分歧应随这些平均值保留。{derived('rq3_paired_average_summary.csv', '退化条件等权配对结果')}，{derived('rq3_paired_type_summary.csv', '逐类型配对结果')}。

### 5.3 seed 方向差异

DTD 的 13 个条件中，9 个条件的 ΔECE10 在 seed 间同时出现正值和负值，12 个条件的 ΔNLL 同时出现正值和负值。Flowers102 对应为 11/13 和 13/13。所有 78 个逐 seed 配对均保留在 CSV 和图 C，条件方向计数见汇总表。{derived('rq3_paired_condition_per_seed.csv', '全部 78 个配对')}，{derived('rq3_paired_condition_summary.csv', '逐条件 seed 方向计数')}。

下表保留对正文解释最重要的具体 seed。所有值均为 TCPT−MaPLe。{pair_link}。

{markdown_table(['数据集', '条件', 'seed', 'ΔECE10 (pp)', 'ΔNLL', 'ΔNew (pp)', 'ΔH (pp)', '正式配对行'], seed_rows)}

DTD Clean seed 1 的 ΔNew 为 −9.30 个百分点，seed 2/3 为 +6.88/+7.00。DTD Blur L3 的三个 seed 均降低 ECE 与 NLL，ΔNew 分别为 −8.33/0/−1.45 个百分点。Flowers102 Blur L3 的 ΔECE10 分别为 −4.44/+11.84/+0.23 个百分点，ΔNLL 为 +0.0555/+0.2844/−0.0936。三 seed 均值的方向不足以覆盖这些逐 seed 表现。{derived('rq3_paired_condition_per_seed.csv', '上述条件的逐 seed 记录')}。

### 5.4 10/15/20 bins 敏感性

78 个 seed×条件的 ΔECE 符号在三种分箱下均一致，26 个条件均值也均一致。Flowers102 Blur L3 的正平均 ΔECE 在 15/20 bins 下保留，DTD 全部条件的负平均 ΔECE 也保留。该检查覆盖本次三种等宽分箱选择，幅度变化见图 S1 和原精度 CSV。{derived('rq3_binning_sensitivity_per_seed.csv', '逐 seed 检查')}，{derived('rq3_binning_sensitivity_mean.csv', '均值检查')}。

## 6 跨数据集成立的观察与例外

| 观察 | 跨数据集情况 | 必须保留的条件 |
| --- | --- | --- |
| MaPLe/TCPT Clean Base 均值提高、New 均值低于 CLIP | 两数据集均成立 | DTD 部分 seed 的 New 高于 CLIP |
| PromptSRC 的 Clean H 与平均退化 H 最高 | 两数据集均成立 | 特定退化条件的 H 领先者会变化 |
| Noise/Blur 类型均值低于 Gamma/JPEG | 本协议两数据集均呈该模式 | 各类型使用不同参数量纲和范围 |
| 最小平均 New Drop 与最高平均 New 对应不同方法 | 两数据集均成立 | Flowers102 TCPT 与 MaPLe 的 Drop 差仅 0.0650 pp |
| TCPT 相对 MaPLe 平均退化 ECE/NLL 改善 | 两数据集的等权均值均成立 | Flowers102 Blur L3、JPEG 以及大量 seed 方向例外 |
| 强度内部 New/H 均值随 L1→L3 非增 | 两数据集、全部方法和类型均成立 | Clean→Gamma L1 的若干小幅上升 |

这些跨数据集判断分别对应上述 Clean、逐类型、排序、配对和强度表，全部采用同一统计口径。{derived('rq1_clean_results.csv', 'Clean')}，{derived('rq2_corruption_type_summary.csv', '类型')}，{derived('rq2_average_rankings.csv', '平均排序')}，{derived('rq3_paired_condition_summary.csv', '校准例外')}，{derived('rq2_severity_transitions.csv', '强度变化')}。

## 7 面向 2000 字正文的取舍

### 7.1 正文优先保留

1. 约 200–250 字交代 ViT-B/16、两数据集、固定历史检查点、Base/New 候选规则、四类三级退化和三 seed 聚合。表 1 的注释交代等权与单位。
2. RQ1 约 350–450 字，使用 Clean 表说明 Base/New 表现差异，保留 MaPLe/TCPT 相对 CLIP 的 New 差值和 PromptSRC 的数据集例外。
3. RQ2 约 550–650 字，使用图 A 和表 1，同时报告绝对 New/H 与自身 Clean Drop，举 DTD Blur L3、Flowers102 的类型差异作为排序变化证据。
4. RQ3 约 450–550 字，使用图 C，说明 Clean 与平均校准差值、Flowers102 Blur L3/JPEG 的反转，以及 DTD Clean seed 1 的相反方向。
5. 约 150–200 字说明三 seed 描述性结果、有限数据集和分箱检查范围。具体篇幅可随课程正文统计规则调整。

正文图表优先采用表 1、图 A、图 C。图 B 可用于强化绝对表现和保持程度的解释，图 D 适合方法说明或 PPT。详细图注和使用顺序见图表计划。{link(OUT / 'PAPER_FIGURE_PLAN.md', '图表计划')}。

### 7.2 附录或代码实验报告保留

- 全部 96 行数据集×方法×退化条件结果的均值、样本标准差、Base/New/H 与 Drop，以及每个条件的完整名次。{strength_link}，{derived('rq2_condition_summary.csv', '全指标条件表')}，{derived('rq2_condition_rankings.csv', '完整名次')}。
- 全部 78 个同 seed 配对、逐类型配对、三种 ECE 分箱的数值和图 S1。{derived('rq3_paired_condition_per_seed.csv', '全部配对')}，{derived('rq3_paired_type_summary.csv', '类型配对')}，{derived('rq3_binning_sensitivity_per_seed.csv', '分箱数值')}。
- 负 Drop、小幅变化、固定样例的逐像素证据、统计脚本、文件哈希和环境记录。{derived('rq2_negative_drop_conditions.csv', '负 Drop')}，{link(OUT / 'assets/provenance.json', '样例来源')}，{link(OUT / 'ANALYSIS_VALIDATION.json', '分析验收')}。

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

固定选取正式 `clip/seed1/base` 导出中的首张图像，DTD 为 `dtd/images/banded/banded_0060.jpg`，Flowers102 为 `oxford_flowers/jpg/image_01030.jpg`。原 JPEG 当前未在本地备份中找到，图 D 从已有无损图像副本恢复其 Resize/CenterCrop 后的 224×224 RGB，再调用冻结 V1.0 实际退化实现。Clean 加 12 个退化的两张样例共 26 个像素 SHA256 均与正式 metadata 完全一致。恢复副本仅提供图像像素，所有数值统计均来自正式运行。{link(OUT / 'assets/provenance.json', '26 张样例的完整逐图证据')}，{link(OUT / 'prepare_examples.py', '样例生成与核验脚本')}。

### 9.2 复现入口

使用独立分析环境运行 `build_analysis.py`、`render_figures.py`、`write_reports.py`、`validate_analysis.py`。图像恢复脚本单独使用冻结的 `env/course-v1` CPU 环境。数值分析环境与图像处理环境版本记录均已保存，上述脚本将分析输出写入本目录。图像脚本另读取冻结退化代码及已核验的无损图像副本。{link(OUT / 'analysis_environment.json', '分析环境记录')}，{link(OUT / 'assets/provenance.json', '图像处理版本')}，{link(OUT / 'REPRODUCE.ps1', '精确复现命令')}。

| 交付 | 位置 |
| --- | --- |
| 简洁关键实验表 | {derived('key_experiment_summary.csv', '可复用 CSV')} |
| 论文图 A–D、表 1、图 S1 | {link(OUT / 'figures/paper', 'PNG / PDF / SVG')} |
| PPT 单数据集拆分图 | {link(OUT / 'figures/ppt', 'PNG / SVG')} |
| 图表来源与 SHA256 | {link(OUT / 'figures_manifest.json', '图表清单')} |
| 汇总与配对复核 | {link(OUT / 'ANALYSIS_VALIDATION.json', '验收 JSON')} |
| 推荐顺序、完整图注 | {link(OUT / 'PAPER_FIGURE_PLAN.md', '图表计划')} |

分析验收完成后即结束本轮工作，后续论文、PPT 编排和研究解释由单独阶段决定。
"""
    (OUT / "PAPER_RESULTS_ANALYSIS.md").write_text(report, encoding="utf-8")
    write_figure_plan()
    print("Wrote PAPER_RESULTS_ANALYSIS.md and PAPER_FIGURE_PLAN.md")


def write_figure_plan():
    def paper(name, extension="pdf"):
        return link(OUT / "figures/paper" / f"{name}.{extension}", extension.upper())

    assets = [
        ("A", "figure_A_new_accuracy_curves", "两个数据集的四类型 New Accuracy 强度曲线"),
        ("B", "figure_B_clean_vs_drop", "Clean New 与平均 New Drop 散点图"),
        ("C", "figure_C_paired_calibration", "TCPT−MaPLe 的同 seed New ECE/NLL 差值"),
        ("D", "figure_D_degradation_examples", "两张固定真实样例的四类三级退化"),
        ("表 1", "table_1_key_results", "Clean 与等权退化关键指标"),
        ("S1", "figure_S1_ece_binning_sensitivity", "ECE 15/20 bins 配对方向敏感性"),
    ]
    formats = markdown_table(["图表", "内容", "PNG", "PDF", "SVG"],
                             [[label, title, paper(name, "png"), paper(name), paper(name, "svg")] for label, name, title in assets])
    plan = f"""# 论文与 PPT 图表使用计划

适用数据为正式运行 `formal-v1-confirmed-01`。本文件给出图表顺序、可直接使用的图注和排版建议，正文论点及逐 seed 例外见分析报告。{link(OUT / 'PAPER_RESULTS_ANALYSIS.md', '完整结果分析')}。

## 1 推荐顺序

| 顺序 | 论文位置 | 使用建议 |
| --- | --- | --- |
| 1 | 实验设置与结果交界 | 表 1 给出 Clean Base/New/H 和平均退化 New/H/Drop，正文优先保留 |
| 2 | RQ2 | 图 A 展示各类型内部强度变化及 seed 波动，正文优先保留 |
| 3 | RQ3 | 图 C 展示配对校准差值、均值和三个 seed，正文优先保留 |
| 4 | RQ2 的补充解释 | 图 B 适合补充材料或 PPT，正文空间允许时用于解释 Clean 与 Drop 的关系 |
| 5 | 方法说明 | 图 D 适合方法小图、附录或 PPT，固定样例及真实操作记录随图保留 |
| 6 | 校准附录 | 图 S1 与完整配对 CSV 支持分箱敏感性检查 |

文件名 A–D 沿用本轮需求。最终稿中的编号可按上述正文顺序调整。2000 字正文优先安排表 1、图 A、图 C，其余图全部随本次交付保留。

## 2 统一视觉与统计规范

- 四方法名称固定为 Zero-shot CLIP、MaPLe、MaPLe+TCPT、PromptSRC。颜色依次为灰 `#555D66`、蓝 `#0072B2`、橙 `#D55E00`、绿 `#009E73`，线型依次为点线、实线、虚线、点划线，标记依次为圆、方、三角、菱形。
- 图 A 的阴影为三个 seed 的样本标准差，图 B 的横纵误差线为对应三个 seed 的样本标准差。Zero-shot 三个 seed 标签使用相同模型和输入，其零标准差应随图注说明。
- 图 C/S1 使用圆、方、三角以及实线、虚线、点线表示 seed 1/2/3，橙色菱形表示三 seed 均值。横坐标按 Clean、Noise、Blur、Gamma、JPEG 分组，线段仅连接同类型内部的三个等级。
- Accuracy 与 H 的单位为百分数，Drop 与 ΔECE 为百分点，NLL 为 nats/图像。图注保留 `pp` 的中文释义。
- L1/L2/L3 仅在同一退化内部排序，各类型的实际参数随图 A/D 标记和图注保留。各类型使用独立量纲。
- Arial 为统一图中文字。论文 PNG 采用 400 dpi，PDF 嵌入 TrueType 字体，SVG 保留可编辑文本。图 D 内嵌真实栅格图像。
- 所有平均退化值均先在 seed 内进行四类型等权、类型内三级等权，再汇总三 seed 的均值和样本标准差。负 Drop 保持原值。

## 3 完整图注与使用建议

### 表 1 关键实验汇总

**建议图注**  两个数据集上四种方法的 Clean Base/New Accuracy 与 H，以及 12 个退化条件等权后的 New Accuracy、H 和相对自身 Clean 的下降幅度。数值为三个 seed 的均值 ± 样本标准差，`ddof=1`。Accuracy、H 采用百分数，Drop 采用百分点。每个 seed 内先平均各类型的三个等级，再平均四种类型。粗体标出每个数据集各列的最优均值，Accuracy/H 越大越好，Drop 越小越好。Zero-shot CLIP 的三个 seed 标签共享冻结模型、模板和输入。

**使用建议**  保留七个指标列以同时呈现 Base、新类别、综合表现和保持程度。PPT 可按数据集拆分。点估计的粗体仅表达本表排序。{derived('key_experiment_summary.csv', '表格数据')}。

### 图 A New Accuracy 与退化强度

**建议图注**  DTD 与 Flowers102 上四种方法的 New Accuracy 随图像退化强度的变化。行对应数据集，列对应 Gaussian Noise、Gaussian Blur、Gamma Darkening、JPEG Compression。折线表示三 seed 均值，阴影表示样本标准差。纵轴为 New Accuracy (%)，横轴为 Clean 和各类型的 L1/L2/L3，实际参数分别为 Noise σ=0.08/0.18/0.38、Blur σ=1/3/6 px、Gamma γ=1.3/1.8/2.5、JPEG quality=70/40/15。各类型的等级采用独立参数。Clean 点在同一数据集的四列中重复显示。Zero-shot 三个 seed 标签产生相同预测。

**使用建议**  论文采用双栏全宽图，PPT 分成 DTD 和 Flowers102 两页。图上保留全部曲线与阴影，H 及 Drop 由表 1 和逐条件表补充。{derived('figure_A_curve_per_seed.csv', '精确作图数据')}，{formal('corruption_strength_base_new_h.csv', '逐强度 Base/New/H')}。

### 图 B Clean New 与平均 New Drop

**建议图注**  Clean 新类别准确率与平均退化下降幅度的关系。横轴为 Clean New Accuracy (%)，纵轴为相对同方法、同 seed Clean 的平均 New Accuracy Drop (pp，百分点)。每种退化占 1/4 权重，各类型内部三个等级等权。浅色小点为全部三个 seed，实心大点为三 seed 均值，水平和垂直误差线分别为对应指标的样本标准差。横向右移代表更高的 Clean New，纵向下移代表更小的平均下降。

**使用建议**  用于说明两个坐标各自度量的内容，配合表 1 读取退化后的绝对 New。图中横轴从局部范围起始，两个数据集的坐标范围分别设置。PPT 可以与平均退化 New/H 表并列。{derived('figure_B_scatter_per_seed.csv', '精确作图数据')}。

### 图 C 同 seed 配对校准差值

**建议图注**  MaPLe+TCPT 相对 MaPLe 的新类别校准指标差值。左列为 New ECE10 差值，单位为 pp，右列为 New NLL 差值，单位为 nats/图像。所有差值均按同数据集、同 seed、同图像条件计算 `TCPT−MaPLe`，负值表示对应校准指标降低。灰色三种标记和线型保留 seed 1/2/3，橙色菱形与线段为三 seed 均值，黑色水平线为零差值。类型内的 L1/L2/L3 使用图 A 所列参数，各类型分组显示。

**使用建议**  论文采用两行两列的全宽图，PPT 按数据集拆分成两张图。正文至少同时给出 Flowers102 Blur L3 的 ΔECE=+2.54 pp、ΔNLL=+0.0821 与 ΔNew=+1.56 pp，以及 JPEG 的 ECE/NLL 方向分歧。seed 轨迹和零线应完整保留。{derived('rq3_paired_condition_per_seed.csv', '全部同 seed 数据')}，{derived('rq3_paired_condition_summary.csv', '配对均值、标准差与准确率')}。

### 图 D 固定样例的实际退化

**建议图注**  冻结 V1.0 协议下的真实图像退化样例。左侧为 DTD 的 `banded_0060.jpg`，右侧为 Flowers102 的 `image_01030.jpg`，分别取自正式 Zero-shot CLIP seed 1 Base 导出的第一张图像。每行按 Clean/L1/L2/L3 显示同一图像，各行对应 Noise、Blur、Gamma、JPEG，参数依次为 0.08/0.18/0.38、1/3/6 px、1.3/1.8/2.5、70/40/15。退化作用于 Bicubic Resize 和 CenterCrop 后的 224×224 RGB uint8，位于 ToTensor/Normalize 之前。两张 Clean 图像从无损本地副本恢复，26 个 Clean/Corrupted RGB 像素哈希均与正式导出记录一致。

**使用建议**  该图解释协议中的图像操作。每个等级均从同一 Clean 输入生成，Noise 的三级共用标准正态场。固定样例按正式导出顺序选取，图像恢复过程和原始 image_id 必须随图保留。数值分析全部使用正式结果。{link(OUT / 'assets/provenance.json', '逐图来源和像素哈希')}，{link(OUT / 'prepare_examples.py', '实际退化与核验代码')}。

### 图 S1 ECE 分箱敏感性

**建议图注**  同 seed 的 TCPT−MaPLe New ECE 差值在 15 bins 和 20 bins 下的结果。行对应 DTD、Flowers102，列对应分箱数，单位为百分点。seed 标记和均值表示方式与图 C 相同。主协议采用 10 bins，78 个 seed×条件配对及 26 个条件均值在 10/15/20 bins 间均保持差值方向。

**使用建议**  附录中与图 C 对照，注明绝对幅度随分箱改变。完整数值用于检查每个条件和 seed。{derived('rq3_binning_sensitivity_per_seed.csv', '逐 seed 分箱数据')}，{derived('rq3_binning_sensitivity_mean.csv', '均值分箱数据')}。

## 4 全部格式

{formats}

PPT 目录另外提供按数据集拆分的图 A、图 C 和表 1，以及图 B、图 D 的大字号版本，共八组 PNG/SVG。该目录提供后续 PPT 排版所需图像。{link(OUT / 'figures/ppt', 'PPT 图像目录')}。

## 5 最终编排检查

- 表 1 的百分数与百分点、图 C 的差值方向、三 seed 的样本标准差定义需保留在最终图注。
- 图 A 的实际参数、图 C 的全部 seed、图 D 的恢复来源与哈希核验应随图使用。
- 论文图以 PDF 或 SVG 导入，PPT 优先 SVG，图片兼容性需要时使用 PNG。缩放后检查文字清晰度。
- 主文的平均退化结果随附逐类型表，完整 seed 与等级结果随附 CSV。报告中的反转、小幅负 Drop 和同 seed 例外随结论一起保留。

所有图表的数据来源和输出 SHA256 均已登记。{link(OUT / 'figures_manifest.json', '图表清单')}，{link(OUT / 'ANALYSIS_VALIDATION.json', '最终检查记录')}。
"""
    (OUT / "PAPER_FIGURE_PLAN.md").write_text(plan, encoding="utf-8")


if __name__ == "__main__":
    main()
