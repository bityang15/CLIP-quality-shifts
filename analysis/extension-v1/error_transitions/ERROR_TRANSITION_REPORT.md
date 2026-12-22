# CLIP 提示学习在图像退化下的逐样本错误转移

本报告基于 `formal-v1-confirmed-01` 的保存 logits。DTD 和 Flowers102 的 Base/New 全组合均已计算，正文聚焦 New 类。两组数据上，四种方法的 New 类 CW 均随 Gaussian Noise 和 Gaussian Blur 的强度逐级升高。WC 在全部 96 个 New 汇总条件中均有出现。每个条件也都出现了 Clean 和 Corrupted 均预测错误、但 Top-1 类别不同的样本。 [条件汇总](transition_summary.csv) · [强度变化](severity_cw_wc.csv)

## 预测覆盖与复核

| 数据集 | Base 样本数 | New 样本数 | Base / New 候选类数 |
| --- | ---: | ---: | ---: |
| DTD | 864 | 828 | 24 / 23 |
| Flowers102 | 1,053 | 1,410 | 51 / 51 |

48 份 Clean 和 576 份 Corrupted NPZ 与正式导出索引全部匹配，合计 598,320 个逐图像配对。每份 NPZ 均可在关闭 pickle 的模式下读取，含 `logits`、`labels`、`image_ids`、`classnames`。脚本核对有限 FP32 logits、唯一 ID、按 ID 对齐的标签和候选类顺序。所有数据集和 Base/New 的测试样本集均与对应正式清单一致，各 seed 的测试样本相同。Clean 与 Corrupted 的原文件行序也全部相同。 [正式导出索引](../../../execution/formal-v1-confirmed-01/audit/export_validation.csv) · [正式测试清单](../../../records/manifests/) · [逐 seed 结果](transition_per_seed.csv)

每组 4 个状态的计数和等于 `N`。由转移计数复算的 Clean Accuracy 和 Corrupted Accuracy 与正式逐 seed 指标的最大绝对误差分别为 `1.42×10⁻¹⁴` 和 `2.84×10⁻¹⁴` 个百分点。`Clean Accuracy − Corrupted Accuracy` 与 `CW% − WC%` 的最大差异为 `1.42×10⁻¹⁴` 个百分点。正式 Accuracy Drop 与复算 Accuracy Drop、`CW% − WC%` 的最大差异分别为 `2.86×10⁻¹⁴`、`2.13×10⁻¹⁴` 个百分点。与既有分析的条件均值及训练方法的 Accuracy Drop 样本标准差复核，最大差异为 `2.89×10⁻¹⁴` 个百分点。以上均在 `10⁻¹⁰` 个百分点的绝对容差内。 [正式逐 seed 指标](../../../execution/formal-v1-confirmed-01/audit/tables/group_metrics_per_seed.csv) · [既有条件汇总](../../formal-v1-confirmed-01/tables/rq2_condition_summary.csv)

## 统计定义

| 状态 | Clean Top-1 | Corrupted Top-1 |
| --- | --- | --- |
| CC | 正确 | 正确 |
| CW | 正确 | 错误 |
| WC | 错误 | 正确 |
| WW | 错误 | 错误 |

- 准确率、四种状态占比和变化率均以对应数据集及 Base/New 的全体测试样本 `N` 为分母，单位为 `%`。Accuracy Drop 以百分点（pp）表示，正值表示准确率下降。Clean Accuracy 为 `(CC+CW)/N`，Corrupted Accuracy 为 `(CC+WC)/N`。
- `correctness_changed_pct` 为 `100×(CW+WC)/N`。`top1_changed_pct` 直接比较按 `image_id` 配对的预测类，额外计入 WW 中的类别变化。`ww_top1_changed_pct` 使用 `N` 作分母，`ww_top1_changed_within_ww_pct` 使用 WW 的样本数作分母。
- MaPLe、MaPLe+TCPT、PromptSRC 的统计对三个训练 seed 等权计算均值及样本标准差（`ddof=1`）。Zero-shot CLIP 的 52 个 Clean/Corrupted 条件均通过三个 seed 标签间对齐 logits 精确相等的检查，逐 seed 表保留历史标签，汇总使用同值的一份确定性预测，样本标准差留空。

## New 类结果

下表的范围取四种方法的各自统计值。三个提示学习方法使用三 seed 均值，Zero-shot CLIP 使用单一确定性值。 [完整强度表](severity_cw_wc.csv) · [同条件方法对照](method_comparison.csv)

| 数据集 | 退化 | L3 CW (%) | L3 WC (%) | CW 从 L1 到 L3 的增加 (pp) |
| --- | --- | ---: | ---: | ---: |
| DTD | Gaussian Noise | 43.44–49.03 | 4.71–5.80 | 33.90–35.59 |
| DTD | Gaussian Blur | 34.74–46.01 | 4.15–6.52 | 28.74–37.68 |
| DTD | Gamma Darkening | 6.08–7.49 | 3.70–5.68 | 3.99–4.83 |
| DTD | JPEG Compression | 12.96–14.09 | 5.03–6.64 | 8.01–9.22 |
| Flowers102 | Gaussian Noise | 49.95–58.44 | 0.71–1.47 | 41.06–51.49 |
| Flowers102 | Gaussian Blur | 40.54–50.85 | 0.99–1.84 | 36.69–46.95 |
| Flowers102 | Gamma Darkening | 4.56–6.45 | 2.03–2.98 | 3.45–4.80 |
| Flowers102 | JPEG Compression | 10.87–15.37 | 1.73–2.65 | 7.94–10.71 |

- **WC 的变化随退化类型而异。** 两个数据集上，四种方法的 Gamma Darkening 和 JPEG Compression 的 WC 在 L3 均高于 L1。Flowers102 的 Gaussian Noise 则在四种方法上均下降，降幅为 0.69–2.55 pp。DTD 的 PromptSRC 在 Gamma Darkening L1/L2 的 WC 略高于 CW，净准确率分别提高 0.64 和 0.08 pp，两级仍分别有 1.61% 和 3.58% 的样本从正确变为错误。 [强度变化](severity_cw_wc.csv) · [条件汇总](transition_summary.csv)
- **同条件比较中，CW 更低仍可能伴随更大的净准确率下降。** 例如 DTD Gaussian Noise L3 上，MaPLe+TCPT 的 CW 比 MaPLe 低 0.16 pp，WC 也低 0.97 pp，因此净下降多 0.81 pp。在两数据集的 Gaussian Noise 和 Blur L3 共 4 个条件上，MaPLe 的平均净下降最小。 [同条件方法对照](method_comparison.csv)
- **正确性状态变化会低估 Top-1 改变。** DTD 的 MaPLe+TCPT 在 Gaussian Noise L3 上，正确性改变为 48.27%，Top-1 类别改变为 79.19%。相差的 30.92 pp 来自 WW 里更换错误类别的样本。 [条件汇总](transition_summary.csv)

这些比较是固定测试集上的描述性统计。CW 和 WC 的全体样本分母使其可直接与净准确率下降对账。比较不同方法时，Clean 准确率决定每个方法最多有多少样本可以发生 CW 或 WC，可在同一行查看 Clean 基准与 Corrupted 准确率。样本标准差表示观察到的三个训练 seed 的离散程度。 [条件汇总](transition_summary.csv)

## New 类样本候选

每个条件内按 `image_id` 字典序取前两张满足条件的图。A（CW）和 B（WC）按数据集、方法、有效 seed、退化及等级筛选。C 在同一数据集、seed、退化及等级下比较三个训练提示方法，只要存在预测类别分歧就保存这三个方法的预测。C 使用历史独立验收确认的跨方法输入一致性。D 在同一数据集、方法、有效 seed 及退化下比较 L1–L3，任意两级的 Corrupted Top-1 不同就保存三个等级的预测。A、B、D 中 Zero-shot CLIP 只使用经过等价验证的 `seed1` 文件。 [候选清单](sample_candidates.csv) · [正式输入一致性验收](../../../execution/formal-v1-confirmed-01/audit/input_consistency.json)

输出排序为数据集、A–D 分组、`image_id`、`case_id`、方法及等级。同一图可在多个条件或分组出现，`case_id` 连接同一候选的对照行。共 1,264 个候选案例、1,872 条预测记录，涉及 194 张不同图像。A/B 各 480 例，C 为 144 例，D 为 160 例。置信度以 FP64 对 raw logits 做温度为 1 的稳定 softmax 后取 Top-1 概率，CSV 用 0–1 数值，图 3 转为百分比。图 3 按同一顺序展示每个数据集每组的首个案例。 [候选清单](sample_candidates.csv) · [图 3](figures/figure_3_new_candidate_predictions.svg)

## 文件与复现

| 文件 | 内容 |
| --- | --- |
| [transition_per_seed.csv](transition_per_seed.csv) | 576 个历史标签条件，含状态计数和比例、准确率、Top-1 变化及正式值复核 |
| [transition_summary.csv](transition_summary.csv) | 192 个 Base/New 条件的有效 seed 数、均值及样本标准差 |
| [severity_cw_wc.csv](severity_cw_wc.csv) | 64 行，含 L1–L3 的 CW/WC/Accuracy Drop 和 CW/WC 跨级差值 |
| [method_comparison.csv](method_comparison.csv) | 48 行，四方法同条件 CW、WC、Accuracy Drop 及 MaPLe+TCPT 相对 MaPLe 的差值 |
| [zero_shot_deterministic.csv](zero_shot_deterministic.csv) | 48 个条件的确定性 Zero-shot CLIP 结果 |
| [sample_candidates.csv](sample_candidates.csv) | New 类 A–D 候选及对应预测 |
| [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md) | 原图、无损裁图、检查点具体路径及后续实验条件 |

- 图 1 的数据集分图共用同一指标的纵轴范围。 [DTD PNG](figures/figure_1_new_noise_blur_dtd.png) · [DTD SVG](figures/figure_1_new_noise_blur_dtd.svg) · [Flowers102 PNG](figures/figure_1_new_noise_blur_oxford_flowers.png) · [Flowers102 SVG](figures/figure_1_new_noise_blur_oxford_flowers.svg)
- 图 2 比较 New 类 L3 下的四种退化。 [PNG](figures/figure_2_new_l3_cw_wc.png) · [SVG](figures/figure_2_new_l3_cw_wc.svg)
- 图 3 列出候选图的预测变化。 [PNG](figures/figure_3_new_candidate_predictions.png) · [SVG](figures/figure_3_new_candidate_predictions.svg)

从仓库根目录运行下列 PowerShell 命令可重建 CSV 及 PNG/SVG。使用已配置 NumPy、pandas、Matplotlib 的 Python 也可直接运行脚本。本轮使用现有 Python 3.12.14、NumPy 2.3.5、pandas 3.0.1 和 Matplotlib 3.9.2。历史结果以只读方式访问。 [生成脚本](analysis.py)

```powershell
$env:PYTHONPATH = (Resolve-Path 'env/paper-libs').Path
$clipPython = 'C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1119-907-0_26.1119.907.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe'
& $clipPython -B 'analysis/extension-v1/error_transitions/analysis.py'
```
