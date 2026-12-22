# 论文与 PPT 图表使用计划

适用数据为正式运行 `formal-v1-confirmed-01`。本文件给出图表顺序、可直接使用的图注和排版建议，正文论点及逐 seed 例外见分析报告。[完整结果分析](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/PAPER_RESULTS_ANALYSIS.md>)。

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

**使用建议**  保留七个指标列以同时呈现 Base、新类别、综合表现和保持程度。PPT 可按数据集拆分。点估计的粗体仅表达本表排序。[表格数据](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/key_experiment_summary.csv>)。

### 图 A New Accuracy 与退化强度

**建议图注**  DTD 与 Flowers102 上四种方法的 New Accuracy 随图像退化强度的变化。行对应数据集，列对应 Gaussian Noise、Gaussian Blur、Gamma Darkening、JPEG Compression。折线表示三 seed 均值，阴影表示样本标准差。纵轴为 New Accuracy (%)，横轴为 Clean 和各类型的 L1/L2/L3，实际参数分别为 Noise σ=0.08/0.18/0.38、Blur σ=1/3/6 px、Gamma γ=1.3/1.8/2.5、JPEG quality=70/40/15。各类型的等级采用独立参数。Clean 点在同一数据集的四列中重复显示。Zero-shot 三个 seed 标签产生相同预测。

**使用建议**  论文采用双栏全宽图，PPT 分成 DTD 和 Flowers102 两页。图上保留全部曲线与阴影，H 及 Drop 由表 1 和逐条件表补充。[精确作图数据](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/figure_A_curve_per_seed.csv>)，[逐强度 Base/New/H](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/execution/formal-v1-confirmed-01/audit/tables/corruption_strength_base_new_h.csv>)。

### 图 B Clean New 与平均 New Drop

**建议图注**  Clean 新类别准确率与平均退化下降幅度的关系。横轴为 Clean New Accuracy (%)，纵轴为相对同方法、同 seed Clean 的平均 New Accuracy Drop (pp，百分点)。每种退化占 1/4 权重，各类型内部三个等级等权。浅色小点为全部三个 seed，实心大点为三 seed 均值，水平和垂直误差线分别为对应指标的样本标准差。横向右移代表更高的 Clean New，纵向下移代表更小的平均下降。

**使用建议**  用于说明两个坐标各自度量的内容，配合表 1 读取退化后的绝对 New。图中横轴从局部范围起始，两个数据集的坐标范围分别设置。PPT 可以与平均退化 New/H 表并列。[精确作图数据](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/figure_B_scatter_per_seed.csv>)。

### 图 C 同 seed 配对校准差值

**建议图注**  MaPLe+TCPT 相对 MaPLe 的新类别校准指标差值。左列为 New ECE10 差值，单位为 pp，右列为 New NLL 差值，单位为 nats/图像。所有差值均按同数据集、同 seed、同图像条件计算 `TCPT−MaPLe`，负值表示对应校准指标降低。灰色三种标记和线型保留 seed 1/2/3，橙色菱形与线段为三 seed 均值，黑色水平线为零差值。类型内的 L1/L2/L3 使用图 A 所列参数，各类型分组显示。

**使用建议**  论文采用两行两列的全宽图，PPT 按数据集拆分成两张图。正文至少同时给出 Flowers102 Blur L3 的 ΔECE=+2.54 pp、ΔNLL=+0.0821 与 ΔNew=+1.56 pp，以及 JPEG 的 ECE/NLL 方向分歧。seed 轨迹和零线应完整保留。[全部同 seed 数据](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq3_paired_condition_per_seed.csv>)，[配对均值、标准差与准确率](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq3_paired_condition_summary.csv>)。

### 图 D 固定样例的实际退化

**建议图注**  冻结 V1.0 协议下的真实图像退化样例。左侧为 DTD 的 `banded_0060.jpg`，右侧为 Flowers102 的 `image_01030.jpg`，分别取自正式 Zero-shot CLIP seed 1 Base 导出的第一张图像。每行按 Clean/L1/L2/L3 显示同一图像，各行对应 Noise、Blur、Gamma、JPEG，参数依次为 0.08/0.18/0.38、1/3/6 px、1.3/1.8/2.5、70/40/15。退化作用于 Bicubic Resize 和 CenterCrop 后的 224×224 RGB uint8，位于 ToTensor/Normalize 之前。两张 Clean 图像从无损本地副本恢复，26 个 Clean/Corrupted RGB 像素哈希均与正式导出记录一致。

**使用建议**  该图解释协议中的图像操作。每个等级均从同一 Clean 输入生成，Noise 的三级共用标准正态场。固定样例按正式导出顺序选取，图像恢复过程和原始 image_id 必须随图保留。数值分析全部使用正式结果。[逐图来源和像素哈希](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/assets/provenance.json>)，[实际退化与核验代码](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/prepare_examples.py>)。

### 图 S1 ECE 分箱敏感性

**建议图注**  同 seed 的 TCPT−MaPLe New ECE 差值在 15 bins 和 20 bins 下的结果。行对应 DTD、Flowers102，列对应分箱数，单位为百分点。seed 标记和均值表示方式与图 C 相同。主协议采用 10 bins，78 个 seed×条件配对及 26 个条件均值在 10/15/20 bins 间均保持差值方向。

**使用建议**  附录中与图 C 对照，注明绝对幅度随分箱改变。完整数值用于检查每个条件和 seed。[逐 seed 分箱数据](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq3_binning_sensitivity_per_seed.csv>)，[均值分箱数据](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables/rq3_binning_sensitivity_mean.csv>)。

## 4 全部格式

| 图表 | 内容 | PNG | PDF | SVG |
| --- | --- | --- | --- | --- |
| A | 两个数据集的四类型 New Accuracy 强度曲线 | [PNG](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/figures/paper/figure_A_new_accuracy_curves.png>) | [PDF](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/figures/paper/figure_A_new_accuracy_curves.pdf>) | [SVG](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/figures/paper/figure_A_new_accuracy_curves.svg>) |
| B | Clean New 与平均 New Drop 散点图 | [PNG](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/figures/paper/figure_B_clean_vs_drop.png>) | [PDF](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/figures/paper/figure_B_clean_vs_drop.pdf>) | [SVG](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/figures/paper/figure_B_clean_vs_drop.svg>) |
| C | TCPT−MaPLe 的同 seed New ECE/NLL 差值 | [PNG](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/figures/paper/figure_C_paired_calibration.png>) | [PDF](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/figures/paper/figure_C_paired_calibration.pdf>) | [SVG](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/figures/paper/figure_C_paired_calibration.svg>) |
| D | 两张固定真实样例的四类三级退化 | [PNG](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/figures/paper/figure_D_degradation_examples.png>) | [PDF](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/figures/paper/figure_D_degradation_examples.pdf>) | [SVG](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/figures/paper/figure_D_degradation_examples.svg>) |
| 表 1 | Clean 与等权退化关键指标 | [PNG](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/figures/paper/table_1_key_results.png>) | [PDF](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/figures/paper/table_1_key_results.pdf>) | [SVG](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/figures/paper/table_1_key_results.svg>) |
| S1 | ECE 15/20 bins 配对方向敏感性 | [PNG](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/figures/paper/figure_S1_ece_binning_sensitivity.png>) | [PDF](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/figures/paper/figure_S1_ece_binning_sensitivity.pdf>) | [SVG](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/figures/paper/figure_S1_ece_binning_sensitivity.svg>) |

PPT 目录另外提供按数据集拆分的图 A、图 C 和表 1，以及图 B、图 D 的大字号版本，共八组 PNG/SVG。该目录提供后续 PPT 排版所需图像。[PPT 图像目录](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/figures/ppt>)。

## 5 最终编排检查

- 表 1 的百分数与百分点、图 C 的差值方向、三 seed 的样本标准差定义需保留在最终图注。
- 图 A 的实际参数、图 C 的全部 seed、图 D 的恢复来源与哈希核验应随图使用。
- 论文图以 PDF 或 SVG 导入，PPT 优先 SVG，图片兼容性需要时使用 PNG。缩放后检查文字清晰度。
- 主文的平均退化结果随附逐类型表，完整 seed 与等级结果随附 CSV。报告中的反转、小幅负 Drop 和同 seed 例外随结论一起保留。

所有图表的数据来源和输出 SHA256 均已登记。[图表清单](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/figures_manifest.json>)，[最终检查记录](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/ANALYSIS_VALIDATION.json>)。
