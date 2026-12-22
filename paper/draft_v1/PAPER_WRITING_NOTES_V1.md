# 论文第一版的结构、证据与版面说明

本版题名采用《CLIP 提示学习的类别泛化、图像退化鲁棒性与置信度分析》。统计结果复用已验收运行 `formal-v1-confirmed-01` 及其离线分析。正文采用一张汇总表和两张核心结果图。[论文初稿](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/paper/draft_v1/PAPER_DRAFT_V1.md>)，[已验收分析报告](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/PAPER_RESULTS_ANALYSIS.md>)。

## 1 论文结构

| 部分 | 内容与作用 | 正文证据 |
| --- | --- | --- |
| 摘要与关键词 | 概括固定检查点下的多维评测与主要例外 | 全部正式方法、数据集与 seed |
| 1 引言 | CLIP、提示学习、类别迁移与校准背景，明确三个研究问题 | 原论文 [1]–[6] |
| 2 实验设置 | ViT-B/16、历史16-shot检查点、独立Base/New候选、退化顺序、指标及聚合 | 表1，冻结V1协议 |
| 3.1 RQ1 | Base/New均值差异、PromptSRC的数据集例外与DTD的seed例外 | 表1 |
| 3.2 RQ2 | 绝对New、相对Drop、类型排序和负Drop | 表1，图1 |
| 3.3 RQ3 | Clean与退化的同seed校准差值，结合NLL和Accuracy解释反转 | 图2 |
| 4 讨论与结论 | 归纳不同指标的表现差异及适用范围 | 两数据集、三个历史seed、共享测试图像 |
| 参考文献 | 10篇原始论文，按首次引用顺序编号 | 单独的文献核对记录 |

正文连同图注的逐字符计数见统计文件，题名、摘要、关键词和参考文献分别记录。[字数统计](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/paper/draft_v1/WORD_COUNT.md>)。

## 2 图表可读性与取舍

以A4纵向、170 mm正文版心作为本版排版假设。三张正文资产均输出PNG、PDF与SVG，PDF页面宽度固定为170 mm。坐标文字最小为8 pt，表格数值为8.3 pt。方法颜色、线型及名称沿用既有分析。图2增加配对差值方向标题，完整保留三个seed及均值。

| 原资产 | 阅读评估 | 本版使用 |
| --- | --- | --- |
| 图A | 八面板清楚覆盖全部四类型、三级强度与两数据集，缩到170 mm时原刻度偏小 | 重排为图1，放大字号，保留全部曲线、标准差与实际参数 |
| 图B | 双面板散点与边际标准差易读，可解释Clean New与Drop的关系 | 用于PPT或附带报告，正文相关数值由表1和RQ2承载 |
| 图C | 同seed轨迹能呈现均值掩盖的反向结果，原刻度在缩放后较密 | 重排为图2，放大文字，明确TCPT−MaPLe方向，按类型分段连线 |
| 图D | 四行样例直观解释实际退化，完整图需要较大面积 | 用于方法说明、PPT或附带报告，保留恢复来源与像素哈希说明 |
| 关键汇总表 | 原九列表格的数值在170 mm缩放后约6 pt | 重排为一张表的上下两个数据集面板，保留七项指标及三seed标准差 |
| 图S1 | 适合逐项检查ECE分箱的差值方向和幅度 | 随实验报告保留，正文仅报告10/15/20 bins的检查结果 |

原图表的完整图注和格式继续保存在既有计划中。本版重排仅读取已核验CSV中的均值、样本标准差和配对结果。[原图表计划](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/PAPER_FIGURE_PLAN.md>)，[本版制图脚本](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/paper/draft_v1/prepare_paper_figures.py>)。

### 2.1 正文布局

1. 表1置于实验设置之后，全宽170 mm，先建立Clean与等权退化的共同数值背景。DTD与Flowers102作为同一表的两个面板。
2. 图1置于RQ2的数值解释之后，全宽170 mm。四类型分别标注参数，Clean在四列重复显示，阴影为三seed样本标准差。
3. 图2置于RQ3的配对解释之后，全宽170 mm。两行对应数据集，两列对应New ECE10与New NLL，保留全部seed点、类型分组和零线。
4. 图注与对应资产相邻放置，分页按课程模板确定。正文图1映射原图A，正文图2映射原图C。

### 2.2 格式索引

| 正文资产 | PNG | PDF | SVG |
| --- | --- | --- | --- |
| 表1 | [PNG](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/paper/draft_v1/figures/table_1_summary.png>) | [PDF](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/paper/draft_v1/figures/table_1_summary.pdf>) | [SVG](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/paper/draft_v1/figures/table_1_summary.svg>) |
| 图1 | [PNG](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/paper/draft_v1/figures/figure_1_new_accuracy.png>) | [PDF](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/paper/draft_v1/figures/figure_1_new_accuracy.pdf>) | [SVG](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/paper/draft_v1/figures/figure_1_new_accuracy.svg>) |
| 图2 | [PNG](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/paper/draft_v1/figures/figure_2_paired_calibration.png>) | [PDF](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/paper/draft_v1/figures/figure_2_paired_calibration.pdf>) | [SVG](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/paper/draft_v1/figures/figure_2_paired_calibration.svg>) |

## 3 正文中的数值证据位置

CSV筛选中的 `tcpt` 对应MaPLe+TCPT，`oxford_flowers` 对应Flowers102。所有Drop均以同方法、同数据集、同seed的Clean为基准。配对差值统一为TCPT−MaPLe。

| 正文位置 | 数值或判断 | 精确证据 |
| --- | --- | --- |
| RQ1 | DTD MaPLe/TCPT Base 80.02/80.86，CLIP 53.24 | `rq1_clean_results.csv`，dataset=dtd，method=maple/tcpt/clip，base_accuracy_mean |
| RQ1 | DTD两方法New较CLIP低2.21/0.68 pp，Flowers102低4.66/2.91 pp | 同表的new_accuracy_minus_clip_mean，保留原始负号 |
| RQ1 | PromptSRC Clean H在两个数据集最高，New为62.28/77.45 | 同表的h_mean和new_accuracy_mean，全四方法比较 |
| RQ1 | DTD MaPLe seed1 New较CLIP高2.29 pp | `rq1_clean_seed_differences_vs_clip.csv`，dataset=dtd，method=maple，seed=1 |
| RQ2 | 平均退化New最高为DTD PromptSRC 50.80、Flowers102 CLIP 62.99 | `rq2_equal_weight_average_summary.csv`，new_accuracy_mean，全方法比较 |
| RQ2 | 最小New Drop为DTD MaPLe 9.83、Flowers102 TCPT 12.3582 | 同表的new_accuracy_drop_pp_mean，全方法比较 |
| RQ2 | Flowers102 MaPLe 12.4232，TCPT 12.3582，差0.0650 pp | 同表，dataset=oxford_flowers，method=maple/tcpt，new_accuracy_drop_pp_mean |
| RQ2 | DTD Blur L3 MaPLe New/H 28.86/30.00 | `rq2_condition_summary.csv`，dataset=dtd，method=maple，corruption=gaussian_blur，level=3 |
| RQ2 | Flowers102 Noise/Blur的New类型均值由TCPT领先，Gamma/JPEG由CLIP领先 | `rq2_type_rankings.csv`，dataset=oxford_flowers，metric=new_accuracy_mean，rank=1 |
| RQ2 | DTD PromptSRC Gamma L1 New Drop −0.6441 pp | `rq2_negative_drop_conditions.csv`，dataset=dtd，method=promptsrc，corruption=gamma_darkening，level=1 |
| RQ2 | 每种类型的L1→L3 New均值非增 | `rq2_severity_transitions.csv`，metric=new_accuracy，from_level=1/2，全部方法与数据集 |
| RQ3 | Clean平均ΔECE −5.79/−2.20 pp，ΔNLL −0.1396/−0.0351 | `rq3_paired_condition_summary.csv`，corruption=clean，level=0 |
| RQ3 | 退化平均ΔECE −5.72/−1.62 pp，ΔNLL −0.1223/−0.0259 | `rq3_paired_average_summary.csv`，dataset=dtd/oxford_flowers |
| RQ3 | DTD Clean seed1 ΔECE +0.2479，ΔNLL +0.2545，ΔNew −9.30 | `rq3_paired_condition_per_seed.csv`，dataset=dtd，seed=1，corruption=clean，level=0 |
| RQ3 | Flowers102 Blur L3平均ΔECE +2.54，ΔNLL +0.0821，ΔNew +1.56 | `rq3_paired_condition_summary.csv`，dataset=oxford_flowers，corruption=gaussian_blur，level=3 |
| RQ3 | 同条件三seed ΔECE −4.44/+11.84/+0.23 pp | `rq3_paired_condition_per_seed.csv`，同条件，seed=1/2/3 |
| RQ3 | Flowers102 JPEG各级平均ECE降低、NLL升高 | `rq3_paired_condition_summary.csv`，dataset=oxford_flowers，corruption=jpeg_compression，level=1/2/3 |
| RQ3 | 78个配对在10/15/20 bins下ΔECE方向一致 | `rq3_binning_sensitivity_per_seed.csv`，全部78行，direction_changes_across_bins=False |

上述派生表均在既有分析目录内，原正式逐seed表、条件汇总和配对表的来源行号随相应派生表保留。[已核验派生表目录](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/tables>)，[正式审计表目录](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/execution/formal-v1-confirmed-01/audit/tables>)。

## 4 阅读时需要保留的解释边界

- Flowers102的平均New Drop差为0.0650 pp，正文保留两方法的四位小数并按描述性差异表述。对应三seed标准差约为TCPT 0.6304 pp、MaPLe 0.2070 pp。
- Flowers102 Blur L3的三seed ΔECE存在正负方向，图2完整保留。其平均NLL升高与New Accuracy提高同时出现，校准解释需要三项指标共同支持。
- DTD Clean seed1的配对方向与平均改善相反。DTD MaPLe的New也存在高于零样本的seed例外，正文均有记录。
- Base/New采用各自给定候选集，H基于这两组准确率计算。Zero-shot三个seed标签共享冻结模型、模板和输入。
- 退化等级仅在各类型内部排序，Gamma/JPEG参数属于项目协议。全部四类型、三级强度和三个seed都保留在图1或图2及附带数据中。

完整的逐类型结果、负Drop、seed配对与分箱检查随既有报告保留。[完整结果分析](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/PAPER_RESULTS_ANALYSIS.md>)。

## 5 需要人工确认的地方

1. 课程模板的作者、学号、单位、参考文献格式和版式要求。当前采用170 mm单栏版心假设，三张正文资产均按该尺寸制作。
2. 课程对2000字限制的具体口径。本版正文与三条图注为1740字，计入题名、摘要和关键词后为1924字，均按可见非空白字符逐个计数。参考文献、图内文字与表内数值另列。
3. TCPT与Flowers102原论文的会议页码在本版省略。作者、题名、年份和会议已核对，若模板要求完整页码，可在最终文献格式化时补齐。
4. 在最终编辑软件中按170 mm插入PDF/SVG后检查字号、线型和图注分页。图2的seed轨迹、图1的实际参数、表1的百分数与百分点单位应随图保留。
5. 如后续使用图D，应保留固定样例的恢复来源说明。两张样例的26个Clean/退化像素哈希与正式记录一致，图像副本来源已登记。

本版文献的完整核对信息与引用关系见单独记录。[文献核对](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/paper/draft_v1/REFERENCES_VERIFICATION_V1.md>)，[图D来源](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/analysis/formal-v1-confirmed-01/assets/provenance.json>)。
