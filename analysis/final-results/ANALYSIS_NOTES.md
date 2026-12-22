# 分析核查与讨论笔记

## 版本、协议与证据

阶段 5 只读取本地已验收的运行材料。正式增强执行代码为 `504eeeeae1a9d357eabf4b726c0d459b182189df`，结果提交为 `9a61eec7cd75700ffc4d5f932a1e0578eaded65f`。历史对照为 `formal-v1-confirmed-01`，增强运行为 `enhancement-v1-formal-20261124-01`。以下链接均从本目录解析。

| 已核查材料 | 本分析怎样使用 |
| --- | --- |
| [V1.0 完整协议](../../course_eval/PROTOCOL_V1.md) · [机器配置](../../course_eval/protocol_v1.json) · [运行记录](../../execution/formal-v1-confirmed-01/execution_manifest.json) | 核对数据集、候选类别、模型、强度、处理顺序和校准定义 |
| [V1.0 正式报告](../../execution/formal-v1-confirmed-01/audit/FORMAL_COMPLETION_REPORT.md) · [独立复算](../../execution/formal-v1-confirmed-01/audit/INDEPENDENT_RECOMPUTATION_REPORT.md) · [历史分析](../formal-v1-confirmed-01/PAPER_RESULTS_ANALYSIS.md) | 576 份 Corrupted、48 份带历史 seed 标签的 Clean 导出。原始正式比较覆盖四类三级 |
| [V1.0 逐 seed](../../execution/formal-v1-confirmed-01/audit/tables/base_new_h_metrics_per_seed.csv) · [正式汇总](../../execution/formal-v1-confirmed-01/audit/tables/clean_corrupted_metrics_summary.csv) · [来源哈希快照](../formal-v1-confirmed-01/formal_source_hashes_after.json) | 312 行逐 seed 记录与 104 行方法条件均值、SD；用于 RQ1、RQ2 和跨阶段对照 |
| [Clean→Corrupted 转移](../extension-v1/error_transitions/transition_per_seed.csv) · [验收与分组定义](../extension-v1/error_transitions/ERROR_TRANSITION_REPORT.md) | 限定相同六个增强条件，并按有效 seed 去掉 Zero-shot 的重复别名 |
| [冻结增强协议](../extension-v1/enhancement/ENHANCEMENT_PROTOCOL_V1.md) · [机器参数](../extension-v1/enhancement/enhancement_protocol_v1.json) · [正式运行手册](../extension-v1/enhancement/FORMAL_RUNNING.md) | 双边滤波 d=5、sigmaColor=50、sigmaSpace=5；Unsharp Mask 3.0/150/0；Lab L 通道 CLAHE 2.0、8×8 |
| [阶段 4 正式验收报告](../extension-v1/enhancement/runs/enhancement-v1-formal-20261124-01/FORMAL_EVALUATION_REPORT.md) · [RUN_RECORD.json](../extension-v1/enhancement/runs/enhancement-v1-formal-20261124-01/RUN_RECORD.json) | 核对执行 SHA、240 份 Enhanced、249,300 行配对、24,930 组图像条件及存档验收状态 |
| [paired_per_seed.csv](../extension-v1/enhancement/runs/enhancement-v1-formal-20261124-01/paired_per_seed.csv) · [paired_summary.csv](../extension-v1/enhancement/runs/enhancement-v1-formal-20261124-01/paired_summary.csv) | 120 行逐 seed Base/New 成对指标，48 行方法条件汇总。各对照列回接 V1.0 同 seed |
| [condition_summary.csv](../extension-v1/enhancement/runs/enhancement-v1-formal-20261124-01/condition_summary.csv) | 12 个条件，复核四方法等权的识别及校准差值、H 升降方法数 |
| [image_quality_summary.csv](../extension-v1/enhancement/runs/enhancement-v1-formal-20261124-01/image_quality_summary.csv) · [逐图质量原表](../../env/s4-20261124/outputs/course_enhancement_v1_quality/enhancement-v1-formal-20261124-01/image_quality.csv) · [质量哈希清单](../../env/s4-20261124/outputs/course_enhancement_v1_quality/enhancement-v1-formal-20261124-01/quality_manifest.json) | 从本地备份的 24,930 行重算 24 个 Base/New 条件均值和 12 个合并条件均值 |
| [transitions_per_seed.csv](../extension-v1/enhancement/runs/enhancement-v1-formal-20261124-01/transitions_per_seed.csv) · [transitions_summary.csv](../extension-v1/enhancement/runs/enhancement-v1-formal-20261124-01/transitions_summary.csv) | 240 行逐组转移，96 行方法条件及 Base/New 汇总；用三状态 NPZ 直接验证两段边际计数 |
| [V1.0 资源记录](../../execution/formal-v1-confirmed-01/audit/resource_usage.json) · [阶段 4 资源记录](../extension-v1/enhancement/runs/enhancement-v1-formal-20261124-01/RESOURCE_USAGE.json) | V1.0 正式 CLI 墙钟 5,901.97 s。阶段 4 GPU 正式过程 3,191 s、CPU 质量计算 758 s、峰值 PyTorch 保留显存 1.527 GiB。两阶段计时覆盖的工作不同 |

## 阶段 5 实际完成的复核

1. **来源身份与内容。** 阶段 4 结果目录、冻结参数及运行文档与指定结果提交作 Git 内容比较。选用的 V1.0 正式逐 seed 表、均值表、报告及资源记录与既有来源快照的 SHA-256 相符。阶段 4 的质量清单与运行记录相符，逐图质量 CSV 的 SHA-256 为 `8c31744a5fc7e817afe28bedc99ce11c89b245e209db79edcb71459866f425e9`。
2. **统计复核。** 比较 V1.0 逐 seed 重算结果与正式均值/SD；核验同条件下三个历史 Zero-shot 标签指标一致。阶段 4 的全部 Corrupted 指标与历史逐 seed 表对齐；核验 H 的调和均值、Enhanced − Corrupted 的逐 seed 配对差值、两张 seed 汇总表全部数值列，以及条件汇总。数值比较使用绝对容差 `1e-10`，计数和身份精确核对。
3. **三状态配对。** 读取保存的 [V1.0 预测](../../outputs/course_robustness_v1/formal-v1-confirmed-01/predictions/) 和 [阶段 4 本地预测](../../env/s4-20261124/outputs/course_enhancement_v1_formal/enhancement-v1-formal-20261124-01/predictions/)。在全部 240 个 Base/New 组合中，逐行核对三个状态的 ID、标签和类序，对有限 logits 取 argmax。共 249,300 条三状态链，两段的 CC、CW、WC、WW 均与对应阶段转移表一致。图像身份比对和三状态计数使用本地 CPU。
4. **图像质量。** 使用 8 位 RGB 上的 PSNR（dB）及三通道平均 SSIM（11×11 高斯窗、σ=1.5）。以 dataset、Base/New、image_id、退化、等级为键检查唯一性。六个逐图质量字段均为有限数，逐图差、各组图像数、均值与验收表相符。[质量度量实现](../extension-v1/enhancement/enhancement.py)
5. **图 5。** 固定使用两个数据集的首张历史 Base 图及 L2。Clean、Corrupted 取已有无损裁图和预览。Noise/Gamma 的 Enhanced 来自原预览；Blur 取留档 Unsharp 评审图的 Candidate 原尺寸 RGB 子图。六组三联图的 18 个面板（含重复 Clean）在排版前以 224×224 RGB 字节计算哈希，与历史 Clean 或正式增强 metadata 对应项一致。图 5 展示的是归一化前的像素。[原评审排版坐标](../extension-v1/enhancement/review_unsharp.py) · [六组样例与哈希](figure5_sources.json)

## 解释时容易混淆的分母

| 指标 | 分母或统计单位 | 可以回答 |
| --- | --- | --- |
| H / ΔH | 同 dataset、method、seed、条件下 Base/New 的准确率；先算 H 或配对差，再跨 seed 汇总 | 两组候选集之间的识别平衡及净变化 |
| 增量 / 原 H 损失 | 宏平均 ΔH 除以宏平均 Clean − Corrupted H | 平均性能差距缩小了多大比例 |
| CWC / CW | Clean 正确、Corrupted 错误的预测行 | 退化引入的错误中，多少在同一行被增强修复 |
| CW%、WC%、Top-1 改变率 | 对应分组的全部预测行 | 增强的纠正、损伤、始终答错但改变预测类别的规模 |
| PSNR / SSIM 变化 | 每张图在一个退化等级下的一次配对，对模型与 seed 去重 | 相对 Clean 参考裁图的像素保真变化 |
| New ECE15 / NLL | 各 seed 在 New 样本上的概率分布；ECE 先分箱，NLL 逐样本取真实类别负对数概率 | 置信度与命中率的一致性，以及概率预测对真实标签的损失 |

例如，阶段 4 的 Base 净增加 2,383 个正确预测，相当于 115,020 条 Base 预测行的 2.07%；表 3 中各方法、数据集等权的 Base Accuracy 则提高 1.93 pp。前者按实际预测条数加权，后者按方法和数据集加权。又如锐化挽回 21.05% 的宏平均 H 损失，同时恢复 28.27% 的 New 类初次失误，两数的分母与物理意义不同。

## 值得共同讨论的研究结论

- **基线与敏感性。** PromptSRC 的 Clean 起点和平均退化 H 最高，Zero-shot 的平均 H Drop 最小。报告“谁更鲁棒”时，需要先约定决策指标。Base/New 分别在历史候选集内分类，现有数据无法换算所有类别共同竞争时的准确率。
- **锐化的跨方法一致性。** 16 个数据集 × 方法 × 强度单元的均值全部向上，是本协议内最一致的恢复结果。图像边界变清晰可作解释线索，但模型究竟使用了哪些形状或纹理信息，当前没有特征级证据。
- **双边滤波的效应量。** DTD Noise L3 的 MaPLe ΔH 为 +0.03 ± 0.35 pp，MaPLe+TCPT 为 −0.24 ± 0.31 pp。小幅正负号应与同 seed 差值的离散程度一并展示。三个 seed 来自既有训练，固定的噪声场在模型间共享。
- **CLAHE 的净损伤。** Gamma 条件下也出现三阶段 CWC，但足以抵消收益的新错来自此前已能正确识别的样本。图像更接近参考像素与 CLIP 的类别判别可以分离。Gamma 在增强前的 H 损失已经很小，讨论恢复百分比时宜同时给出绝对 pp。
- **校准的两种问题。** 主报告的 ECE15 是 Top-1 等宽分箱误差；NLL 使用真实类概率。还可对照数值敏感性，例如 Flowers102 Blur L2 的 MaPLe ΔECE15 为 −0.13 ± 4.03 pp，同条件的 ΔNLL 为 −0.2161 ± 0.0541 nats/图。单一均值容易漏掉校准结果的 seed 差异。
- **解释范围。** 12 个质量—识别条件点反复使用同一批图像，算子与退化一一绑定。图 3 的相关性适合解释这些已测条件的排序。没有用 seed SD 代替置信区间，也没有把模型实例、不同等级或重复预测当作独立图像做显著性检验。结论限于这两个数据集、主干、固定参数与强度。

## 文件与复核入口

[最终分析](FINAL_RESULTS.md) 按 RQ1–RQ4 组织证据。[核心统计表](SUMMARY_TABLES.md) 保留 Clean、V1.0 全退化、增强条件、训练 seed 离散程度及三阶段错误追踪。五张图均提供 PNG 和 SVG。框架图的 SVG 保留独立文本与箭头；图 5 的 SVG 内嵌真实位图。

在已有 pandas、NumPy、Matplotlib、Pillow 及 Git 的本地环境中，从仓库根目录运行以下命令。脚本按自身位置定位输入；历史数据和已解包的阶段 4 本地备份需位于上表路径。本机使用 Python 3.12.14、pandas 3.0.1、NumPy 2.3.5、Matplotlib 3.9.2 和 Pillow 13.0.0 进行分析与排版。

```text
python -B analysis/final-results/analyze.py
python -B analysis/final-results/plot_results.py
```

第一条命令执行来源复核并重建表 1–8。第二条生成图 2–5 和图 5 来源清单。五张 PNG 已逐张查看，五份 SVG 均通过 XML 解析。图 2 将接近零的差值保留到足以分辨正负的精度。图 1 的可编辑源文件为 [01_framework.svg](figures/01_framework.svg)，可按 [图 1 设计记录](figure-plan.json) 独立渲染。[图 1 渲染核查](figures/01_framework.qa.json)

