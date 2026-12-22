# CLIP 提示学习在图像质量变化下的表现与改善

**固定增强能恢复多少识别性能，首先取决于图像受到了哪一种退化。** 在 DTD 和 Flowers102 的六个正式增强条件上，四种方法的宏平均 H 从 Clean 的 **73.93%** 降到 Corrupted 的 **50.93%**，经增强后回到 **52.66%**。锐化挽回了模糊造成的 H 损失的 **21.05%**；双边滤波只挽回了噪声损失的 **0.86%**；Gamma 变暗经过 CLAHE 后，H 与 Clean 的差距进一步扩大。[核心统计表，表 8](SUMMARY_TABLES.md)

## 实验范围与比较单位

![图 1　完整实验框架](figures/01_framework.png)

**图 1　从同一裁图得到三个可配对状态。** V1.0 在两数据集上评测 Clean 与四类退化的 L1/L2/L3。阶段 4 使用其中 Noise、Blur、Gamma 的 L2/L3，读取原 Corrupted 预测，新增 Enhanced 预测。RGB 增强发生在退化之后、CLIP 归一化之前，算子只接收退化图像。三个图像状态使用相同的冻结 ViT-B/16 和历史候选类顺序。[框架矢量图](figures/01_framework.svg) · [V1.0 协议](../../course_eval/PROTOCOL_V1.md) · [冻结增强协议](../extension-v1/enhancement/ENHANCEMENT_PROTOCOL_V1.md)

| 测试集 | Base 类 / 图 | New 类 / 图 | 如何配对 |
| --- | ---: | ---: | --- |
| DTD | 24 / 864 | 23 / 828 | 同一图像 ID、真实标签、候选类顺序 |
| Flowers102 | 51 / 1,053 | 51 / 1,410 | 同一图像 ID、真实标签、候选类顺序 |

- **识别。** Base 和 New 分别在各自候选集上求 Top-1 Accuracy。每个 seed 先求 H = 2 × Base × New / (Base + New)，再汇总。MaPLe、MaPLe+TCPT、PromptSRC 的离散程度是三个训练 seed 的样本标准差。Zero-shot CLIP 只计一次。
- **两套退化范围。** RQ2 的 V1.0 总平均把四类三级的 12 个条件等权。RQ3–RQ4 的识别宏平均把两个数据集、四方法、三退化、两等级的 48 个单元等权。两者覆盖的强度不同。差值保留正负号，增强差值均为 Enhanced − Corrupted。
- **图像与预测。** 4,155 张不同测试图像各经历六个增强条件，得到 24,930 组逐图质量记录。每组图像进入十个模型实例（一个确定性模型，加三个提示方法各三 seed），共 249,300 行配对预测。错误转移的总计数以预测行为单位，PSNR/SSIM 以图像条件为单位。[验收与来源索引](ANALYSIS_NOTES.md)

## RQ1　提示学习对 Base 和 New 类别的泛化表现如何？

三个提示学习方法在两个数据集的 Clean Base 均超过 Zero-shot CLIP，增幅为 **24.18–29.67 pp**。这项优势没有等幅传递到 New。MaPLe 和 MaPLe+TCPT 的 Clean New 在 DTD 分别低于 Zero-shot **2.21、0.68 pp**，在 Flowers102 分别低 **4.66、2.91 pp**。两种方法的 H 仍然提高，主要受 Base 大幅提高带动。[Clean 的 Base、New、H 与 seed 标准差，表 1](SUMMARY_TABLES.md)

**PromptSRC 在两数据集上给出最高的 Clean H**，DTD 为 **71.12 ± 1.94%**，Flowers102 为 **86.51 ± 0.21%**。它在 DTD 的 New 达到 62.28%，较 Zero-shot 高 1.89 pp；在 Flowers102，二者的 New 均为 77.45%，PromptSRC 的 H 优势来自更高的 Base。训练不确定性也随数据集变化，例如 MaPLe+TCPT 的 Clean New 在 DTD 为 **59.70 ± 5.78%**，在 Flowers102 为 **74.54 ± 0.56%**。用单个 seed 评价泛化会掩盖这种差异。[Clean 逐 seed 证据](../formal-v1-confirmed-01/tables/rq1_clean_seed_differences_vs_clip.csv)

## RQ2　不同提示方法对三类退化的鲁棒性有何差异？

**按退化后的绝对 H 排名，与按各自 Clean 起点计算 H 损失，答案不同。** V1.0 的 12 条件平均中，PromptSRC 的 H 在 DTD、Flowers102 均最高（57.70%、70.62%）；Zero-shot 的 H 损失在两者均最小（11.95、13.29 pp），其 Clean 起点也最低。换成 New Accuracy，DTD 由 PromptSRC 领先（50.80%），Flowers102 则由 Zero-shot 领先（62.99%）。[四类退化的 H 和损失，表 2](SUMMARY_TABLES.md) · [V1.0 全指标汇总](../formal-v1-confirmed-01/tables/rq2_equal_weight_average_summary.csv)

| 高强度条件（Corrupted L3） | DTD 最高 H | Flowers102 最高 H |
| --- | --- | --- |
| Gaussian noise，σ = 0.38 | MaPLe+TCPT，23.77% | MaPLe+TCPT，30.52% |
| Gaussian blur，σ = 6 px | MaPLe，30.00% | MaPLe+TCPT，40.24% |
| Gamma darkening，γ = 2.5 | PromptSRC，69.38% | PromptSRC，82.88% |

按同一类型的三个等级等权，Flowers102 的 MaPLe+TCPT 在 Noise、Blur 上的 H 分别为 **57.82%、61.94%**，PromptSRC 分别为 **57.69%、60.11%**；后者在 Gamma 上达到 **84.51%**。DTD 则由 PromptSRC 在三类退化的三级平均 H 上领先，但在 Blur L3 被 MaPLe 超过。尤其是 Flowers102 的 Noise 平均 H 仅差 0.13 pp，三 seed 的排名适合作为描述性比较。[逐强度与逐方法统计](../formal-v1-confirmed-01/tables/rq2_condition_summary.csv) · [三级等权均值与标准差，表 2](SUMMARY_TABLES.md)

逐样本看，下降是**新增错误减去同时发生的纠正**。仅看随后做增强的六个条件，Base 从 Clean 到 Corrupted 有 32,606 次正确→错误（CW），同时有 2,263 次错误→正确（WC）；New 的两项分别为 32,754、4,167。New 的正确性状态改变占 27.50%，Top-1 类别改变占 42.73%，其中有 20,456 次始终答错但换了错误类别。[两阶段错误转移，表 5](SUMMARY_TABLES.md)

## RQ3　传统图像增强能恢复 CLIP 的识别性能吗？

![图 2　分数据集、方法和强度的 H 对照](figures/02_h_scores.png)

**图 2　同一行连接 Corrupted 与 Enhanced 的绝对 H。** 右侧数字为配对 ΔH（pp）。误差线是各状态三个训练 seed 的样本标准差，配对差值的标准差另列于表 6。[矢量图](figures/02_h_scores.svg) · [逐方法估计与配对标准差](SUMMARY_TABLES.md)

| 冻结处理 | 四个数据集 × 等级条件的四方法平均 ΔH | 逐方法方向 |
| --- | --- | --- |
| Blur → Unsharp Mask | +2.95 至 +9.90 pp | 16/16 个方法条件提高 |
| Noise → Bilateral Filter | −0.04 至 +0.67 pp | 12/16 个方法条件提高，DTD L3 为 2 升 2 降 |
| Gamma → CLAHE | −2.21 至 −1.63 pp | 16/16 个方法条件下降 |

**锐化的恢复幅度最大，且跨方法方向一致。** Blur L2/L3 上，Flowers102 的四方法均值分别提高 **9.90、9.02 pp**，DTD 分别提高 **5.11、2.95 pp**。将两数据集和两强度等权后，H 由 41.89% 回到 48.64%，与 73.93% 的 Clean 水平仍有明显距离。对于 Clean 正确、模糊后才出错的预测，锐化让 Base 的 **4,070 / 15,195（26.79%）**、New 的 **4,021 / 14,225（28.27%）** 重新答对。这给出了对“恢复”的逐样本解释。[宏平均与三阶段追踪，表 7–8](SUMMARY_TABLES.md)

**双边滤波的效果依赖数据集和等级。** Flowers102 Noise L2 的四种方法 H 全部提高，平均 +0.67 pp；DTD Noise L2 的平均 H 提高 0.34 pp，但 New Accuracy 下降 0.14 pp。到 DTD L3，H 平均变化为 −0.04 pp。对原本答对、加噪后答错的 New 预测，双边滤波只恢复 **692 / 16,476（4.20%）**。[逐条件结果与三阶段追踪，表 4、7](SUMMARY_TABLES.md)

**CLAHE 会纠正一部分错误，也会引入更多错误。** Gamma L2/L3 上，New 的 Corrupted→Enhanced 有 **1,172** 次纠正，同时产生 **1,979** 次新错误。其中 **1,544** 次在 Clean 与 Corrupted 阶段都正确，经过 CLAHE 才答错。Gamma 的宏平均 H 原先只比 Clean 低 1.66 pp，处理后又降低 1.87 pp。即使某些图像能被救回，净收益仍为负。[三阶段逐样本追踪与总体差距，表 7–8](SUMMARY_TABLES.md)

## RQ4　图像保真、语义识别与置信度是否同步改善？

![图 3　每个条件中图像质量变化和 H 变化的关系](figures/03_quality_and_recognition.png)

**图 3　每个面板有六个条件点。** 横轴在相同 Clean 参照下逐图求 PSNR 或 SSIM 差值，再对该条件的 Base/New 图像合并平均；纵轴为同一条件四方法等权 ΔH。每个数据集的左右两幅使用同一组 ΔH。颜色区分退化，点形区分等级。[矢量图](figures/03_quality_and_recognition.svg) · [条件表，表 4](SUMMARY_TABLES.md)

12 个数据集 × 退化 × 等级条件的平均 PSNR 和 SSIM 全部改善。**最鲜明的反例是 Gamma**：CLAHE 后 PSNR 提高 **2.45–2.70 dB**，SSIM 提高 **0.0047–0.1718**，同条件的 H 却全部下降。Flowers102 Gamma L3 的 SSIM 增幅最大（+0.1718），H 下降 2.21 pp。相反，Flowers102 Blur L3 的 SSIM 只增 0.0156，H 却增 9.02 pp。条件合并也会遮住子群差异，例如 DTD Gamma L2 的总体 SSIM 增 0.0047，而 Base 子集下降 0.0025。[分候选集的质量汇总](../extension-v1/enhancement/runs/enhancement-v1-formal-20261124-01/image_quality_summary.csv)

按这 12 个条件的变化量排序，ΔPSNR 与 ΔH 的 Spearman ρ 为 **−0.497**，ΔSSIM 与 ΔH 为 **−0.231**。在本协议中，按保真收益给增强条件排序，不能可靠地预测识别收益的排序。三种算子各自绑定一种退化，多个条件复用同一图像；这两个相关系数只描述条件间关系，逐张图像的因果解释超出了该比较的范围。[条件统计与计算口径，表 8](SUMMARY_TABLES.md)

![图 4　New 的 ECE 和 NLL 配对变化](figures/04_calibration.png)

**图 4　增强前后 New 类校准的两种读数。** 左列为 15 个等宽分箱的 ECE 差值，右列为 NLL 差值，两者向左均表示改善。点为方法的配对均值，学习方法的误差线为三个同 seed 差值的样本标准差。[矢量图](figures/04_calibration.svg) · [配对差值及标准差，表 6](SUMMARY_TABLES.md)

New NLL 从 **2.1510 降至 2.1000 nats/图**，同期 New ECE15 从 **12.3941% 升至 12.6482%**。采用 10、20 个分箱时，宏平均 ECE 差值仍为正（+0.2740、+0.1533 pp）。DTD Blur L2 是一个同条件例子：平均 H 增 5.11 pp、NLL 降 0.1424，而 ECE15 升 1.22 pp。NLL 看每张图分给真实类别的概率，对真实类概率极低的错误更敏感；ECE 衡量按 Top-1 置信度分箱后，各箱置信度与命中率的差距。模型可以给真实类别更高的概率，同时让某些置信区间的命中率与报出的置信度更加偏离。现有汇总足以确认指标方向分歧，无法单凭 ECE 的绝对误差判断过度或不足置信。[总体、分条件与方法结果，表 3–6](SUMMARY_TABLES.md)

![图 5　两个数据集真实 L2 图像的三列对照](figures/05_matched_images.png)

**图 5　固定样例的 Clean / Corrupted / Enhanced。** 每个数据集取历史 Base 测试清单首图，统一展示 L2。DTD 为 `dtd/images/banded/banded_0060.jpg`，Flowers102 为 `oxford_flowers/jpg/image_01030.jpg`。第二行可见锐化后条带边界与花瓣轮廓的变化，第三行可见 CLAHE 对局部明暗的改变。六组面板都通过正式 RGB 哈希比对。样例按历史顺序选取，效果大小由全量统计给出。[矢量排版与原样例](figures/05_matched_images.svg) · [逐样例来源、哈希和指标](figure5_sources.json)

## 留给项目讨论的三个判断

1. **用哪一种“鲁棒”描述提示学习？** 若关注部署后还剩多少准确率，应报告退化后的 New 和 H；若关注相对自身起点的敏感性，应并列给出 Drop。两种读法会得到不同方法排序。
2. **用什么衡量增强的价值？** ΔH 给出净效果；三阶段追踪还能说明原本正确的预测救回了多少、原本稳定的预测损失了多少。CLAHE 正好同时出现这两种现象。
3. **对机制能说到哪一步？** 模糊后边界更清晰、局部对比度改变，都是在图中可观察的现象。现有结果能够比较固定处理的效果，尚不能确定模型依赖了哪一条边缘、颜色或纹理线索。[解释边界与证据清单](ANALYSIS_NOTES.md)

