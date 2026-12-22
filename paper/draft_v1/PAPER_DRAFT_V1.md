# CLIP 提示学习的类别泛化、图像退化鲁棒性与置信度分析

## 摘要

基于固定历史检查点，在DTD与Flowers102上比较零样本CLIP与三种提示学习方案。结果显示，Base收益、新类别表现、退化后的绝对准确率与相对下降具有不同排序。TCPT的平均校准改善伴随seed波动和局部反转，需联合考察准确率、ECE与NLL。

**关键词**　CLIP，提示学习，类别泛化，退化鲁棒性，置信度校准

<!-- MAIN_TEXT_START -->

## 1 引言

CLIP通过图文对齐支持零样本识别[1]。CoOp学习连续文本提示[2]，CoCoOp以条件提示处理类别迁移[3]，MaPLe联合学习视觉与语言提示[4]，PromptSRC引入自正则[5]，TCPT增加校准约束[6]。本文通过统一评测考察固定检查点的类别泛化、退化表现与预测校准是否一致。

## 2 实验设置

采用ViT-B/16、DTD[7]与Flowers102[8]，比较零样本CLIP、MaPLe、MaPLe+TCPT（简称TCPT）和PromptSRC。复用历史16-shot检查点与seed 1/2/3。Base、New分别使用各自给定的类别候选集合。

按冻结V1协议，Noise/Blur强度参考ImageNet-C[9]，Gamma/JPEG等级由项目设定。Clean沿用历史测试预处理。退化位于双三次缩放、224×224中心裁剪后，张量化与CLIP归一化前，同图跨方法与seed共享退化。

报告Base、New、H=2BN/(B+N)（B、N为两组准确率）、ECE[10]及自然对数NLL。ECE主协议采用10 bins。Drop=自身Clean−退化值，单位为百分点（pp），负值保留。先在seed内对四类型、各三级等权，再汇总三seed均值与样本标准差。

![表1 Clean与退化汇总](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/paper/draft_v1/figures/table_1_summary.png>)

表1　均值±样本标准差。Corrupt为12条件等权结果，Drop单位pp，其余为%。粗体标记最优均值。零样本三个seed标签共享模型与输入。

## 3 结果

### 3.1 RQ1 类别泛化

DTD的MaPLe/TCPT Base均值为80.02%/80.86%，CLIP为53.24%，New较CLIP低2.21/0.68pp。Flowers102对应New低4.66/2.91pp。PromptSRC的Clean H在两数据集最高，New在DTD为62.28%，Flowers102为77.45%，后者与CLIP均值相等。DTD MaPLe seed 1的New较CLIP高2.29pp，均值结论存在seed例外。

### 3.2 RQ2 退化鲁棒性

退化平均New在DTD以PromptSRC的50.80%最高，Flowers102以CLIP的62.99%最高。最小New Drop分别为MaPLe的9.83pp、TCPT的12.3582pp。Flowers102中MaPLe为12.4232pp，与TCPT仅差0.0650pp。

图1中各类型L1→L3的New均值均非增。DTD Blur L3的New/H以MaPLe的28.86%/30.00%最高。Flowers102的Noise/Blur类型平均New以TCPT最高，Gamma/JPEG以CLIP最高。DTD PromptSRC在Gamma L1的New Drop为−0.6441pp。

![图1 New准确率强度曲线](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/paper/draft_v1/figures/figure_1_new_accuracy.png>)

图1　New准确率强度曲线，阴影为三seed样本标准差。各类型实际参数随轴标注，等级在同类型内排序。

### 3.3 RQ3 置信度校准

以同seed的TCPT−MaPLe为配对差值（图2）。Clean下DTD/Flowers102平均ΔECE为−5.79/−2.20pp，ΔNLL为−0.1396/−0.0351。退化等权后，平均ΔECE为−5.72/−1.62pp，ΔNLL为−0.1223/−0.0259。

DTD Clean seed 1的ΔECE为+0.2479pp、ΔNLL为+0.2545、ΔNew为−9.30pp。Flowers102 Blur L3的均值ΔECE为+2.54pp、ΔNLL为+0.0821，ΔNew为+1.56pp。其三个seed的ΔECE为−4.44/+11.84/+0.23pp。Flowers102的JPEG三级均有平均ECE下降、NLL上升。10/15/20 bins下78个配对的ΔECE方向一致。

![图2 同seed校准差值](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/paper/draft_v1/figures/figure_2_paired_calibration.png>)

图2　New ECE与NLL的TCPT−MaPLe差值，单位分别为pp与nats/图像。灰色保留三个seed，橙色为均值，零线表示两方法指标相等。

## 4 讨论与结论

本评测中，Base、New、退化绝对准确率、相对下降与校准的排序各有差异。TCPT的均值改善包含seed与条件例外，应联合解释Accuracy、ECE与NLL。结果限于两数据集、三个seed与固定退化。各条件共享测试样本，本文报告描述性统计，结论适用于上述评测范围。

<!-- MAIN_TEXT_END -->

## 参考文献

[1] Radford A, Kim J W, Hallacy C, et al. Learning Transferable Visual Models From Natural Language Supervision. ICML, PMLR 139, 2021, 8748–8763. [原论文](https://proceedings.mlr.press/v139/radford21a.html)

[2] Zhou K, Yang J, Loy C C, Liu Z. Learning to Prompt for Vision-Language Models. International Journal of Computer Vision, 130, 2022, 2337–2348. [原论文](https://doi.org/10.1007/s11263-022-01653-1)

[3] Zhou K, Yang J, Loy C C, Liu Z. Conditional Prompt Learning for Vision-Language Models. CVPR, 2022, 16816–16825. [原论文](https://arxiv.org/abs/2203.05557)

[4] Khattak M U, Rasheed H, Maaz M, Khan S, Khan F S. MaPLe: Multi-Modal Prompt Learning. CVPR, 2023, 19113–19122. [原论文](https://openaccess.thecvf.com/content/CVPR2023/html/Khattak_MaPLe_Multi-Modal_Prompt_Learning_CVPR_2023_paper.html)

[5] Khattak M U, Wasim S T, Naseer M, Khan S, Yang M H, Khan F S. Self-regulating Prompts: Foundational Model Adaptation without Forgetting. ICCV, 2023, 15190–15200. [原论文](https://openaccess.thecvf.com/content/ICCV2023/html/Khattak_Self-regulating_Prompts_Foundational_Model_Adaptation_without_Forgetting_ICCV_2023_paper.html)

[6] Sharifdeen A, Shamshad F, Munir M A, et al. Towards Calibrating Prompt Tuning of Vision-Language Models. CVPR, 2026. arXiv 2602.19024. [原论文](https://arxiv.org/abs/2602.19024)

[7] Cimpoi M, Maji S, Kokkinos I, Mohamed S, Vedaldi A. Describing Textures in the Wild. CVPR, 2014, 3606–3613. [原论文](https://openaccess.thecvf.com/content_cvpr_2014/html/Cimpoi_Describing_Textures_in_2014_CVPR_paper.html)

[8] Nilsback M E, Zisserman A. Automated Flower Classification over a Large Number of Classes. ICVGIP, 2008. [原论文](https://www.robots.ox.ac.uk/~vgg/publications/2008/Nilsback08/)

[9] Hendrycks D, Dietterich T. Benchmarking Neural Network Robustness to Common Corruptions and Perturbations. ICLR, 2019. [原论文](https://arxiv.org/abs/1903.12261)

[10] Guo C, Pleiss G, Sun Y, Weinberger K Q. On Calibration of Modern Neural Networks. ICML, PMLR 70, 2017, 1321–1330. [原论文](https://proceedings.mlr.press/v70/guo17a.html)
