# 原始论文与引用关系核对

核对日期为2026年11月17日。采用出版方论文条目、作者预印本和作者数据集页面核对题名、作者顺序、年份、会议或期刊，以及初稿实际使用的页码。完整作者名单随下列记录保留。

## [1] CLIP

Alec Radford，Jong Wook Kim，Chris Hallacy，Aditya Ramesh，Gabriel Goh，Sandhini Agarwal，Girish Sastry，Amanda Askell，Pamela Mishkin，Jack Clark，Gretchen Krueger，Ilya Sutskever。

*Learning Transferable Visual Models From Natural Language Supervision*. ICML, PMLR 139, 2021, 8748-8763。 [原论文](https://proceedings.mlr.press/v139/radford21a.html)

引言中的图文对齐与零样本识别背景。

核对来源为 PMLR paper page and its BibTeX。

## [2] CoOp

Kaiyang Zhou，Jingkang Yang，Chen Change Loy，Ziwei Liu。

*Learning to Prompt for Vision-Language Models*. International Journal of Computer Vision, 130, 2022, 2337-2348。 [原论文](https://link.springer.com/article/10.1007/s11263-022-01653-1)

引言中的连续文本上下文学习。采用2022年IJCV正式版本。

核对来源为 Springer version-of-record page, publication date 2022-07-31。

## [3] CoCoOp

Kaiyang Zhou，Jingkang Yang，Chen Change Loy，Ziwei Liu。

*Conditional Prompt Learning for Vision-Language Models*. CVPR, 2022, 16816-16825。 [原论文](https://arxiv.org/abs/2203.05557)

引言中的输入条件提示及Base到New迁移动机。CoOp、CoCoOp承担相关工作引用。

核对来源为 Author arXiv abstract and indexed CVF publisher BibTeX。

## [4] MaPLe

Muhammad Uzair Khattak，Hanoona Rasheed，Muhammad Maaz，Salman Khan，Fahad Shahbaz Khan。

*MaPLe: Multi-Modal Prompt Learning*. CVPR, 2023, 19113-19122。 [原论文](https://openaccess.thecvf.com/content/CVPR2023/html/Khattak_MaPLe_Multi-Modal_Prompt_Learning_CVPR_2023_paper.html)

引言中的视觉与语言分支联合提示学习。

核对来源为 Indexed CVF publisher entry and its complete BibTeX。

## [5] PromptSRC

Muhammad Uzair Khattak，Syed Talal Wasim，Muzammal Naseer，Salman Khan，Ming-Hsuan Yang，Fahad Shahbaz Khan。

*Self-regulating Prompts: Foundational Model Adaptation without Forgetting*. ICCV, 2023, 15190-15200。 [原论文](https://openaccess.thecvf.com/content/ICCV2023/html/Khattak_Self-regulating_Prompts_Foundational_Model_Adaptation_without_Forgetting_ICCV_2023_paper.html)

引言中的自正则提示学习。

核对来源为 Indexed CVF publisher entry and its complete BibTeX。

## [6] TCPT

Ashshak Sharifdeen，Fahad Shamshad，Muhammad Akhtar Munir，Abhishek Basu，Mohamed Insaf Ismithdeen，Jeyapriyan Jeyamohan，Chathurika Sewwandi Silva，Karthik Nandakumar，Muhammad Haris Khan。

*Towards Calibrating Prompt Tuning of Vision-Language Models*. CVPR, 2026。 [原论文](https://arxiv.org/abs/2602.19024)

引言中的校准约束。原框架包含logit间隔的均值方差正则与文本嵌入矩匹配。本文实验方法为冻结的MaPLe+TCPT历史检查点。

核对来源为 Author arXiv record explicitly states Accepted to CVPR 2026 and matches the frozen TCPT repository citation。

## [7] DTD

Mircea Cimpoi，Subhransu Maji，Iasonas Kokkinos，Sammy Mohamed，Andrea Vedaldi。

*Describing Textures in the Wild*. CVPR, 2014, 3606-3613。 [原论文](https://openaccess.thecvf.com/content_cvpr_2014/html/Cimpoi_Describing_Textures_in_2014_CVPR_paper.html)

实验设置中的DTD数据集来源。

核对来源为 Indexed CVF entry and Oxford author publication page。

## [8] Flowers102

Maria-Elena Nilsback，Andrew Zisserman。

*Automated Flower Classification over a Large Number of Classes*. Indian Conference on Computer Vision, Graphics and Image Processing (ICVGIP), 2008。 [原论文](https://www.robots.ox.ac.uk/~vgg/publications/2008/Nilsback08/)

实验设置中的Flowers102数据集来源。数据版本由官方102类页面及正式协议确认。

核对来源为 Oxford author publication BibTeX and official 102-category dataset page。

官方数据版本与原论文关联由数据集页面确认。[Flowers102官方页面](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/index.html)

## [9] ImageNet-C

Dan Hendrycks，Thomas Dietterich。

*Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*. ICLR, 2019。 [原论文](https://arxiv.org/abs/1903.12261)

常见退化评测背景及Noise/Blur强度参考。Gamma/JPEG的具体等级由本项目协议给定。

核对来源为 Author arXiv record states ICLR 2019 camera-ready and supersedes arXiv 1807.01697。

## [10] Calibration / ECE

Chuan Guo，Geoff Pleiss，Yu Sun，Kilian Q. Weinberger。

*On Calibration of Modern Neural Networks*. ICML, PMLR 70, 2017, 1321-1330。 [原论文](https://proceedings.mlr.press/v70/guo17a.html)

置信度校准与ECE的指标背景。10 bins为项目主协议，15/20 bins为敏感性检查。

核对来源为 PMLR paper page and its BibTeX。

## 书目信息与实验数据的对应

背景论述分别引用[1]–[6]。数据集引用[7]、[8]，退化参考引用[9]，ECE背景引用[10]。初稿的数值结果、seed例外和方法排序均由本地已验收实验支持，其数据位置在写作说明中逐项列出。

[正文证据索引](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/paper/draft_v1/PAPER_WRITING_NOTES_V1.md>)，[全部已核对书目信息](<D:/courses/图像与视频处理/CLIP-Cloud-Experiment/paper/draft_v1/reference_records.json>)。

## 访问记录与人工格式检查

部分CVF页面或PDF直连返回HTTP 403，书目信息通过可检索的CVF出版方条目核对，作者arXiv及作者出版物页面提供交叉核对。ImageNet-C的OpenReview页面要求浏览器验证，采用作者标明ICLR 2019 camera-ready的arXiv版本。

TCPT的作者arXiv记录明确写有Accepted to CVPR 2026，作者列表与仓库引用一致。初稿省略TCPT、Flowers102的会议页码，若课程格式要求页码，可在最终文献排版时补齐。CoOp采用2022年IJCV正式发表信息，ImageNet-C采用2019年camera-ready题名。
