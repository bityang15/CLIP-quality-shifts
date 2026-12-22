# 本地数据与检查点可用性

核查日期为 2026-11-23。范围包括 `CLIP-Cloud-Experiment`、同一工作区内的论文交付包及常用本地权重缓存。预测和标注核查覆盖正式运行 `formal-v1-confirmed-01` 的 Base/New 测试集。

| 核查项 | 本地情况 |
| --- | --- |
| 完整原始测试图像 | 缺失。按正式测试清单逐项检查文件是否存在，DTD 为 **0 / 1,692**，Flowers102 为 **0 / 2,463**。 |
| 完整 224×224 无损 Clean 裁图 | 缺失。确认了 **4 / 4,155** 张 Clean 裁图，每个数据集各 2 张 Base 图。还缺 DTD 1,690 张、Flowers102 2,461 张，包含全部 New 样本。 |
| 正式方法所需的全部权重 | 缺失。18 份提示学习检查点均在本地，共享的 OpenAI CLIP ViT-B/16 预训练权重缺失。正式加载流程中，四种方法都需要这份共享权重。 |
| 正式 Clean/Corrupted 预测 | 完整。48 份 Clean 和 576 份 Corrupted NPZ 均可读取、可通过唯一 `image_id` 和标签与正式清单一一对齐。 |

## 原图和裁图缺口

- DTD 期望路径是 `datasets/dtd/images/<类别>/<文件>.jpg`。本地保留划分 JSON，未找到原图目录或 `dtd-r1.0.1.tar.gz`。
- Flowers102 期望路径是 `datasets/oxford_flowers/jpg/image_XXXXX.jpg`。本地保留划分 JSON 与 `cat_to_name.json`，未找到原图目录或 `102flowers.tgz`。
- 检查了工作区中相关交付归档的成员名。正式备份没有图像或权重成员，课程交付包有少量图像网格，论文交付包有少量 224×224 样例。

本轮读取了下表 4 张 V4 PNG，确认均为 RGB、224×224，且逐张像素 SHA-256 与对应正式 Clean metadata 中的记录一致。现有正式分析的 `assets/` 保留每个数据集的首张 Base 图及其 12 种退化输入。`env/grid-preview/` 和 `outputs/course_robustness_v1/visual-grids-20261116-final/` 也保留四张样例网格。测试清单和像素哈希记录提供样本身份和校验依据。 [样本清单](../../../records/manifests/) · [正式分析图像来源](../../formal-v1-confirmed-01/assets/provenance.json) · [V4 图像来源](../../../../CLIP_LaTeX_论文修订V4/records/IMAGE_PROVENANCE.json) · [历史数据准备脚本](../../../scripts/prepare_data.sh)

| `image_id` | 本地 Clean 裁图 |
| --- | --- |
| `dtd/images/banded/banded_0060.jpg` | [DTD 1](../../../../CLIP_LaTeX_论文修订V4/assets/dtd_sample1_clean_L0.png) |
| `dtd/images/blotchy/blotchy_0132.jpg` | [DTD 2](../../../../CLIP_LaTeX_论文修订V4/assets/dtd_sample2_clean_L0.png) |
| `oxford_flowers/jpg/image_01030.jpg` | [Flowers102 1](../../../../CLIP_LaTeX_论文修订V4/assets/oxford_flowers_sample1_clean_L0.png) |
| `oxford_flowers/jpg/image_01443.jpg` | [Flowers102 2](../../../../CLIP_LaTeX_论文修订V4/assets/oxford_flowers_sample2_clean_L0.png) |

## 检查点路径

下列路径均相对 `CLIP-Cloud-Experiment/`。18 份文件大小与检查点台账一致，ZIP 目录均包含 PyTorch 权重与序列化元数据成员。台账的路径和登记哈希与对应的正式 Base/New Clean metadata 一致。本轮检查了文件和容器目录，未反序列化模型或重新计算检查点哈希。 [检查点台账](../../../records/checkpoints.json)

```text
outputs/B/dtd/maple/seed1/attempt01/MultiModalPromptLearner/model.pth.tar-5
outputs/B/dtd/maple/seed2/attempt01/MultiModalPromptLearner/model.pth.tar-5
outputs/B/dtd/maple/seed3/attempt01/MultiModalPromptLearner/model.pth.tar-5
outputs/B/dtd/tcpt/seed1/attempt01/MultiModalPromptLearner/model.pth.tar-5
outputs/B/dtd/tcpt/seed2/attempt01/MultiModalPromptLearner/model.pth.tar-5
outputs/B/dtd/tcpt/seed3/attempt01/MultiModalPromptLearner/model.pth.tar-5
outputs/B/dtd/promptsrc/seed1/attempt01/VLPromptLearner/model.pth.tar-20
outputs/B/dtd/promptsrc/seed2/attempt01/VLPromptLearner/model.pth.tar-20
outputs/B/dtd/promptsrc/seed3/attempt01/VLPromptLearner/model.pth.tar-20
outputs/B/oxford_flowers/maple/seed1/attempt01/MultiModalPromptLearner/model.pth.tar-5
outputs/B/oxford_flowers/maple/seed2/attempt01/MultiModalPromptLearner/model.pth.tar-5
outputs/B/oxford_flowers/maple/seed3/attempt01/MultiModalPromptLearner/model.pth.tar-5
outputs/B/oxford_flowers/tcpt/seed1/attempt01/MultiModalPromptLearner/model.pth.tar-5
outputs/B/oxford_flowers/tcpt/seed2/attempt01/MultiModalPromptLearner/model.pth.tar-5
outputs/B/oxford_flowers/tcpt/seed3/attempt01/MultiModalPromptLearner/model.pth.tar-5
outputs/B/oxford_flowers/promptsrc/seed1/attempt01/VLPromptLearner/model.pth.tar-20
outputs/B/oxford_flowers/promptsrc/seed2/attempt01/VLPromptLearner/model.pth.tar-20
outputs/B/oxford_flowers/promptsrc/seed3/attempt01/VLPromptLearner/model.pth.tar-20
```

缺失的共享权重应位于 `weights/ViT-B-16.pt`。历史来源路径为 `/root/autodl-tmp/clip-exp/weights/ViT-B-16.pt`，登记 SHA-256 为 `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`。常用的 CLIP 和 Torch 权重缓存也未发现该权重。`env/test-tmp/pytest-of-30116/pytest-0/test_actual_historical_exporte0/weights/ViT-B-16.pt` 是 21 字节的测试占位文件。 [共享权重记录](../../../records/weight_sha256.txt) · [正式加载流程](../../../course_eval/inference.py)

## 后续增强实验所需条件

| 环境 | 可做的工作与所需资产 |
| --- | --- |
| 本地 CPU | 现有 4 张 Base 裁图可用于验证裁剪后增强的像素处理。全量像素处理需要恢复原图，或在增强确定位于裁剪之后时取得完整的无损裁图。若要在 CPU 上重新生成增强后的预测，还需共享权重与适配 CPU 的推理入口，结果应按该精度重新验收。 |
| 本地 GPU | 要沿用正式 CUDA/FP16 推理入口，需要同时恢复完整图像输入、共享权重和兼容 CUDA 环境。本地现有 `env/course-v1` 的 PyTorch 为 `2.4.1+cpu`，本轮未验证可用的 CUDA GPU。 |
| 恢复历史云端环境 | 若本地无法取得所需图像、共享权重或兼容 GPU，可在后续阶段恢复原实验环境及数据挂载。正式报告记录了历史环境中的推理和输入验收，本轮未访问该环境。 |

正式入口要求 CUDA 以执行历史 FP16 一致性检查。增强若发生在 Resize/CenterCrop 之前，需要原始图像。增强若发生在其后，带 `image_id`、可验证像素的一套完整无损裁图即可作为输入。 [正式运行说明](../../../course_eval/RUNNING.md) · [历史完成报告](../../../execution/formal-v1-confirmed-01/audit/FORMAL_COMPLETION_REPORT.md)
