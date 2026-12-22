# V1.0 Clean 一致性核查与预检报告

日期为 2026 年 11 月 16 日，时区为 Asia/Shanghai。验收使用冻结 CLIP ViT-B/16、历史方案 B 检查点和原始 DTD、Flowers102 测试图像。正式运行状态为 `awaiting_user_confirmation`。

## 验收结果

| 项目 | 结果 |
| --- | --- |
| 云端 CPU 单元测试 | 168 passed，1 条第三方弃用警告，0 skipped |
| Windows CPU 单元测试 | 167 passed，1 skipped。符号链接权限测试已在云端通过 |
| 完整 Clean | 48 份导出，49,860 个图像前向，全部通过 |
| 历史保存结果复算 | 40 份唯一 Base/New 导出全部通过 |
| 有限退化 pilot | seed 1，两数据集、四方法、Base/New、四退化、三级，每条件 8 张 |
| Pilot 保存量 | 16 份首 batch Clean 和 192 份退化导出，共 3,136 个图像前向 |
| 模型间输入一致性 | 3,136 条记录，784 个唯一输入，像素和张量哈希全部一致 |
| 本地回传核查 | 256 份预测文件和 4 张网格的 SHA256 全部通过 |
| 原实验完整性 | 云端 1,846 个原输出与源文件，变更数为 0。Windows 归档核查覆盖 2,104 个文件及全部检查点 |

CPU 验收覆盖 Clean 逐元素相等、十二个退化条件的尺寸/类型/RGB 通道、重复生成和跨方法跨 seed 一致性、Noise 共用标准正态场、全局随机状态、Blur 空间维度、Gamma/JPEG 精确定义、原始导出器、保存 logits 复算、样本标准差、输出防覆盖、失败 Clean 中止和正式入口的 CPU 模拟回归。

Windows 沙箱的默认临时路径触发过路径长度限制，采用仓库 `env/test-tmp` 作为 TEMP/TMP 后复测通过。相关设置已写入运行说明。开发过程的早期测试目录保留，验收采用本文链接的 `accepted` 与 `final` 目录。

[Windows CPU 日志](../outputs/course_robustness_v1/cpu-local-20261116-accepted/cpu_tests.log) · [云端 CPU 日志](../outputs/course_robustness_v1/gpu-pilot-20261116-final/cpu_tests.log) · [历史结果复算](../outputs/course_robustness_v1/archive-audit-20261116-01/archive_audit.json) · [回传核查](../outputs/course_robustness_v1/delivery-20261116/local_delivery_checks.json)

## Clean 数值比较

每个 dataset × method × seed × Base/New 组合均对齐完整的 image_id、标签、类别顺序和检查点。比较基于本次导出和历史保存的 raw FP32 logits，指标均按历史 float64 算法复算。

| 检查项 | 全部 48 份导出的最差值 | 固定阈值 |
| --- | --- | --- |
| Logits 最大绝对误差 | 0.0 | ≤ 1e-5，rtol 为 0 |
| Top-1 一致性最低值 | 100.0% | 100% |
| Accuracy 最大绝对差 | 0.0 个百分点 | ≤ 1e-10 |
| ECE 10 bins 最大绝对差 | 0.0 个百分点 | ≤ 1e-8 |
| ECE 15 bins 最大绝对差 | 0.0 个百分点 | ≤ 1e-8 |
| ECE 20 bins 最大绝对差 | 0.0 个百分点 | ≤ 1e-8 |
| NLL 最大绝对差 | 0.0 | ≤ 1e-10 |

阈值在首次 GPU 前向前写入 V1.0 协议，并沿用至最终验收。每个组合的当前值、历史值、差值、候选组和预测路径均保存在完整 JSON 中。

[逐组合 Clean 核查](../outputs/course_robustness_v1/clean-full-20261116-final/clean_check.json) · [云端命令和退出码](../outputs/course_robustness_v1/delivery-20261116/release_commands.json)

### Clean 汇总

准确率与 H 为三个 seed 的均值 ± 样本标准差，单位为百分数。

| 数据集 | 方法 | Base | New | H |
| --- | --- | --- | --- | --- |
| dtd | Zero-shot CLIP | 53.24 ± 0.00 | 60.39 ± 0.00 | 56.59 ± 0.00 |
| dtd | MaPLe | 80.02 ± 0.64 | 58.17 ± 4.30 | 67.29 ± 2.66 |
| dtd | MaPLe+TCPT | 80.86 ± 0.96 | 59.70 ± 5.78 | 68.56 ± 3.55 |
| dtd | PromptSRC | 82.91 ± 1.17 | 62.28 ± 2.44 | 71.12 ± 1.94 |
| oxford_flowers | Zero-shot CLIP | 71.70 ± 0.00 | 77.45 ± 0.00 | 74.46 ± 0.00 |
| oxford_flowers | MaPLe | 95.88 ± 0.54 | 72.79 ± 2.72 | 82.74 ± 1.94 |
| oxford_flowers | MaPLe+TCPT | 96.74 ± 0.63 | 74.54 ± 0.56 | 84.20 ± 0.38 |
| oxford_flowers | PromptSRC | 97.97 ± 0.20 | 77.45 ± 0.28 | 86.51 ± 0.21 |

Windows 与云端直接从保存 logits 复算的全部逐 seed 指标最大绝对差为 `8.88e-15`。历史原始 online 与独立复算的最大 ECE 差为 `2.265e-14` 个百分点，最大 NLL 差为 `4.441e-16`。

[本地独立复算指标](../outputs/course_robustness_v1/clean-recompute-local-20261116/metrics.json) · [云端独立复算指标](../outputs/course_robustness_v1/clean-metrics-20261116-final/metrics.json)

## GPU 时间、显存与完整实验预算

实测设备为 RTX 4090 D 24 GiB，驱动为 595.71.05。CPU 配额为 18 核，内存配额为 60 GiB。评测使用 8 个数学库线程、0 个 DataLoader worker。历史测试 batch size 为 100，有限退化 batch 为 8。

| 方法 | 模型初始化均值 | 每张退化图像的加载与前向均值 | 推理 allocated 峰值 | 初始化 allocated 峰值 |
| --- | --- | --- | --- | --- |
| Zero-shot CLIP | 2.05 s | 9.22 ms | 0.880 GiB | 0.405 GiB |
| MaPLe | 1.96 s | 10.06 ms | 0.807 GiB | 0.528 GiB |
| MaPLe+TCPT | 1.96 s | 10.01 ms | 0.807 GiB | 0.528 GiB |
| PromptSRC | 6.60 s | 10.06 ms | 0.970 GiB | 0.824 GiB |

最终 pilot 总墙钟时间为 170.51 s，包含 CPU 验收与模型恢复。48 份完整 Clean 总墙钟时间为 739.60 s，约 12.33 分钟。推理 allocated 峰值为 0.970 GiB，reserved 峰值为 1.527 GiB。显存值由 Torch 统计，设备上下文的额外占用体现在整卡使用量中。

`evaluation_seconds` 包含数据加载、空间处理、退化、归一化、传输、前向和 GPU 同步。`export_wall_seconds` 另外覆盖来源哈希检查、指标、NPZ 保存和预测哈希。初始化单独计时。

| 完整方案资源项 | 规划值 |
| --- | --- |
| 条件与预测文件 | Clean + 12 个退化条件，624 份 Base/New 导出 |
| 全方案图像条件前向 | 648,180，其中 Clean 49,860，新增退化 598,320 |
| 全方案时间外推 | 1.93 小时，包含初始化及导出 |
| 复用已验收 Clean 后的新增时间外推 | 1.77 小时 |
| 2 倍余量规划 | 3.85 小时，实际排期取 4 小时 |
| 显存规划 | 4 GiB 评测进程预算，本次验收使用 24 GiB 4090 D |
| 新增结果磁盘规划 | 预留 1 GiB。原始数值数组约 103.37 MiB，逐图审计记录按 600 字节估计约 370.89 MiB |

外推按每张图像的加载与前向耗时计算，固定检查点哈希开销按每份导出计算。小样本 batch、文件缓存和磁盘负载会影响实际耗时，排期采用 2 倍余量。完整方案通过独立 `run` 命令在用户确认后执行。

[实测资源记录](../outputs/course_robustness_v1/gpu-pilot-20261116-final/resource_measurements.json) · [预算计算](../outputs/course_robustness_v1/gpu-pilot-20261116-final/resource_budget.json) · [GPU 与配额记录](../outputs/course_robustness_v1/delivery-20261116/release_runtime.json)

## 依赖、源码与实现选择

云端使用 Python 3.10.22、torch 2.4.1+cu121、torchvision 0.19.1+cu121、CUDA runtime 12.1、cuDNN 9.1.0、NumPy 1.26.4、SciPy 1.13.1、Pillow 10.4.0、libjpeg 6.2 和 libjpeg-turbo 3.0.3。Windows CPU 使用 Python 3.10.20 和相同主要数值包版本，Pillow 报告的 libjpeg ABI 为 8.0。

课程模块的本地与云端字节哈希完全一致。归档 Dassl 的 115 个文件在 Windows 使用 CRLF、云端使用 LF，逐个移除 CRLF 后的 SHA256 与云端完全一致。原始字节哈希及换行核查逐文件保存。正式命令指向已绑定云端原始字节哈希的通过目录。

本次固定的实现选择为 float64 退化计算、rint ties-to-even 量化、上述 Clean 容差、顺序 batch 100 与 worker 0。具体参数、处理顺序、随机身份与全部字段见 V1.0 协议。

[云端依赖快照](../outputs/course_robustness_v1/delivery-20261116/release_installed_packages.txt) · [Windows 依赖快照](../outputs/course_robustness_v1/cpu-local-20261116-accepted/installed_packages.txt) · [源码与换行核查](../outputs/course_robustness_v1/delivery-20261116/local_delivery_checks.json) · [协议](PROTOCOL_V1.md)

## 退化网格

四张网格均来自历史 seed 1 Base 测试清单，每个数据集取两个类别。原图逐一通过历史 SHA256，网格在 uint8 退化完成、ToTensor 之前生成。已检查四张图的标签、布局、颜色和三级变化。

![DTD banded 退化网格](../outputs/course_robustness_v1/visual-grids-20261116-final/dtd_sample1.png)

[DTD blotchy](../outputs/course_robustness_v1/visual-grids-20261116-final/dtd_sample2.png) · [Flowers102 wallflower](../outputs/course_robustness_v1/visual-grids-20261116-final/oxford_flowers_sample1.png) · [Flowers102 petunia](../outputs/course_robustness_v1/visual-grids-20261116-final/oxford_flowers_sample2.png) · [来源与哈希](../outputs/course_robustness_v1/visual-grids-20261116-final/grids.json)

## 正式运行

完整 Clean 报告、检查点、模型代码和软件快照已完成核查。正式运行入口及复算命令见运行说明。当前阶段等待用户确认正式退化评测。

[运行命令](RUNNING.md) · [云端原输出完整性](../outputs/course_robustness_v1/delivery-20261116/release_historical_integrity.json) · [本地原归档完整性](../outputs/course_robustness_v1/delivery-20261116/historical_archive_after.json)
