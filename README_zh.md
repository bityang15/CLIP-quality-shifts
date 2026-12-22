<div align="center">

# 图像质量变化下的 CLIP 提示学习研究

### 类别泛化、退化鲁棒性、置信度校准与经典图像增强恢复

<p>
  <a href="README.md">English</a> |
  <a href="README_zh.md"><strong>简体中文</strong></a>
</p>

<p>
  <img src="https://img.shields.io/badge/Backbone-CLIP%20ViT--B%2F16-blue?style=flat-square" alt="Backbone" />
  <img src="https://img.shields.io/badge/Datasets-DTD%20%7C%20Flowers102-teal?style=flat-square" alt="Datasets" />
  <img src="https://img.shields.io/badge/Protocol-16--shot%20Base--to--New-indigo?style=flat-square" alt="Protocol" />
  <img src="https://img.shields.io/badge/Scale-30%20Checkpoints%20%7C%20249.3k%20Paired%20Predictions-orange?style=flat-square" alt="Scale" />
  <img src="https://img.shields.io/badge/Archive-SHA256%20Verified-brightgreen?style=flat-square" alt="Verified" />
</p>

<p>
  <a href="analysis/final-results/FINAL_RESULTS.md">完整分析报告</a> |
  <a href="analysis/final-results/SUMMARY_TABLES.md">核心统计表</a> |
  <a href="paper/draft_v1/PAPER_DRAFT_V1.pdf">技术报告 (PDF)</a> |
  <a href="supplement.pdf">补充材料 (PDF)</a> |
  <a href="reports/E.md">提示学习基准 (B/E)</a> |
  <a href="docs/reproduce.md">复现与核查指南</a>
</p>

</div>

---

<p align="center">
  <img src="analysis/final-results/figures/01_framework.png" alt="完整实验框架" width="96%" />
</p>

<p align="center">
  <em><strong>图 1. 统一配对评测框架。</strong> 从同一裁图出发，在相同的冻结 CLIP ViT-B/16 与候选类别顺序下，逐图配对评测 <strong>Clean</strong>、<strong>Corrupted</strong>（Noise / Blur / Gamma / JPEG）与 <strong>Enhanced</strong>（Bilateral Filter / Unsharp Mask / CLAHE）三种图像状态。</em>
</p>

## 研究背景与主线

提示学习（Prompt Learning）能够以极少样本将 CLIP 迁移至下游任务，但在真实部署场景中，模型不仅需要干净图像上的 Base-to-New 泛化能力，还必须面对图像质量退化与置信度漂移。本仓库围绕 **DTD** 与 **Flowers102**（CLIP ViT-B/16、16-shot、随机种子 1/2/3）构建了一套**端到端可复现的实证研究框架**，依次回答三个递进问题：

1. **提示学习泛化与校准基准（实验 B 与 E）：** 对比 **Zero-shot CLIP**、**CoOp**、**DPC**、**MaPLe**、**MaPLe+TCPT**、**PromptSRC** 六类方案在 Base 收益、New 类别泛化与温度缩放校准之间的权衡。
2. **图像退化鲁棒性评测（协议 V1.0）：** 复用固定检查点，在 4 类退化（高斯噪声、高斯模糊、Gamma 变暗、JPEG 压缩）× 3 个强度等级（共 12 个条件）下联合评测准确率、相对下降（Drop）与校准误差（ECE / NLL）。
3. **经典图像增强恢复与保真度悖论（扩展 V1）：** 在 4,155 张测试图 × 6 个退化条件（24,930 条质量记录、249,300 行配对预测）上检验经典 RGB 增强算子（**Unsharp Mask**、**Bilateral Filter**、**CLAHE**）能否真正挽回语义识别与校准表现。

> [!IMPORTANT]
> **核心实证发现**
> - **类别泛化与权衡：** 提示学习将 Clean Base 准确率相对 Zero-shot CLIP 提升了 **+24.18 至 +29.67 pp**，但收益未等幅迁移到 New 类。**PromptSRC** 在两个数据集上均取得最高 Clean 调和平均 **H**（DTD **71.12%**、Flowers102 **86.51%**）与最低原始 New ECE（**5.80%** / **5.26%**）。
> - **鲁棒性排序取决于口径：** 在 12 条件退化平均上，按绝对 H 排名由 **PromptSRC** 领先（DTD **57.70%**、Flowers102 **70.62%**）；按相对自身 Clean 起点的 H 损失排名则由 **Zero-shot CLIP** 最小（**11.95 / 13.29 pp**）。而在重度 L3 噪声与模糊下，**MaPLe+TCPT** 与 **MaPLe** 在多个场景反超 PromptSRC。
> - **经典增强能否恢复首先取决于退化类型：** 在 48 个数据集 × 方法 × 退化 × 等级单元上，宏平均 H 从 Clean 的 **73.93%** 降至 Corrupted 的 **50.93%**，增强后回到 **52.66%**。**锐化（Unsharp Mask）**挽回了模糊 H 损失的 **21.05%**（**16/16** 个方法条件全部提升，+2.95 至 +9.90 pp）；**双边滤波**仅挽回噪声损失的 **0.86%**；**CLAHE** 在 Gamma 变暗上导致 **16/16** 个方法条件全部下降（−1.63 至 −2.21 pp）。
> - **保真度、语义识别与校准的背离：** 全部 12 个增强条件均提升了图像保真度（PSNR +0.20 至 +2.70 dB，SSIM +0.0035 至 +0.1718），但条件间 ΔPSNR 与 ΔH 呈负秩相关（**Spearman ρ = −0.497**；ΔSSIM 与 ΔH 为 **ρ = −0.231**）。同时，增强使宏平均 New NLL 改善（**2.1510 → 2.1000 nats/图**），而 New ECE15 反而略升（**12.39% → 12.65%**）。

---

## 实验规模总览

| 研究阶段 | 评测范围与方法 | 归档交付物 | 主入口 |
| --- | --- | --- | --- |
| **阶段 1：云端提示学习基准** | RTX 4090 D，16-shot Base-to-New（Zero-shot CLIP / CoOp / DPC / MaPLe / MaPLe+TCPT / PromptSRC，seeds 1–3） | 30 个最终检查点、94 份预测文件、Base 验证温度拟合 | [实验总报告 (E)](reports/E.md) / [方案 B 报告](reports/B.md) |
| **阶段 2：图像退化鲁棒性评测** | Clean + 4 类退化（Noise / Blur / Gamma / JPEG）× 3 强度等级（共 12 条件） | 统一 V1.0 评测套件、逐 seed 泛化与校准分析 | [V1.0 协议](course_eval/PROTOCOL_V1.md) / [技术报告 (PDF)](paper/draft_v1/PAPER_DRAFT_V1.pdf) |
| **阶段 3：经典图像增强恢复** | Noise→Bilateral、Blur→Unsharp Mask、Gamma→CLAHE（L2/L3，4,155 图 × 6 条件） | 24,930 组逐图 PSNR/SSIM、249,300 行配对预测、三阶段错误转移追踪 | [完整分析报告](analysis/final-results/FINAL_RESULTS.md) / [核心统计表](analysis/final-results/SUMMARY_TABLES.md) |

---

## 核心实验结果

### 1. Clean 类别泛化与原始校准

数值为三个种子的均值 ± 样本标准差（`ddof=1`）；准确率、调和平均 `H = 2 × Base × New / (Base + New)` 及 10 箱 `ECE` 均以 `%` 表示。

| 数据集 | 方法 | Base ↑ | New ↑ | H ↑ | New ECE ↓ | New NLL ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **DTD** | Zero-shot CLIP | 53.24 | 60.39 | 56.59 | — | — |
| **DTD** | CoOp | 81.79 ± 0.71 | 45.17 ± 3.46 | 58.15 ± 2.86 | 27.46 ± 3.91 | 2.4871 ± 0.2689 |
| **DTD** | DPC（CoOp） | 79.63 ± 1.67 | 45.17 ± 3.46 | 57.56 ± 2.32 | 27.46 ± 3.91 | 2.4871 ± 0.2689 |
| **DTD** | MaPLe | 80.02 ± 0.64 | 58.17 ± 4.30 | 67.29 ± 2.66 | 14.28 ± 3.10 | 1.5733 ± 0.1757 |
| **DTD** | MaPLe+TCPT | 80.86 ± 0.96 | 59.70 ± 5.78 | 68.56 ± 3.55 | 8.49 ± 4.28 | 1.4337 ± 0.1967 |
| **DTD** | **PromptSRC** | **82.91 ± 1.17** | **62.28 ± 2.44** | **71.12 ± 1.94** | **5.80 ± 1.29** | **1.2798 ± 0.0605** |
| **Flowers102** | Zero-shot CLIP | 71.70 | **77.45** | 74.46 | — | — |
| **Flowers102** | CoOp | **98.07 ± 0.24** | 56.57 ± 3.37 | 71.72 ± 2.76 | 17.45 ± 4.73 | 2.3026 ± 0.0661 |
| **Flowers102** | DPC（CoOp） | 97.34 ± 0.19 | 56.57 ± 3.37 | 71.52 ± 2.63 | 17.45 ± 4.73 | 2.3026 ± 0.0661 |
| **Flowers102** | MaPLe | 95.88 ± 0.54 | 72.79 ± 2.72 | 82.74 ± 1.94 | 12.14 ± 3.05 | 1.3647 ± 0.1172 |
| **Flowers102** | MaPLe+TCPT | 96.74 ± 0.63 | 74.54 ± 0.56 | 84.20 ± 0.38 | 9.93 ± 1.53 | 1.3296 ± 0.0847 |
| **Flowers102** | **PromptSRC** | 97.97 ± 0.20 | **77.45 ± 0.28** | **86.51 ± 0.21** | **5.26 ± 0.32** | **1.2191 ± 0.0439** |

---

### 2. 退化损失与经典增强恢复幅度

对两个数据集、四种评测方法（Zero-shot CLIP、MaPLe、MaPLe+TCPT、PromptSRC）与 L2/L3 两级退化等权平均。

| 退化类型 → 固定增强算子 | Clean H (%) | Corrupted H (%) | Enhanced H (%) | 退化损失 (pp) | 增强增量 ΔH (pp) | 挽回损失比例 | 正向改善单元 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Blur → Unsharp Mask** | 73.93 | 41.89 | **48.64** | 32.04 | **+6.74** | **+21.05%** | **16 / 16** |
| **Noise → Bilateral Filter** | 73.93 | 38.63 | 38.93 | 35.31 | +0.30 | +0.86% | 12 / 16 |
| **Gamma → CLAHE** | 73.93 | 72.28 | 70.41 | 1.66 | **−1.87** | **−112.60%** | **0 / 16** |
| **六条件宏平均合计** | **73.93** | **50.93** | **52.66** | **23.00** | **+1.73** | **+7.51%** | **28 / 48** |

<p align="center">
  <img src="analysis/final-results/figures/02_h_scores.png" alt="分数据集、方法和强度的 H 对照" width="96%" />
</p>

<p align="center">
  <em><strong>图 2. 分数据集、方法与退化强度的 Corrupted 与 Enhanced H 对照。</strong> 锐化在全部 16 个模糊单元上一致提升识别表现；而 CLAHE 在全部 16 个 Gamma 单元上反而拉大了与 Clean 的差距。</em>
</p>

---

### 3. 图像保真度悖论与真实样例对照

<p align="center">
  <img src="analysis/final-results/figures/03_quality_and_recognition.png" alt="图像质量变化与 H 变化的关系" width="96%" />
</p>

<p align="center">
  <em><strong>图 3. 图像保真收益（ΔPSNR / ΔSSIM）与识别收益（ΔH）的关系。</strong> 12 个条件的 PSNR 与 SSIM 全部改善，但 CLAHE 在 Gamma 上带来最大保真增幅（PSNR +2.45 至 +2.70 dB、SSIM 最高 +0.1718）的同时导致 H 全面下降（ΔPSNR 与 ΔH 的 Spearman ρ = −0.497）。</em>
</p>

<p align="center">
  <img src="analysis/final-results/figures/05_matched_images.png" alt="Clean / Corrupted / Enhanced 真实样例三列对照" width="96%" />
</p>

<p align="center">
  <em><strong>图 4. L2 强度下的真实样例三列对照</strong>（DTD <code>banded_0060.jpg</code> 与 Flowers102 <code>image_01030.jpg</code>），直观展示锐化对纹理/轮廓边缘的恢复以及 CLAHE 对局部明暗分布的改写。</em>
</p>

---

## 详细图表、文档索引与归档复现

<details>
<summary><strong>展开查看：置信度校准与温度缩放结果</strong></summary>

<br />

- **增强前后的校准指标分歧：** 在六个正式增强条件上，New NLL 从 **2.1510** 降至 **2.1000 nats/图**，但同期 New ECE15 从 **12.3941%** 升至 **12.6482%**（10 箱与 20 箱结论方向一致），说明仅看单一校准指标可能掩盖概率质量变化。
- **Base 验证温度向 New 类的迁移差异（实验 B 与 E）：** 仅用各自 Base 验证集拟合温度后，DTD 上 MaPLe、MaPLe+TCPT、CoOp 与 DPC 的 New ECE/NLL 均下降，但 Flowers102 上全部方法的 New 校准均变差。

<p align="center">
  <img src="analysis/final-results/figures/04_calibration.png" alt="New 类 ECE 和 NLL 配对变化" width="92%" />
</p>

<p align="center">
  <img src="outputs/E/figures/main_comparison/new_calibration_raw_vs_temperature.png" alt="温度缩放前后的 New 类校准" width="92%" />
</p>

</details>

<details>
<summary><strong>展开查看：完整文档与证据入口</strong></summary>

<br />

| 分类 | 入口 |
| --- | --- |
| **最终综合分析** | [完整分析报告](analysis/final-results/FINAL_RESULTS.md) \| [核心统计表（表 1–8）](analysis/final-results/SUMMARY_TABLES.md) \| [验收与证据索引](analysis/final-results/ANALYSIS_NOTES.md) |
| **技术报告与附件** | [技术报告 (PDF)](paper/draft_v1/PAPER_DRAFT_V1.pdf) \| [Markdown 正文](paper/draft_v1/PAPER_DRAFT_V1.md) \| [补充材料 (PDF)](supplement.pdf) |
| **云端基准（B 与 E）** | [实验总报告（含 CoOp / DPC）](reports/E.md) \| [方案 B 报告（MaPLe / TCPT / PromptSRC）](reports/B.md) \| [执行记录](reports/execution.md) |
| **协议与固定配置** | [退化评测协议 V1.0](course_eval/PROTOCOL_V1.md) \| [冻结增强协议 V1](analysis/extension-v1/enhancement/ENHANCEMENT_PROTOCOL_V1.md) \| [B 执行方案](docs/protocol-B.md) \| [B 固定配置](records/config_manifest.json) \| [E 固定配置](records/E_config_manifest.json) |
| **环境与复用** | [复用与复现指南](docs/reproduce.md) \| [云端环境记录](docs/environment.md) \| [pip freeze](records/pip_freeze.txt) |
| **完整性与检查点** | [仓库核查记录](records/repository_checks.json) \| [本地检查点清单（30 个）](records/checkpoints.json) |

</details>

<details>
<summary><strong>展开查看：仓库目录结构</strong></summary>

<br />

```text
CLIP-Cloud-Experiment/
├── analysis/
│   ├── final-results/          # RQ1–RQ4 最终综合报告、核心统计表与发表级图表
│   ├── formal-v1-confirmed-01/ # V1.0 退化评测汇总表与诊断图
│   └── extension-v1/           # 冻结增强协议、正式运行记录与错误转移审计
├── course_eval/                # 统一退化生成、推理、指标计算与可视化套件（V1.0）
├── paper/draft_v1/             # 技术报告（Markdown / PDF）与配套图表
├── code/                       # 正式实验工作副本（PromptSRC_expB、DPC_expE、Dassl、DePT）
├── datasets/                   # 官方划分、类别名与 SPLE 标注
├── outputs/
│   ├── B/                      # 实验 B 训练日志、配置、预测、CSV 与图
│   └── E/                      # 实验 E 训练日志、配置、预测、CSV 与图
├── reports/                    # 实验 B、实验 E 与执行记录报告
├── docs/                       # 实验协议、环境记录与复用说明
├── records/                    # 原始验收、逐样本清单、SHA256 哈希与代码补丁
├── scripts/                    # 数据准备、环境检查、分析及归档脚本
├── tools/                      # 归档完整性检查（verify_archive.py）
└── supplement.pdf              # 补充材料
```

</details>

<details>
<summary><strong>展开查看：克隆核查与本地检查点说明</strong></summary>

<br />

克隆仓库后，可仅使用 Python 标准库核查归档代码、日志、预测与结果表的 SHA256 完整性：

```bash
git clone https://github.com/bityang15/CLIP-Cloud-Experiment.git
cd CLIP-Cloud-Experiment
python tools/verify_archive.py
```

30 个最终训练检查点合计 **7,425,156,120 字节（约 6.92 GiB）**，按本地备份方式保留，其相对路径、大小与 SHA256 均记录于 [`records/checkpoints.json`](records/checkpoints.json)。放回清单所示路径后可运行完整校验：

```bash
python tools/verify_archive.py --with-checkpoints
```

完整环境重建、数据恢复（`bash scripts/prepare_data.sh`）与训练/评测入口见 [`docs/reproduce.md`](docs/reproduce.md) 与 [`course_eval/RUNNING.md`](course_eval/RUNNING.md)。

</details>

---

## 上游代码来源与许可说明

第三方代码保留各自许可证。实验 B 与 E 的工程适配差异与逐文件哈希均已完整归档于 [`records/implementation.patch`](records/implementation.patch) 与 [`records/E_implementation.patch`](records/E_implementation.patch)。

| 上游仓库 | 固定提交 |
| --- | --- |
| [PromptSRC](https://github.com/muzairkhattak/PromptSRC) | `bb95c77b634d63488f2cad81ff4a72d53bdd06d5` |
| [TCPT](https://github.com/ashshaksharifdeen/TCPT) | `729232f3be19c8b7d31b9933a55f172e96ac4ef4` |
| [DPC](https://github.com/JREion/DPC) | `01e6b599d6515c38f4d723a8ea844ac4d1abfadd` |
| [DePT](https://github.com/Koorye/DePT) | `d4ff41684bac42da30ebb6898496772dec3157f2` |
| [Dassl.pytorch](https://github.com/KaiyangZhou/Dassl.pytorch) | `c61a1b570ac6333bd50fb5ae06aea59002fb20bb` |
