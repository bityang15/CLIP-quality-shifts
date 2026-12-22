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
  <a href="paper/CLIP_Quality_Shifts_Technical_Report.pdf">技术报告 (PDF)</a> |
  <a href="analysis/final-results/FINAL_RESULTS.md">完整分析报告</a> |
  <a href="analysis/final-results/SUMMARY_TABLES.md">核心统计表</a> |
  <a href="reports/E.md">提示学习基准 (B/E)</a> |
  <a href="docs/reproduce.md">复现与核查指南</a>
</p>

</div>

---

<p align="center">
  <img src="assets/figures/framework.png" alt="同图三态配对评测框架" width="96%" />
</p>

<p align="center">
  <em><strong>图 1. 同图三态统一配对评测框架。</strong> 从同一张 224×224 裁剪测试图出发，在完全相同的冻结 CLIP ViT-B/16 与候选类别顺序下，逐图配对评测 <strong>Clean</strong>、<strong>Corrupted</strong>（高斯噪声、高斯模糊、Gamma 暗化、JPEG）与 <strong>Enhanced</strong>（双边滤波、反锐化掩模、CLAHE）三种状态。</em>
</p>

## 研究背景与主线

当 CLIP 等视觉语言模型权重已经冻结、不便重新训练时，面对噪声、模糊或暗化等图像退化，**直接在输入端串接轻量级经典图像增强算子，能否真正挽回开放词汇识别性能？**

本仓库围绕 **DTD** 与 **Flowers102**（共 4,155 张测试图、CLIP ViT-B/16、16-shot Base-to-New、随机种子 1/2/3）构建了一套**端到端可复现的实证评测框架**，包含三个递进阶段：

1. **提示学习泛化与校准基准（实验 B 与 E）：** 对比 **Zero-shot CLIP**、**CoOp**、**DPC**、**MaPLe**、**MaPLe+TCPT**、**PromptSRC** 六类方案在 Base/New 泛化与温度缩放校准上的权衡。
2. **图像退化鲁棒性评测（协议 V1.0）：** 复用固定检查点，在 4 类退化 × 3 个强度等级（共 12 个条件）下联合评测准确率、调和平均 `H`、相对降幅（Drop）及校准指标（`ECE` / `NLL`）。
3. **经典图像增强恢复与可靠性分析（扩展 V1）：** 在 **24,930 组逐图质量记录**与 **249,300 行配对预测**上追踪 Clean → Corrupted → Enhanced 三态变化，检验像素保真度（**PSNR / SSIM**）、语义识别（**H**）与置信度校准（**ECE / NLL**）是否同步改善。

> [!IMPORTANT]
> **核心实证发现**
> - **已见类收益未等幅迁移至新类：** 提示学习将 Clean Base 准确率相对 Zero-shot CLIP 提升了 **+24.18 至 +29.67 pp**，但 MaPLe 与 MaPLe+TCPT 的 Clean New 均低于零样本。**PromptSRC** 在两数据集上均取得最高 Clean 调和平均 **H**（DTD **71.12%**、Flowers102 **86.51%**）。
> - **鲁棒性排序取决于评价口径：** 在 12 条件退化平均上，按绝对 H 排名由 **PromptSRC** 领先（DTD **57.70%**、Flowers102 **70.62%**）；按相对自身 Clean 基线的 H 降幅排名则由 **Zero-shot CLIP** 最抗跌（**11.95 / 13.29 pp**）。而在重度 L3 噪声与模糊下，**MaPLe+TCPT** 与 **MaPLe** 在多个场景反超 PromptSRC。
> - **经典增强能否恢复高度依赖退化类型：** 在 48 个单元的宏平均上，H 从 Clean 的 **73.93%** 跌至 Corrupted 的 **50.93%**，增强后回升至 **52.66%**（仅挽回总损失的 **7.51%**）。其中**反锐化掩模**挽回了模糊 H 损失的 **21.05%**（**16/16** 单元全部提升，均值 +6.74 pp）；**双边滤波**仅挽回噪声损失的 **0.86%**（+0.30 pp）；**CLAHE** 在暗化图像上导致 **16/16** 单元全部下降（−1.87 pp）。
> - **保真度、识别率与校准三者背离：** 全部 12 个增强条件均提升了 PSNR 与 SSIM，但条件间 ΔPSNR 与 ΔH 呈负秩相关（**Spearman ρ = −0.497**；ΔSSIM 与 ΔH 为 **ρ = −0.231**）。同时，增强使 New 类 NLL 改善（**−0.0509 nats/图**），而 15 分箱 ECE 反而上升（**+0.25 pp**）。

---

## 快速体验（零第三方依赖）

克隆仓库后，仅需 Python 标准库即可直接复现典型案例与核心汇总表：

```bash
git clone https://github.com/bityang15/CLIP-quality-shifts.git
cd CLIP-quality-shifts

python demo.py --case gamma     # 查看 CLAHE 反例：PSNR +4.85 dB，但 blotchy 被误判为 marbled
python demo.py --case blur      # 查看反锐化恢复案例：marigold（错）被拉回 wallflower（对）
python recompute_results.py     # 从 data/ 冻结 CSV 一键复算全部核心汇总表
```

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

### 2. 图像退化鲁棒性（四类三级 12 条件）

<p align="center">
  <img src="assets/figures/degradation_heatmap.png" alt="四类三级退化下的 H 热力图" width="96%" />
</p>

<p align="center">
  <em><strong>图 2. 四类退化 × 三级强度（L1–L3）下的调和平均 H（%）热力图。</strong> 黑框标出各数据集与退化组合在重度 L3 下的最高值，可见极端退化场景下并不存在处处领先的单一模型。</em>
</p>

---

### 3. 经典图像增强恢复与保真度悖论

对两个数据集、四种评测方法（Zero-shot CLIP、MaPLe、MaPLe+TCPT、PromptSRC）与 L2/L3 两级退化等权平均。

| 退化类型 → 固定增强算子 | Clean H (%) | Corrupted H (%) | Enhanced H (%) | 退化损失 (pp) | 增强增量 ΔH (pp) | 挽回损失比例 | 正向改善单元 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Blur → Unsharp Mask** | 73.93 | 41.89 | **48.64** | 32.04 | **+6.74** | **+21.05%** | **16 / 16** |
| **Noise → Bilateral Filter** | 73.93 | 38.63 | 38.93 | 35.31 | +0.30 | +0.86% | 12 / 16 |
| **Gamma → CLAHE** | 73.93 | 72.28 | 70.41 | 1.66 | **−1.87** | **−112.60%** | **0 / 16** |
| **六条件宏平均合计** | **73.93** | **50.93** | **52.66** | **23.00** | **+1.73** | **+7.51%** | **28 / 48** |

<p align="center">
  <img src="assets/figures/enhancement_by_corruption.png" alt="按退化类型汇总的平均 ΔH" width="42%" />
  &nbsp;&nbsp;
  <img src="assets/figures/fidelity_vs_recognition.png" alt="图像保真度与识别收益散点图" width="53%" />
</p>

<p align="center">
  <em><strong>图 3. 左：</strong>三类退化对应的平均 ΔH。<strong>右：</strong>像素保真增幅（ΔPSNR / ΔSSIM）与识别增幅（ΔH）的关系。Gamma + CLAHE 在全部 4 个条件上带来最高保真提升（PSNR +2.45 至 +2.70 dB），但识别表现全部下降（ΔPSNR 与 ΔH 的 Spearman ρ = −0.497）。</em>
</p>

#### 真实配对案例对比

<table>
  <thead>
    <tr>
      <th align="left">案例</th>
      <th align="center">Clean（干净）</th>
      <th align="center">Corrupted（退化）</th>
      <th align="center">Enhanced（增强）</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>正向恢复案例</strong><br/>Flowers102 / 模糊 L2<br/>PromptSRC（种子 2）<br/><code>PSNR +1.96 dB</code></td>
      <td align="center"><img src="assets/figures/flowers_clean.png" width="135" /><br/><code>wallflower</code> (90.3%) ✅</td>
      <td align="center"><img src="assets/figures/flowers_corrupted.png" width="135" /><br/><code>marigold</code> (30.5%) ❌</td>
      <td align="center"><img src="assets/figures/flowers_enhanced.png" width="135" /><br/><code>wallflower</code> (67.5%) ✅</td>
    </tr>
    <tr>
      <td><strong>典型反例</strong><br/>DTD / 暗化 L3<br/>MaPLe（种子 1）<br/><code>PSNR +4.85 dB</code></td>
      <td align="center"><img src="assets/figures/case_gamma_clean.png" width="135" /><br/><code>blotchy</code> (29.8%) ✅</td>
      <td align="center"><img src="assets/figures/case_gamma_corrupted.png" width="135" /><br/><code>blotchy</code> (30.4%) ✅</td>
      <td align="center"><img src="assets/figures/case_gamma_enhanced.png" width="135" /><br/><code>marbled</code> (44.0%) ❌</td>
    </tr>
  </tbody>
</table>

---

### 4. 逐样本预测转移与置信度校准分歧

<p align="center">
  <img src="assets/figures/transitions_and_calibration.png" alt="逐样本标签转移与校准分歧" width="96%" />
</p>

<p align="center">
  <em><strong>图 4. 134,280 行 New 类配对预测的标签转移与校准变化。</strong> 退化导致 42.73% 的 New 预测改变了 Top-1 类别（含 20,456 条“错→换错类”的隐性漂移）；增强后 New 类 NLL 改善（−0.0509 nats/图），而 15 分箱 ECE 上升（+0.25 pp）。</em>
</p>

---

## 详细图表、文档索引与归档复现

<details>
<summary><strong>展开查看：分方法误差棒图与温度缩放结果</strong></summary>

<br />

- **分方法 H 恢复细节：** 展示全部 48 个单元在 Corrupted 与 Enhanced 状态下的绝对 H 及三 seed 样本标准差。
- **Base 验证温度向 New 类的迁移差异（实验 B 与 E）：** 仅用各自 Base 验证集拟合温度后，DTD 上 MaPLe、MaPLe+TCPT、CoOp 与 DPC 的 New ECE/NLL 均下降，但 Flowers102 上全部方法的 New 校准均变差。

<p align="center">
  <img src="analysis/final-results/figures/02_h_scores.png" alt="分数据集、方法和强度的 H 对照" width="92%" />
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
| **技术报告** | [技术报告 (PDF)](paper/CLIP_Quality_Shifts_Technical_Report.pdf) \| [LaTeX 源码](paper/tex/main.tex) |
| **最终综合分析** | [完整分析报告](analysis/final-results/FINAL_RESULTS.md) \| [核心统计表（表 1–8）](analysis/final-results/SUMMARY_TABLES.md) \| [验收与证据索引](analysis/final-results/ANALYSIS_NOTES.md) |
| **提示学习基准（B 与 E）** | [实验总报告（含 CoOp / DPC）](reports/E.md) \| [方案 B 报告（MaPLe / TCPT / PromptSRC）](reports/B.md) \| [执行记录](reports/execution.md) |
| **协议与固定配置** | [退化评测协议 V1.0](course_eval/PROTOCOL_V1.md) \| [冻结增强协议 V1](analysis/extension-v1/enhancement/ENHANCEMENT_PROTOCOL_V1.md) \| [B 执行方案](docs/protocol-B.md) \| [B 固定配置](records/config_manifest.json) \| [E 固定配置](records/E_config_manifest.json) |
| **环境与核查** | [复用与复现指南](docs/reproduce.md) \| [云端环境记录](docs/environment.md) \| [pip freeze](records/pip_freeze.txt) \| [仓库核查记录](records/repository_checks.json) \| [本地检查点清单（30 个）](records/checkpoints.json) |

</details>

<details>
<summary><strong>展开查看：仓库目录结构</strong></summary>

<br />

```text
CLIP-quality-shifts/
├── demo.py                     # 零依赖命令行演示（Blur 恢复案例 / Gamma CLAHE 反例）
├── recompute_results.py        # 零依赖一键复算 data/ 全部核心汇总表
├── data/                       # 冻结核心统计 CSV 与案例记录
├── assets/figures/             # 首页框架图、退化热力图与真实案例对比图
├── paper/
│   ├── CLIP_Quality_Shifts_Technical_Report.pdf
│   └── tex/                    # 已清理的 LaTeX 源码与矢量图表
├── analysis/
│   ├── final-results/          # RQ1–RQ4 最终综合报告、核心统计表与图表
│   ├── formal-v1-confirmed-01/ # V1.0 退化评测汇总表与诊断图
│   └── extension-v1/           # 冻结增强协议、正式运行记录与错误转移审计
├── course_eval/                # 统一退化生成、推理、指标计算与可视化套件（V1.0）
├── code/                       # 正式实验工作副本（PromptSRC_expB、DPC_expE、Dassl、DePT）
├── datasets/                   # 官方划分、类别名与 SPLE 标注
├── outputs/                    # 实验 B 与 E 训练日志、配置、预测、CSV 与图
├── reports/                    # 实验 B、实验 E 与执行记录报告
├── docs/                       # 实验协议、环境记录与复用说明
├── records/                    # 原始验收、逐样本清单、SHA256 哈希与代码补丁
├── scripts/                    # 数据准备、环境检查、分析及归档脚本
└── tools/                      # 归档完整性检查（verify_archive.py）
```

</details>

<details>
<summary><strong>展开查看：归档完整性核查与本地检查点说明</strong></summary>

<br />

仅使用 Python 标准库即可核查归档代码、日志、预测与结果表的 SHA256 完整性：

```bash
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
