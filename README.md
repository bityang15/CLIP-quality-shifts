<div align="center">

# CLIP Prompt Learning Under Image Quality Shifts

### Generalization, Degradation Robustness, Confidence Calibration, and Classical Enhancement Recovery

<p>
  <a href="README.md"><strong>English</strong></a> |
  <a href="README_zh.md">简体中文</a>
</p>

<p>
  <img src="https://img.shields.io/badge/Backbone-CLIP%20ViT--B%2F16-blue?style=flat-square" alt="Backbone" />
  <img src="https://img.shields.io/badge/Datasets-DTD%20%7C%20Flowers102-teal?style=flat-square" alt="Datasets" />
  <img src="https://img.shields.io/badge/Protocol-16--shot%20Base--to--New-indigo?style=flat-square" alt="Protocol" />
  <img src="https://img.shields.io/badge/Scale-30%20Checkpoints%20%7C%20249.3k%20Paired%20Predictions-orange?style=flat-square" alt="Scale" />
  <img src="https://img.shields.io/badge/Archive-SHA256%20Verified-brightgreen?style=flat-square" alt="Verified" />
</p>

<p>
  <a href="analysis/final-results/FINAL_RESULTS.md">Full Analysis Report</a> |
  <a href="analysis/final-results/SUMMARY_TABLES.md">Summary Tables</a> |
  <a href="paper/draft_v1/PAPER_DRAFT_V1.pdf">Technical Report (PDF)</a> |
  <a href="supplement.pdf">Supplementary (PDF)</a> |
  <a href="reports/E.md">Prompt Benchmark (Exp B/E)</a> |
  <a href="docs/reproduce.md">Reproducibility Guide</a>
</p>

</div>

---

<p align="center">
  <img src="analysis/final-results/figures/01_framework.png" alt="Unified Experimental Framework" width="96%" />
</p>

<p align="center">
  <em><strong>Figure 1. Unified paired evaluation framework.</strong> Starting from identical cropped test images, each sample is evaluated across <strong>Clean</strong>, <strong>Corrupted</strong> (Noise, Blur, Gamma, JPEG), and <strong>Enhanced</strong> (Bilateral Filter, Unsharp Mask, CLAHE) states under the same frozen CLIP ViT-B/16 backbone and candidate class ordering.</em>
</p>

## Overview

Prompt learning adapts vision-language models like CLIP to downstream tasks with minimal labeled data, yet its real-world reliability depends on more than clean Base-to-New accuracy. This repository presents a **unified, reproducible empirical study** on **DTD** and **Flowers102** (CLIP ViT-B/16, 16-shot, seeds 1/2/3) examining three progressive questions:

1. **Prompt Learning Generalization & Calibration (Benchmark B & E):** How do representative prompt-learning and calibration methods (**Zero-shot CLIP**, **CoOp**, **DPC**, **MaPLe**, **MaPLe+TCPT**, **PromptSRC**) trade off Base accuracy, New-class generalization, and post-hoc temperature calibration?
2. **Image Degradation Robustness (Protocol V1.0):** How do these fixed checkpoints behave under 12 image degradation conditions (Gaussian Noise, Gaussian Blur, Gamma Darkening, and JPEG Compression across severities L1–L3)?
3. **Classical Image Enhancement Recovery (Extension V1):** Can standard RGB enhancement operators (**Unsharp Mask**, **Bilateral Filter**, **CLAHE**) recover degraded CLIP recognition and calibration — and do pixel-level fidelity gains (**PSNR / SSIM**) align with semantic recognition (**H**) and confidence calibration (**ECE / NLL**)?

> [!IMPORTANT]
> **Key Empirical Takeaways**
> - **Generalization vs. Transfer:** Prompt learning raises Clean Base accuracy by **+24.18 to +29.67 pp** over Zero-shot CLIP, but gains do not transfer equally to New classes. **PromptSRC** achieves the highest Clean harmonic mean (**71.12%** on DTD, **86.51%** on Flowers102) and the lowest raw New ECE (**5.80%** / **5.26%**).
> - **Metric-Dependent Robustness:** Under 12 degradation conditions, **PromptSRC** leads in absolute average H (**57.70%** / **70.62%**), while **Zero-shot CLIP** exhibits the smallest relative H drop (**11.95 / 13.29 pp**). Under severe L3 noise and blur, **MaPLe+TCPT** and **MaPLe** surpass PromptSRC in multiple regimes.
> - **Enhancement Recovery Depends on Degradation Type:** Across 48 dataset × method × degradation × severity cells, macro-average H drops from **73.93%** (Clean) to **50.93%** (Corrupted) and recovers to **52.66%** (Enhanced). **Unsharp Mask** recovers **21.05%** of Blur H loss (improving **16/16** method-conditions, +2.95 to +9.90 pp); **Bilateral Filter** recovers only **0.86%** of Noise loss; **CLAHE** *reduces* Gamma H across all **16/16** method-conditions (−1.63 to −2.21 pp).
> - **The Fidelity–Recognition–Calibration Paradox:** Every enhancement condition improves PSNR (+0.20 to +2.70 dB) and SSIM (+0.0035 to +0.1718), yet ΔPSNR and ΔH are negatively rank-correlated (**Spearman ρ = −0.497**; ΔSSIM vs. ΔH **ρ = −0.231**). Meanwhile, macro New NLL improves (**2.1510 → 2.1000 nats**) while New ECE15 slightly worsens (**12.39% → 12.65%**).

---

## Experimental Scale

| Stage | Scope & Methods | Verified Artifacts | Primary Entry |
| --- | --- | --- | --- |
| **Stage 1: Cloud Prompt Learning** | 16-shot Base-to-New on RTX 4090 D (CoOp, DPC, MaPLe, MaPLe+TCPT, PromptSRC, Zero-shot CLIP; seeds 1–3) | 30 final checkpoints, 94 prediction files, temperature scaling | [Exp E Summary](reports/E.md) / [Exp B Report](reports/B.md) |
| **Stage 2: Degradation Evaluation** | Clean + 4 corruptions (Noise, Blur, Gamma, JPEG) × 3 severities (12 conditions) | Unified V1.0 protocol, seed-paired accuracy & calibration analysis | [Protocol V1.0](course_eval/PROTOCOL_V1.md) / [Technical Report (PDF)](paper/draft_v1/PAPER_DRAFT_V1.pdf) |
| **Stage 3: Enhancement Recovery** | Noise→Bilateral, Blur→Unsharp Mask, Gamma→CLAHE on L2/L3 (4,155 test images × 6 conditions) | 24,930 image-quality records, 249,300 paired predictions, 3-stage error tracking | [Final Results](analysis/final-results/FINAL_RESULTS.md) / [Summary Tables](analysis/final-results/SUMMARY_TABLES.md) |

---

## Core Results

### 1. Clean Base-to-New Generalization & Raw Calibration

Mean ± sample standard deviation across 3 seeds (`ddof=1`). Accuracy, harmonic mean `H = 2 × Base × New / (Base + New)`, and 10-bin `ECE` are in `%`.

| Dataset | Method | Base ↑ | New ↑ | H ↑ | New ECE ↓ | New NLL ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **DTD** | Zero-shot CLIP | 53.24 | 60.39 | 56.59 | — | — |
| **DTD** | CoOp | 81.79 ± 0.71 | 45.17 ± 3.46 | 58.15 ± 2.86 | 27.46 ± 3.91 | 2.4871 ± 0.2689 |
| **DTD** | DPC (CoOp) | 79.63 ± 1.67 | 45.17 ± 3.46 | 57.56 ± 2.32 | 27.46 ± 3.91 | 2.4871 ± 0.2689 |
| **DTD** | MaPLe | 80.02 ± 0.64 | 58.17 ± 4.30 | 67.29 ± 2.66 | 14.28 ± 3.10 | 1.5733 ± 0.1757 |
| **DTD** | MaPLe+TCPT | 80.86 ± 0.96 | 59.70 ± 5.78 | 68.56 ± 3.55 | 8.49 ± 4.28 | 1.4337 ± 0.1967 |
| **DTD** | **PromptSRC** | **82.91 ± 1.17** | **62.28 ± 2.44** | **71.12 ± 1.94** | **5.80 ± 1.29** | **1.2798 ± 0.0605** |
| **Flowers102** | Zero-shot CLIP | 71.70 | **77.45** | 74.46 | — | — |
| **Flowers102** | CoOp | **98.07 ± 0.24** | 56.57 ± 3.37 | 71.72 ± 2.76 | 17.45 ± 4.73 | 2.3026 ± 0.0661 |
| **Flowers102** | DPC (CoOp) | 97.34 ± 0.19 | 56.57 ± 3.37 | 71.52 ± 2.63 | 17.45 ± 4.73 | 2.3026 ± 0.0661 |
| **Flowers102** | MaPLe | 95.88 ± 0.54 | 72.79 ± 2.72 | 82.74 ± 1.94 | 12.14 ± 3.05 | 1.3647 ± 0.1172 |
| **Flowers102** | MaPLe+TCPT | 96.74 ± 0.63 | 74.54 ± 0.56 | 84.20 ± 0.38 | 9.93 ± 1.53 | 1.3296 ± 0.0847 |
| **Flowers102** | **PromptSRC** | 97.97 ± 0.20 | **77.45 ± 0.28** | **86.51 ± 0.21** | **5.26 ± 0.32** | **1.2191 ± 0.0439** |

---

### 2. Degradation Loss & Classical Enhancement Recovery

Macro-average across both datasets, 4 evaluated models (Zero-shot CLIP, MaPLe, MaPLe+TCPT, PromptSRC), and L2/L3 severities.

| Degradation → Fixed Operator | Clean H (%) | Corrupted H (%) | Enhanced H (%) | Degradation Loss (pp) | Enhancement ΔH (pp) | Loss Recovered (%) | Positive Cells |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Blur → Unsharp Mask** | 73.93 | 41.89 | **48.64** | 32.04 | **+6.74** | **+21.05%** | **16 / 16** |
| **Noise → Bilateral Filter** | 73.93 | 38.63 | 38.93 | 35.31 | +0.30 | +0.86% | 12 / 16 |
| **Gamma → CLAHE** | 73.93 | 72.28 | 70.41 | 1.66 | **−1.87** | **−112.60%** | **0 / 16** |
| **Overall (6 Conditions)** | **73.93** | **50.93** | **52.66** | **23.00** | **+1.73** | **+7.51%** | **28 / 48** |

<p align="center">
  <img src="analysis/final-results/figures/02_h_scores.png" alt="Corrupted vs Enhanced H-scores" width="96%" />
</p>

<p align="center">
  <em><strong>Figure 2. Corrupted vs. Enhanced H-scores across datasets, methods, and severities.</strong> Unsharp Mask consistently recovers Blur performance across all 16 method-conditions, whereas CLAHE consistently degrades Gamma recognition despite visual brightening.</em>
</p>

---

### 3. Fidelity vs. Recognition Paradox & Qualitative Examples

<p align="center">
  <img src="analysis/final-results/figures/03_quality_and_recognition.png" alt="Image Fidelity vs Recognition Change" width="96%" />
</p>

<p align="center">
  <em><strong>Figure 3. Image fidelity gain (ΔPSNR / ΔSSIM) vs. recognition gain (ΔH).</strong> All 12 conditions improve PSNR and SSIM, yet CLAHE yields the largest fidelity boost on Gamma (+2.45 to +2.70 dB PSNR, up to +0.1718 SSIM) while hurting H the most (Spearman ρ = −0.497 for ΔPSNR vs. ΔH).</em>
</p>

<p align="center">
  <img src="analysis/final-results/figures/05_matched_images.png" alt="Clean vs Corrupted vs Enhanced Examples" width="96%" />
</p>

<p align="center">
  <em><strong>Figure 4. Matched visual comparison at severity L2</strong> on DTD (<code>banded_0060.jpg</code>) and Flowers102 (<code>image_01030.jpg</code>), illustrating edge restoration under Unsharp Mask and local contrast shifts under CLAHE.</em>
</p>

---

## Detailed Analysis & Archive

<details>
<summary><strong>Confidence Calibration & Temperature Scaling Results</strong></summary>

<br />

- **Enhancement Calibration Divergence:** Across the 6 formal enhancement conditions, macro New NLL decreases from **2.1510** to **2.1000 nats/image**, whereas New ECE15 increases from **12.3941%** to **12.6482%** (same positive direction under 10 and 20 bins).
- **Base-to-New Temperature Transfer (Exp B & E):** Fitting scalar temperature on the Base validation split improves New ECE/NLL on DTD for MaPLe, MaPLe+TCPT, CoOp, and DPC, but *degrades* New calibration on Flowers102 across all methods — highlighting domain-shift limits of Base-only post-hoc calibration.

<p align="center">
  <img src="analysis/final-results/figures/04_calibration.png" alt="Paired New-class Calibration Changes" width="92%" />
</p>

<p align="center">
  <img src="outputs/E/figures/main_comparison/new_calibration_raw_vs_temperature.png" alt="Raw vs Temperature-Scaled Calibration" width="92%" />
</p>

</details>

<details>
<summary><strong>Complete Documentation & Artifact Navigation</strong></summary>

<br />

| Category | Resource |
| --- | --- |
| **Final Synthesis** | [Full Analysis Report](analysis/final-results/FINAL_RESULTS.md) \| [Summary Tables (Tables 1–8)](analysis/final-results/SUMMARY_TABLES.md) \| [Verification Notes](analysis/final-results/ANALYSIS_NOTES.md) |
| **Technical Reports** | [Technical Report (PDF)](paper/draft_v1/PAPER_DRAFT_V1.pdf) \| [Markdown Draft](paper/draft_v1/PAPER_DRAFT_V1.md) \| [Supplementary Material (PDF)](supplement.pdf) |
| **Cloud Benchmark (B & E)** | [Exp E Summary (with DPC & CoOp)](reports/E.md) \| [Exp B Report (MaPLe / TCPT / PromptSRC)](reports/B.md) \| [Execution Log](reports/execution.md) |
| **Protocols & Configs** | [Degradation Protocol V1.0](course_eval/PROTOCOL_V1.md) \| [Enhancement Protocol V1](analysis/extension-v1/enhancement/ENHANCEMENT_PROTOCOL_V1.md) \| [Exp B Protocol](docs/protocol-B.md) \| [B Manifest](records/config_manifest.json) \| [E Manifest](records/E_config_manifest.json) |
| **Environment & Reuse** | [Reproducibility Guide](docs/reproduce.md) \| [Cloud Environment](docs/environment.md) \| [pip freeze](records/pip_freeze.txt) |
| **Integrity & Checkpoints** | [Repository Checks](records/repository_checks.json) \| [Local Checkpoint Manifest (30 ckpts)](records/checkpoints.json) |

</details>

<details>
<summary><strong>Repository Structure</strong></summary>

<br />

```text
CLIP-Cloud-Experiment/
├── analysis/
│   ├── final-results/          # Unified RQ1–RQ4 synthesis, summary tables & publication figures
│   ├── formal-v1-confirmed-01/ # V1.0 degradation tables & diagnostic plots
│   └── extension-v1/           # Enhancement protocol, formal runs & error-transition audits
├── course_eval/                # Unified corruption, inference, metric & visualization suite (V1.0)
├── paper/draft_v1/             # Technical report (Markdown / PDF) & figures
├── code/                       # Pinned working copies (PromptSRC_expB, DPC_expE, Dassl.pytorch, DePT)
├── datasets/                   # Official splits, class names & SPLE annotations
├── outputs/
│   ├── B/                      # Exp B training logs, configs, predictions, CSVs & plots
│   └── E/                      # Exp E training logs, configs, predictions, CSVs & plots
├── reports/                    # Exp B, Exp E & execution reports
├── docs/                       # Protocols, environment notes & reproducibility instructions
├── records/                    # Acceptance checks, sample manifests, SHA256 hashes & patches
├── scripts/                    # Data preparation, environment verification & analysis scripts
├── tools/                      # Archive integrity checker (verify_archive.py)
└── supplement.pdf              # Supplementary material
```

</details>

<details>
<summary><strong>Quick Start, Verification & Local Checkpoints</strong></summary>

<br />

Clone the repository and verify the SHA256 integrity of archived code, logs, predictions, and tables using only the Python standard library:

```bash
git clone https://github.com/bityang15/CLIP-Cloud-Experiment.git
cd CLIP-Cloud-Experiment
python tools/verify_archive.py
```

The 30 final trained checkpoints total **7,425,156,120 bytes (~6.92 GiB)** and are retained locally rather than stored in Git. Their relative paths, sizes, and SHA256 checksums are recorded in [`records/checkpoints.json`](records/checkpoints.json). Once restored to their manifest paths, run:

```bash
python tools/verify_archive.py --with-checkpoints
```

For full environment reconstruction, dataset download (`bash scripts/prepare_data.sh`), and training/evaluation commands, see [`docs/reproduce.md`](docs/reproduce.md) and [`course_eval/RUNNING.md`](course_eval/RUNNING.md).

</details>

---

## Upstream Codebases & Attribution

All third-party codebases retain their original licenses. Implementation adaptations and file-level hashes are archived in [`records/implementation.patch`](records/implementation.patch) and [`records/E_implementation.patch`](records/E_implementation.patch).

| Upstream Repository | Pinned Commit |
| --- | --- |
| [PromptSRC](https://github.com/muzairkhattak/PromptSRC) | `bb95c77b634d63488f2cad81ff4a72d53bdd06d5` |
| [TCPT](https://github.com/ashshaksharifdeen/TCPT) | `729232f3be19c8b7d31b9933a55f172e96ac4ef4` |
| [DPC](https://github.com/JREion/DPC) | `01e6b599d6515c38f4d723a8ea844ac4d1abfadd` |
| [DePT](https://github.com/Koorye/DePT) | `d4ff41684bac42da30ebb6898496772dec3157f2` |
| [Dassl.pytorch](https://github.com/KaiyangZhou/Dassl.pytorch) | `c61a1b570ac6333bd50fb5ae06aea59002fb20bb` |
