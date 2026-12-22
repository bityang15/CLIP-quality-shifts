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
  <a href="paper/CLIP_Quality_Shifts_Technical_Report.pdf">Technical Report (PDF)</a> |
  <a href="analysis/final-results/FINAL_RESULTS.md">Full Analysis Report</a> |
  <a href="analysis/final-results/SUMMARY_TABLES.md">Summary Tables</a> |
  <a href="reports/E.md">Prompt Benchmark (Exp B/E)</a> |
  <a href="docs/reproduce.md">Reproducibility Guide</a>
</p>

</div>

---

<p align="center">
  <img src="assets/figures/framework.png" alt="One image, three CLIP inputs — Unified Experimental Framework" width="96%" />
</p>

<p align="center">
  <em><strong>Figure 1. Paired three-state evaluation framework.</strong> Starting from identical 224×224 cropped test images, each sample is evaluated across <strong>Clean</strong>, <strong>Corrupted</strong> (Gaussian Noise, Gaussian Blur, Gamma Darkening, JPEG), and <strong>Enhanced</strong> (Bilateral Filter, Unsharp Mask, CLAHE) states under the exact same frozen CLIP ViT-B/16 backbone and candidate class ordering.</em>
</p>

## Overview

When vision-language models like CLIP are frozen in deployment and test images suffer from noise, blur, or underexposure, **can lightweight classical image enhancement recover open-vocabulary recognition without retraining?**

This repository presents a **unified, reproducible empirical study** on **DTD** and **Flowers102** (4,155 test images, CLIP ViT-B/16, 16-shot Base-to-New, seeds 1/2/3) spanning three progressive stages:

1. **Prompt Learning Generalization & Calibration (Benchmark B & E):** Compares **Zero-shot CLIP**, **CoOp**, **DPC**, **MaPLe**, **MaPLe+TCPT**, and **PromptSRC** on Base/New generalization and Base-validation temperature scaling.
2. **Image Degradation Robustness (Protocol V1.0):** Evaluates fixed checkpoints across 12 synthetic degradation conditions (4 corruptions × 3 severities L1–L3) on accuracy, harmonic mean `H`, relative drop, `ECE`, and `NLL`.
3. **Classical Enhancement Recovery & Reliability (Extension V1):** Tracks **24,930 image-quality pairs** and **249,300 paired predictions** across Clean → Corrupted → Enhanced states to test whether pixel fidelity (**PSNR / SSIM**), semantic recognition (**H**), and confidence calibration (**ECE / NLL**) move together.

> [!IMPORTANT]
> **Key Empirical Takeaways**
> - **Base Gains Do Not Transfer Equally to New Classes:** Prompt learning improves Clean Base accuracy by **+24.18 to +29.67 pp** over Zero-shot CLIP, yet MaPLe and MaPLe+TCPT trail Zero-shot on Clean New accuracy. **PromptSRC** achieves the highest Clean harmonic mean (**71.12%** on DTD, **86.51%** on Flowers102).
> - **Robustness Rankings Depend on the Metric:** Across 12 degradation conditions, **PromptSRC** leads in average absolute H (**57.70%** / **70.62%**), while **Zero-shot CLIP** suffers the smallest relative H drop (**11.95 / 13.29 pp**). Under severe L3 noise and blur, **MaPLe+TCPT** and **MaPLe** overtake PromptSRC in multiple regimes.
> - **Enhancement Recovery Is Highly Operator-Specific:** Macro-average H drops from **73.93%** (Clean) to **50.93%** (Corrupted) and recovers to **52.66%** (Enhanced), recovering **7.51%** of total loss. **Unsharp Mask** recovers **21.05%** of Blur H loss (improving **16/16** method-conditions, +6.74 pp avg); **Bilateral Filter** recovers only **0.86%** of Noise loss (+0.30 pp avg); **CLAHE** *worsens* Gamma H across all **16/16** method-conditions (−1.87 pp avg).
> - **Fidelity, Recognition, and Calibration Diverge:** All 12 enhancement conditions improve PSNR and SSIM, yet ΔPSNR vs. ΔH is negatively rank-correlated (**Spearman ρ = −0.497**; ΔSSIM vs. ΔH **ρ = −0.231**). Meanwhile, enhancement improves New NLL (**−0.0509 nats/image**) while slightly worsening New ECE15 (**+0.25 pp**).

---

## Quick Start (Zero External Dependencies)

Clone the repository and reproduce the case studies and headline summary tables directly from saved evaluation records using only the Python standard library:

```bash
git clone https://github.com/bityang15/CLIP-quality-shifts.git
cd CLIP-quality-shifts

python demo.py --case gamma     # CLAHE counterexample: +4.85 dB PSNR, yet blotchy -> marbled (wrong)
python demo.py --case blur      # Unsharp Mask recovery: marigold (wrong) -> wallflower (correct)
python recompute_results.py     # Recompute all headline Clean / Corrupted / Enhanced tables from data/
```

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

### 2. Image Degradation Robustness (12 Conditions)

<p align="center">
  <img src="assets/figures/degradation_heatmap.png" alt="12-Condition Degradation H Heatmap" width="96%" />
</p>

<p align="center">
  <em><strong>Figure 2. Harmonic mean H (%) across 4 corruptions × 3 severities (L1–L3).</strong> Framed cells mark the highest L3 score per dataset and corruption type. No single method dominates every severe degradation regime.</em>
</p>

---

### 3. Classical Enhancement Recovery & Fidelity Paradox

Macro-average across both datasets, 4 evaluated models (Zero-shot CLIP, MaPLe, MaPLe+TCPT, PromptSRC), and L2/L3 severities.

| Degradation → Fixed Operator | Clean H (%) | Corrupted H (%) | Enhanced H (%) | Degradation Loss (pp) | Enhancement ΔH (pp) | Loss Recovered (%) | Positive Cells |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Blur → Unsharp Mask** | 73.93 | 41.89 | **48.64** | 32.04 | **+6.74** | **+21.05%** | **16 / 16** |
| **Noise → Bilateral Filter** | 73.93 | 38.63 | 38.93 | 35.31 | +0.30 | +0.86% | 12 / 16 |
| **Gamma → CLAHE** | 73.93 | 72.28 | 70.41 | 1.66 | **−1.87** | **−112.60%** | **0 / 16** |
| **Overall (6 Conditions)** | **73.93** | **50.93** | **52.66** | **23.00** | **+1.73** | **+7.51%** | **28 / 48** |

<p align="center">
  <img src="assets/figures/enhancement_by_corruption.png" alt="Mean Delta H by Corruption" width="42%" />
  &nbsp;&nbsp;
  <img src="assets/figures/fidelity_vs_recognition.png" alt="Fidelity vs Recognition Scatter" width="53%" />
</p>

<p align="center">
  <em><strong>Figure 3. Left:</strong> Mean ΔH by corruption type. <strong>Right:</strong> Image fidelity gain (ΔPSNR / ΔSSIM) vs. recognition gain (ΔH). Gamma + CLAHE achieves the highest fidelity boost (+2.45 to +2.70 dB PSNR) while consistently degrading recognition (Spearman ρ = −0.497 for ΔPSNR vs. ΔH).</em>
</p>

#### Real Paired Case Studies

<table>
  <thead>
    <tr>
      <th align="left">Case</th>
      <th align="center">Clean</th>
      <th align="center">Corrupted</th>
      <th align="center">Enhanced</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Recovery Case</strong><br/>Flowers102 / Blur L2<br/>PromptSRC (seed 2)<br/><code>+1.96 dB PSNR</code></td>
      <td align="center"><img src="assets/figures/flowers_clean.png" width="135" /><br/><code>wallflower</code> (90.3%) ✅</td>
      <td align="center"><img src="assets/figures/flowers_corrupted.png" width="135" /><br/><code>marigold</code> (30.5%) ❌</td>
      <td align="center"><img src="assets/figures/flowers_enhanced.png" width="135" /><br/><code>wallflower</code> (67.5%) ✅</td>
    </tr>
    <tr>
      <td><strong>Counterexample</strong><br/>DTD / Gamma L3<br/>MaPLe (seed 1)<br/><code>+4.85 dB PSNR</code></td>
      <td align="center"><img src="assets/figures/case_gamma_clean.png" width="135" /><br/><code>blotchy</code> (29.8%) ✅</td>
      <td align="center"><img src="assets/figures/case_gamma_corrupted.png" width="135" /><br/><code>blotchy</code> (30.4%) ✅</td>
      <td align="center"><img src="assets/figures/case_gamma_enhanced.png" width="135" /><br/><code>marbled</code> (44.0%) ❌</td>
    </tr>
  </tbody>
</table>

---

### 4. Error Transitions & Confidence Calibration Divergence

<p align="center">
  <img src="assets/figures/transitions_and_calibration.png" alt="Error Transitions and Calibration Divergence" width="96%" />
</p>

<p align="center">
  <em><strong>Figure 4. Sample-level prediction transitions and calibration divergence across 134,280 paired New-class predictions.</strong> Corruption causes 42.73% of New predictions to change their Top-1 label (including 20,456 wrong-to-wrong label flips). After enhancement, New NLL improves (−0.0509 nats/image) while 15-bin ECE worsens (+0.25 pp).</em>
</p>

---

## Detailed Analysis, Navigation & Archive

<details>
<summary><strong>Detailed Error-Bar Plots & Base-to-New Temperature Scaling</strong></summary>

<br />

- **Per-Method H Recovery:** Detailed Corrupted vs. Enhanced H-scores with 3-seed sample standard deviations across all 48 cells.
- **Base-to-New Temperature Transfer (Exp B & E):** Fitting scalar temperature on the Base validation split improves New ECE/NLL on DTD for MaPLe, MaPLe+TCPT, CoOp, and DPC, but *degrades* New calibration on Flowers102 across all methods.

<p align="center">
  <img src="analysis/final-results/figures/02_h_scores.png" alt="Per-method Corrupted vs Enhanced H-scores" width="92%" />
</p>

<p align="center">
  <img src="outputs/E/figures/main_comparison/new_calibration_raw_vs_temperature.png" alt="Raw vs Temperature-Scaled New Calibration" width="92%" />
</p>

</details>

<details>
<summary><strong>Complete Documentation & Artifact Navigation</strong></summary>

<br />

| Category | Resource |
| --- | --- |
| **Technical Report** | [Technical Report (PDF)](paper/CLIP_Quality_Shifts_Technical_Report.pdf) \| [LaTeX Source](paper/tex/main.tex) |
| **Final Synthesis** | [Full Analysis Report](analysis/final-results/FINAL_RESULTS.md) \| [Summary Tables (Tables 1–8)](analysis/final-results/SUMMARY_TABLES.md) \| [Verification Notes](analysis/final-results/ANALYSIS_NOTES.md) |
| **Prompt Benchmark (B & E)** | [Exp E Summary (with CoOp & DPC)](reports/E.md) \| [Exp B Report (MaPLe / TCPT / PromptSRC)](reports/B.md) \| [Execution Log](reports/execution.md) |
| **Protocols & Configs** | [Degradation Protocol V1.0](course_eval/PROTOCOL_V1.md) \| [Enhancement Protocol V1](analysis/extension-v1/enhancement/ENHANCEMENT_PROTOCOL_V1.md) \| [Exp B Protocol](docs/protocol-B.md) \| [B Manifest](records/config_manifest.json) \| [E Manifest](records/E_config_manifest.json) |
| **Environment & Verification** | [Reproducibility Guide](docs/reproduce.md) \| [Cloud Environment](docs/environment.md) \| [pip freeze](records/pip_freeze.txt) \| [Repository Checks](records/repository_checks.json) \| [Local Checkpoint Manifest (30 ckpts)](records/checkpoints.json) |

</details>

<details>
<summary><strong>Repository Structure</strong></summary>

<br />

```text
CLIP-quality-shifts/
├── demo.py                     # Zero-dependency CLI demo for paired Blur & Gamma case studies
├── recompute_results.py        # Zero-dependency recomputation of headline tables from data/
├── data/                       # Curated summary CSVs & case study records
├── assets/figures/             # Overview diagrams, heatmaps & visual case comparisons
├── paper/
│   ├── CLIP_Quality_Shifts_Technical_Report.pdf
│   └── tex/                    # Clean LaTeX source & vector figures
├── analysis/
│   ├── final-results/          # Unified RQ1–RQ4 synthesis, summary tables & figures
│   ├── formal-v1-confirmed-01/ # V1.0 degradation tables & diagnostic plots
│   └── extension-v1/           # Enhancement protocol, formal runs & error-transition audits
├── course_eval/                # Unified corruption, inference, metric & visualization suite (V1.0)
├── code/                       # Pinned working copies (PromptSRC_expB, DPC_expE, Dassl.pytorch, DePT)
├── datasets/                   # Official splits, class names & SPLE annotations
├── outputs/                    # Exp B & E training logs, configs, predictions, CSVs & plots
├── reports/                    # Exp B, Exp E & execution reports
├── docs/                       # Protocols, environment notes & reproducibility instructions
├── records/                    # Acceptance checks, sample manifests, SHA256 hashes & patches
├── scripts/                    # Data preparation, environment verification & analysis scripts
└── tools/                      # Archive integrity checker (verify_archive.py)
```

</details>

<details>
<summary><strong>Archive Verification & Local Checkpoints</strong></summary>

<br />

Verify the SHA256 integrity of archived code, logs, predictions, and tables using only the Python standard library:

```bash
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
