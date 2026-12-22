# CLIP 图像退化鲁棒性评测 V1.0

协议日期为 2026 年 11 月 16 日，时区为 Asia/Shanghai。机器可读参数和固定 Clean 阈值保存在 `protocol_v1.json`。课程入口为仓库根目录下的 `python -m course_eval`。

## 固定实验对象

| 项目 | 规定 |
| --- | --- |
| 主干 | 冻结的 CLIP ViT-B/16 |
| 数据集 | DTD，键为 `dtd`。Flowers102，键为 `oxford_flowers` |
| 方法 | Zero-shot CLIP 为 `clip`，MaPLe 为 `maple`，MaPLe+TCPT 为 `tcpt`，PromptSRC 为 `promptsrc` |
| 实验种子 | 1、2、3 |
| 测试候选 | 分别使用历史 Base、New 候选集合及重映射标签 |
| 类别数 | DTD 为 Base 24、New 23。Flowers102 为 Base 51、New 51 |
| 样本数 | DTD 为 1,692。Flowers102 为 2,463。具体顺序以历史逐种子清单为准 |
| 检查点 | `records/checkpoints.json` 中方案 B 的 18 个固定检查点。MaPLe 与 TCPT 为第 5 轮，PromptSRC 为第 20 轮 GPA 权重 |
| 原始 CLIP 权重 | SHA256 为 `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f` |

所有新增任务均为推理。适配器直接构造历史模型并调用历史 `load_model`。模型使用 `eval()`、`requires_grad_(False)` 和 `torch.no_grad()`。PromptSRC 原有构造函数会计算冻结教师特征，此步骤属于模型初始化。

每个方法、数据集、种子的 `eval_test_base/config.yaml` 和 `eval_test_new/config.yaml` 必须通过历史 metadata 中的配置哈希核查。Zero-shot 使用原有 `clip_reference` 对应配置和单模板。DTD 模板为 `{} texture.`，Flowers102 为 `a photo of a {}, a type of flower.`。

历史划分与类别顺序来自 `records/manifests/<dataset>/seed<seed>/test_<group>.json` 和 `classes.json`。当前三种种子的测试清单完全相同。Zero-shot 在三个种子下分别记录推理结果，其汇总中的零标准差反映相同模型、输入及模板。

## 图像处理顺序

1. 使用历史 `dassl.utils.read_image` 解码并转换为 RGB。
2. 使用历史 Dassl 测试 transform，将短边通过 Bicubic 缩放到 224。
3. 使用同一个 transform 中的 `CenterCrop([224, 224])`。
4. 将裁剪图像作为 HWC、三通道、RGB `uint8` 输入退化函数。
5. 获得同尺寸 RGB `uint8` 输出，再执行历史 `ToTensor()`。
6. 使用历史 `Normalize`。

| 通道 | Mean | Std |
| --- | --- | --- |
| R | 0.48145466 | 0.26862954 |
| G | 0.45782750 | 0.26130258 |
| B | 0.40821073 | 0.27577711 |

Clean 直接调用完整的历史测试 transform。记录 Clean 像素哈希时另外执行同一空间变换，其推理张量仍来自完整历史 transform。CPU 测试使用逐元素 `torch.equal` 检查。

## 退化定义

| 退化键 | L1 | L2 | L3 | 强度来源 |
| --- | --- | --- | --- | --- |
| `gaussian_noise` | 0.08 | 0.18 | 0.38 | 参考 ImageNet-C 强度参数 |
| `gaussian_blur` | 1 | 3 | 6 | 参考 ImageNet-C 强度参数 |
| `gamma_darkening` | 1.3 | 1.8 | 2.5 | 本项目等级 |
| `jpeg_compression` | 70 | 40 | 15 | 本项目等级 |

Clean 的等级为 0，参数为空对象。Noise、Blur、Gamma 先转换为 float64 的 `[0,1]` RGB。重新量化统一使用 `np.rint(np.clip(x, 0, 1) * 255).astype(np.uint8)`，半整数采用 ties-to-even。此量化选择在 V1.0 中固定。

### Gaussian Noise

在 `[0,1]` RGB 上逐像素、逐通道执行 `x + std * z`。`z` 由 `np.random.Generator(np.random.PCG64(seed)).standard_normal(shape, dtype=np.float64)` 生成。

随机种子算法依次执行以下步骤。

1. 构造字符串数组 `['clip-course-robustness', '1.0', dataset, image_id, 'gaussian_noise']`。
2. 使用 `json.dumps(..., ensure_ascii=False, separators=(',', ':'))` 序列化，并编码为 UTF-8。
3. 计算 SHA256，取前 8 字节，按 big-endian 无符号整数解释。

`image_id` 使用相对数据集根目录的 POSIX 路径。随机种子身份包含协议版本、数据集、image_id、退化类型。模型方法、实验种子和退化等级均不进入该身份。同一图像三个等级重新构造相同的标准正态场，再分别乘以三个标准差。局部 Generator 保持 Python、NumPy 全局 RNG 与 Torch RNG 状态。

### Gaussian Blur

使用 `scipy.ndimage.gaussian_filter`，固定 `sigma=(s, s, 0)`、`mode='reflect'`、`truncate=4.0`。仅在 H、W 维进行卷积，各 RGB 通道独立处理。

### Gamma Darkening

逐通道执行 `x ** gamma`，再裁剪和量化。gamma 大于 1 时对 `[0,1]` 输入产生暗化。

### JPEG Compression

Pillow 使用 `BytesIO` 执行一次 JPEG 编码与解码。固定 `subsampling=2`、`optimize=False`、`progressive=False`，quality 分别为 70、40、15。解码后调用 `convert('RGB')` 并返回 `uint8` 数组。每个等级从空间变换后的原图独立编码。实际 libjpeg 与 libjpeg-turbo 版本写入软件记录。

## 依赖与数值设置

| 软件 | 固定版本 |
| --- | --- |
| Python | 3.10.x，历史 GPU 环境为 3.10.22 |
| torch | 2.4.1，GPU 构建为 2.4.1+cu121 |
| torchvision | 0.19.1 |
| NumPy | 1.26.4 |
| SciPy | 1.13.1 |
| Pillow | 10.4.0 |
| ftfy | 6.1.1 |
| yacs | 0.1.8 |
| scikit-learn | 1.5.2 |
| pandas | 2.2.3 |
| WILDS | 1.2.2 |
| TensorBoard | 2.18.0 |
| pytest | 8.3.5 |

完整 CPU 依赖列表位于 `requirements-cpu.txt`。实际 Python patch 版本、操作系统、库版本、JPEG 库、CUDA runtime 与 cuDNN 版本随每次运行和每份预测保存。Torch 的 CUDA build 后缀属于软件记录的一部分。正式运行前检查协议中固定的主要依赖。

保持历史 FP16 前向入口，raw logits 转存为 FP32。设置 `cudnn.benchmark=False`、`cudnn.deterministic=True`、`cuda.matmul.allow_tf32=False`。测试 batch size 沿用历史配置的 100，顺序为 Sequential、`drop_last=False`。课程数据加载固定 `num_workers=0`，便于直接审计逐样本输入像素及张量哈希。资源实测涵盖此选择。

## 输出与完整性

课程输出统一放在 `outputs/course_robustness_v1/<run-id>`。run-id 限定为单个文件名。根目录先解析路径，再检查其仍位于课程命名空间。创建运行目录使用 `exist_ok=False`，新文件使用排他写入。运行失败时保存 `failure.json`，重试使用新的 run-id。

完整测试通过 `code/PromptSRC_expB/experiment.py` 中原有 `ExperimentMixin.test` 导出 raw logits。调用期间仅将其内存中的根目录指向当前 checkout。有限 pilot 复用相同的模型前向、FP32 NPZ 格式、FP64 指标函数和在线/离线核查。

| 文件 | 字段与含义 |
| --- | --- |
| `run_manifest.json` | `created_at`、`protocol_version`、`command`、`software`、`sources`、`protocol_sha256`、`datasets`、`methods`、`seeds` |
| `predictions.npz` | `logits` 为 N×C float32，`labels` 为 int64，`image_ids` 与 `classnames` 为 NumPy Unicode 数组 |
| `metadata.json` 身份 | `dataset`、`method`、`seed`、`candidate_group`、`split`、`run_id`、`protocol_version`、`corruption`、`level`、`parameters`、`sample_scope` |
| `metadata.json` 来源 | `checkpoint`、`checkpoint_sha256`、`config_sha256`、`historical_config_sha256`、`historical_config_path`、`data_manifest_sha256`、`sample_manifest_sha256`、`predictions_sha256`、`software` |
| `metadata.json` 预测 | `classnames`、`n`、`classes`、`raw_logit_scale`、`logits_dtype`、`text_template`、`online`、`offline`、`online_offline_check` |
| `metadata.json` 资源 | `evaluation_seconds`、`export_wall_seconds`、`initialization_seconds`、`initialization_peak_memory_gib`、`peak_memory_gib`、`peak_reserved_memory_gib` |
| `metadata.json` 逐图记录 | `sample_records`，每项包含 `image_id`、`source_sha256`、`rgb_uint8_sha256`、`tensor_sha256`、`noise_seed`。其余退化的 `noise_seed` 为 null |
| `effective_config.yaml` | 本次实际使用的配置，其文件哈希等于 `config_sha256` |
| `historical_export_metadata.json` | 课程字段扩充前的导出 metadata |
| `clean_check.json` | 总体 `passed`、`scope`、逐组合 `checks`、`thresholds_frozen`。通过报告还记录 `sources`、`software` |
| `cpu_tests.json`、XML、log | CPU 测试命令、退出码、结果与日志 |
| `resource_measurements.json` | GPU 名称、每个条件的耗时和显存、测量范围 |
| `resource_budget.json` | 各组合外推成本、总估计小时数、复用 Clean 后的新增小时数及 2 倍规划余量 |
| `shared_inputs.json` | 跨方法、跨种子的逐图像素与张量哈希一致性检查 |
| `metrics.json` | `per_seed`、`summary`、`std_ddof` |
| `archive_audit.json` | 历史 logits、哈希、样本顺序、类别顺序和指标复算结果 |
| `grids.json`、PNG | 来源 image_id、原图 SHA256、网格路径与 SHA256 |
| `completion.json` | 完成时间和子命令 |
| `failure.json` | 异常类型、消息、traceback 与时间 |

`sources` 包含课程代码及测试、历史 PromptSRC_expB 与 Dassl 的 Python 源文件哈希。原始图像在前向前逐图对照 `records/data_manifest.json`。四种方法面对相同 `(dataset, image_id, corruption, level)` 时的像素与张量哈希必须相同。

资源预算按图像数外推数据加载、预处理、传输和前向耗时。导出环节通过 Clean 完整 batch 与有限退化 batch 估计固定开销和逐图开销，检查点哈希的固定成本按每份导出计入。预算单列模型初始化时间和初始化峰值显存。2 倍规划余量用于覆盖小样本外推、缓存和磁盘负载变化。

## 指标

每个 seed、候选组和条件分别使用保存的 raw logits 计算指标，温度固定为 1。复用历史 `experiment_metrics.metrics` 的 float64 数值实现。

- Accuracy 为 Top-1 正确率，使用百分数。
- H 为 `2 * Base * New / (Base + New)`，分母为零时取 0。
- Accuracy Drop 为同一方法、数据集、seed、候选组的 `Clean Accuracy - Corrupted Accuracy`，单位为百分点。负值保留。H Drop 使用同样的逐 seed 基准。
- ECE 的主结果为 10 bins，并计算 15、20 bins。bin 边界使用历史实现的 `(k/B, (k+1)/B]`，最后一格包含置信度 1。以样本数加权，结果使用百分数。
- NLL 使用自然对数、稳定的 log-sum-exp 等价实现，先逐样本求交叉熵，再取平均。

输出字段为 `base_accuracy`、`new_accuracy`、`h`、`base_accuracy_drop_pp`、`new_accuracy_drop_pp`、`h_drop_pp`，以及各组的 `ece_10`、`ece_15`、`ece_20`、`nll`。每个 seed 先完成全部计算，再对三个 seed 求算术均值及样本标准差 `ddof=1`。单 seed 标准差保存为 null。

`recompute` 从保存的 NPZ 和 metadata 重新计算。它先检查预测数据哈希、Base/New 配对、候选顺序、image_id、标签及对应 Clean 检查点哈希。

## Clean 核查与正式运行条件

Clean 按保存的 `image_ids`、`labels`、`classnames` 对齐历史预测。完整 Clean 报告包含所有指定组合。pilot 使用历史第一个完整 batch，以保持 FP16 计算的 batch 形状。

| 检查项 | V1.0 预先固定的通过条件 |
| --- | --- |
| Logits 最大绝对误差 | ≤ 1e-5，relative tolerance 为 0 |
| Top-1 一致性 | 100% |
| Accuracy 绝对差 | ≤ 1e-10 个百分点 |
| ECE 10、15、20 bins 绝对差 | 各 ≤ 1e-8 个百分点 |
| NLL 绝对差 | ≤ 1e-10 |

这些阈值由本次实现明确选择，并在首次 GPU 核查之前写入协议。遇到失败时立即结束当前评测，保存失败证据，先定位输入、配置、检查点、候选顺序或计算环境差异。正式 `run` 要求通过完整 Clean 报告，并再次校验源码、软件、预测数据、检查点及样本身份。

## 本轮范围

本轮执行 CPU 验收、历史结果复算、有限 GPU pilot、三个种子的完整 Clean 核查、四张退化网格与资源测量。pilot 每种退化的每个等级、每个方法、每个数据集和候选组只取 8 张图像，使用 seed 1。完整退化矩阵在用户确认后通过独立 `run` 命令执行。
