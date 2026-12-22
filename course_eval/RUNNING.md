# 运行说明

所有命令从目标 checkout 的根目录运行。每次使用新的 `--run-id`。GPU 入口会先执行 CPU 单元测试，再进行推理。

## 本机 CPU 验收

本次 Windows 独立环境位于仓库 `env/course-v1`。

```powershell
$testTemporaryRoot = Join-Path $PWD 'env/test-tmp'
New-Item -ItemType Directory -Path $testTemporaryRoot -Force | Out-Null
$env:TEMP = $testTemporaryRoot
$env:TMP = $testTemporaryRoot
.\env\course-v1\Scripts\python.exe -m course_eval test --run-id cpu-check-new
.\env\course-v1\Scripts\python.exe -m course_eval audit --run-id archive-audit-new
```

上述临时目录设置用于 Codex Windows 沙箱中较长的默认临时路径。普通 Windows 环境也可以直接使用此设置。

其他机器可以使用 Python 3.10 创建独立虚拟环境，安装 `course_eval/requirements-cpu.txt`。GPU 环境另外需要与历史一致的 PyTorch 2.4.1 CUDA 12.1 构建。

```bash
python3.10 -m venv env/course-v1
env/course-v1/bin/python -m pip install -r course_eval/requirements-cpu.txt
env/course-v1/bin/python -m course_eval test --run-id cpu-check-new
```

历史检查点按 `records/checkpoints.json` 放回指定路径，图像放入 `datasets/dtd/images`、`datasets/oxford_flowers/jpg`，原始 ViT-B/16 权重放入 `weights/ViT-B-16.pt`。入口只读取已经存在且通过 SHA256 的文件。

## 本次云端独立目录

云端目录为 `/root/autodl-tmp/clip-course-v1-20261116`。其中 `code`、`datasets`、`weights` 和 `outputs/B` 通过符号链接访问原实验资料。课程源码、清单、测试依赖和全部新增输出位于独立目录。原环境 Python 为 `/root/autodl-tmp/clip-exp/env/bin/python`。

```bash
cd /root/autodl-tmp/clip-course-v1-20261116
export PYTHONPATH="$PWD/test_dependencies"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export OUTDATED_IGNORE=1
export PYTHONUNBUFFERED=1
```

## 有限预检及图像网格

以下 pilot 默认评测 seed 1。Clean 使用每组历史第一个完整 batch，四种退化的每个等级只抽取 8 张图像。`--samples` 可取 1 到 16。

```bash
/root/autodl-tmp/clip-exp/env/bin/python -m course_eval pilot \
  --run-id gpu-pilot-new --samples 8

/root/autodl-tmp/clip-exp/env/bin/python -m course_eval visualize \
  --run-id visual-grids-new
```

可通过 `--datasets dtd`、`--methods maple`、`--seeds 1` 限定组合，通过 `--device cuda:0` 选择设备。`--data-root` 指定包含 `dtd`、`oxford_flowers` 子目录的图像根目录。image_id 与原始图像哈希仍按历史清单检查。

## 完整 Clean 核查

```bash
/root/autodl-tmp/clip-exp/env/bin/python -m course_eval clean-check \
  --run-id clean-full-new
```

该命令覆盖两数据集、四方法、三个种子及 Base/New，共 48 份 Clean 导出。任意一项数值核查失败时当前命令立即终止。失败原因和已经完成的核查会保留在该运行目录。

## 用户确认后的完整退化实验

本次交付的完整 Clean 目录为 `clean-full-20261116-final`。下面的命令说明正式入口，尚未执行。

```bash
cd /root/autodl-tmp/clip-course-v1-20261116
export PYTHONPATH="$PWD/test_dependencies"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export OUTDATED_IGNORE=1
export PYTHONUNBUFFERED=1

/root/autodl-tmp/clip-exp/env/bin/python -m course_eval run \
  --run-id formal-v1-confirmed-01 \
  --clean-run outputs/course_robustness_v1/clean-full-20261116-final
```

正式运行复用并核验这 48 份 Clean 导出，然后生成 576 份完整退化导出，最后写出逐 seed 和均值/标准差指标。完整方案包含 648,180 个图像条件前向，其中 Clean 为 49,860，十二种退化条件合计为 598,320。Clean 复用时正式命令只需要新增退化前向。

Clean 报告绑定当时的软件与源码。变更源代码、依赖、数据、检查点或配置后重新生成完整 Clean 报告。运行中断时使用新的 run-id，已写入目录保留证据。

## 从 logits 独立复算

```bash
/root/autodl-tmp/clip-exp/env/bin/python -m course_eval recompute \
  --run-id recompute-v1-01 \
  --prediction-run outputs/course_robustness_v1/formal-v1-confirmed-01
```

复算输出放入新的课程目录。完整指标采用 raw logits、温度 1，以及 10/15/20 bins。
