"""从正式 CSV 复算实验报告中的识别、退化和增强结果。"""
import argparse
import csv
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean, stdev


DATASETS = ("dtd", "oxford_flowers")
METHODS = ("clip", "maple", "tcpt", "promptsrc")
CORRUPTIONS = ("gaussian_noise", "gaussian_blur", "gamma_darkening", "jpeg_compression")
ROBUSTNESS = (("clean", 0), *product(CORRUPTIONS, (1, 2, 3)))
ENHANCEMENT = tuple(product(CORRUPTIONS[:3], (2, 3)))
METRICS = (
    ("base_accuracy", "base_accuracy_pct", "base_accuracy_pp", "Base Accuracy (%)"),
    ("new_accuracy", "new_accuracy_pct", "new_accuracy_pp", "New Accuracy (%)"),
    ("h", "h_pct", "h_pp", "H (%)"),
    ("new_nll", "new_nll", "new_nll", "New NLL (nats/image)"),
    *((f"new_ece_{bins}", f"new_ece_{bins}_pct", f"new_ece_{bins}_pp", f"New ECE{bins} (%)")
      for bins in (10, 15, 20)),
)
STATES = ("corrupted", "enhanced", "delta")
QUALITY = tuple(f"{state}_{metric}" for metric in ("psnr_db", "ssim") for state in STATES)
TOLERANCE = 1e-10


def read_table(directory, name, key_fields, expected):
    rows = {}
    with (directory / name).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(int(row[field]) if field in ("level", "seed") else row[field]
                        for field in key_fields)
            if key in rows:
                raise ValueError(f"{name} 存在重复记录 {key}")
            rows[key] = row
    if rows.keys() != set(expected):
        raise ValueError(f"{name} 的数据集、方法、种子或条件组合和正式协议不一致")
    return rows


def check_close(observed, expected, label):
    if not isclose(float(observed), float(expected), rel_tol=0, abs_tol=TOLERANCE):
        raise ValueError(f"{label} 复算不一致，归档值 {observed}，复算值 {expected}")


def harmonic(base, new):
    return 2 * base * new / (base + new) if base + new else 0.0


def effective_seeds(method):
    return (1,) if method == "clip" else (1, 2, 3)


def spread(values):
    center = f"{mean(values):.2f}"
    return f"{center} ± {stdev(values):.2f}" if len(values) > 1 else center


def load_robustness(directory):
    rows = read_table(
        directory, "base_new_h_metrics_per_seed.csv", ("dataset", "method", "corruption", "level", "seed"),
        ((dataset, method, corruption, level, seed)
         for dataset, method, (corruption, level), seed in product(DATASETS, METHODS, ROBUSTNESS, (1, 2, 3))),
    )
    for key, row in rows.items():
        dataset, method, corruption, level, seed = key
        h = harmonic(float(row["base_accuracy"]), float(row["new_accuracy"]))
        check_close(row["h"], h, (key, "H"))
        clean_h = float(rows[dataset, method, "clean", 0, seed]["h"])
        check_close(row["h_drop_pp"], clean_h - h, (key, "H loss"))
        if method == "clip":
            baseline = rows[dataset, method, corruption, level, 1]
            for field, _, _, _ in METRICS:
                check_close(row[field], baseline[field], (key, field))
    return rows


def print_robustness(rows):
    print("\nClean 识别与退化鲁棒性（绝对值用 %，损失用 pp）")
    print("| Dataset | Method | Clean Base | Clean New | Clean H | Mean Corrupted H | Mean H Loss |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for dataset, method in product(DATASETS, METHODS):
        clean = [rows[dataset, method, "clean", 0, seed] for seed in effective_seeds(method)]
        clean_values = [spread([float(row[field]) for row in clean])
                        for field in ("base_accuracy", "new_accuracy", "h")]
        corrupt_h = [
            mean(float(rows[dataset, method, corruption, level, seed]["h"])
                 for corruption, level in ROBUSTNESS[1:])
            for seed in effective_seeds(method)
        ]
        loss = mean(float(row["h"]) - corrupted for row, corrupted in zip(clean, corrupt_h))
        values = (dataset, method, *clean_values, spread(corrupt_h), f"{loss:.2f}")
        print("| " + " | ".join(values) + " |")


def load_paired(directory, robustness):
    rows = read_table(
        directory, "paired_per_seed.csv", ("dataset", "method", "corruption", "level", "seed"),
        ((dataset, method, corruption, level, seed)
         for dataset, method, (corruption, level) in product(DATASETS, METHODS, ENHANCEMENT)
         for seed in effective_seeds(method)),
    )
    by_method = defaultdict(list)
    for key, row in rows.items():
        for old_field, paired_field, delta_field, _ in METRICS:
            before = float(row[f"corrupted_{paired_field}"])
            after = float(row[f"enhanced_{paired_field}"])
            check_close(before, robustness[key][old_field], (key, f"corrupted_{paired_field}"))
            check_close(row[f"delta_{delta_field}"], after - before, (key, f"delta_{delta_field}"))
        h = harmonic(float(row["enhanced_base_accuracy_pct"]), float(row["enhanced_new_accuracy_pct"]))
        check_close(row["enhanced_h_pct"], h, (key, "enhanced H"))
        by_method[key[:-1]].append(row)

    fields = [field for _, paired, delta, _ in METRICS
              for field in (f"corrupted_{paired}", f"enhanced_{paired}", f"delta_{delta}")]
    return {key: {field: mean(float(row[field]) for row in items) for field in fields}
            for key, items in by_method.items()}


def verify_conditions(directory, methods):
    keys = [(dataset, corruption, level) for dataset, (corruption, level) in product(DATASETS, ENHANCEMENT)]
    quality = read_table(
        directory, "image_quality_summary.csv", ("dataset", "corruption", "level", "group"),
        ((*key, group) for key, group in product(keys, ("base", "new"))),
    )
    published = read_table(directory, "condition_summary.csv", ("dataset", "corruption", "level"), keys)
    conditions = {}
    for key in keys:
        dataset, corruption, level = key
        methods_here = [methods[dataset, method, corruption, level] for method in METHODS]
        signs = [row["delta_h_pp"] for row in methods_here]
        result = {
            "methods": len(methods_here),
            "h_positive_methods": sum(value > TOLERANCE for value in signs),
            "h_negative_methods": sum(value < -TOLERANCE for value in signs),
            "h_zero_methods": sum(abs(value) <= TOLERANCE for value in signs),
        }
        for _, _, delta_field, _ in METRICS:
            field = f"delta_{delta_field}"
            result[field] = mean(row[field] for row in methods_here)

        quality_rows = [quality[(*key, group)] for group in ("base", "new")]
        counts = [int(row["n"]) for row in quality_rows]
        result["quality_n"] = sum(counts)
        for field in QUALITY:
            for row, count in zip(quality_rows, counts):
                check_close(row[f"{field}_finite_n"], count, (key, row["group"], f"{field} n"))
            result[field] = sum(float(row[f"{field}_mean"]) * count
                                for row, count in zip(quality_rows, counts)) / result["quality_n"]
        for field, value in result.items():
            check_close(published[key][field], value, (key, field))
        conditions[key] = result
    return conditions


def print_enhancement(robustness, methods, conditions):
    clean_h = mean(
        mean(float(robustness[dataset, method, "clean", 0, seed]["h"]) for seed in effective_seeds(method))
        for dataset, method in product(DATASETS, METHODS)
    )
    corrupted_h = mean(row["corrupted_h_pct"] for row in methods.values())
    enhanced_h = mean(row["enhanced_h_pct"] for row in methods.values())
    recovered = 100 * (enhanced_h - corrupted_h) / (clean_h - corrupted_h)
    quality_n = sum(row["quality_n"] for row in conditions.values())
    check_close(quality_n, 24930, "quality n")
    values = [
        (label, *(mean(row[field] for row in methods.values())
                  for field in (f"corrupted_{paired}", f"enhanced_{paired}", f"delta_{delta}")))
        for _, paired, delta, label in METRICS
    ]
    for metric, label in (("psnr_db", "PSNR (dB)"), ("ssim", "SSIM")):
        weighted = [
            sum(row[f"{state}_{metric}"] * row["quality_n"] for row in conditions.values()) / quality_n
            for state in STATES
        ]
        values.append((label, *weighted))

    print(f"\n增强总体变化（{len(methods)} 个模型条件等权，{quality_n:,} 个图像条件加权）")
    print("| Metric | Corrupted | Enhanced | Delta |")
    print("| --- | ---: | ---: | ---: |")
    for label, before, after, delta in values:
        print(f"| {label} | {before:.4f} | {after:.4f} | {delta:+.4f} |")
    print(f"Clean H = {clean_h:.2f}%。增强恢复了所选退化条件下 H 损失的 {recovered:.2f}%。")

    print("\n各条件的增强效果")
    print("| Dataset | Corruption | Level | Delta H (pp) | Delta ECE15 (pp) | Delta PSNR (dB) | Delta SSIM |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for (dataset, corruption, level), row in conditions.items():
        print(f"| {dataset} | {corruption} | {level} | {row['delta_h_pp']:+.2f} | "
              f"{row['delta_new_ece_15_pp']:+.2f} | {row['delta_psnr_db']:+.2f} | {row['delta_ssim']:+.4f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data",
                        help="存放四份正式 CSV 的目录，默认为脚本旁的 data")
    args = parser.parse_args()
    try:
        robustness = load_robustness(args.data_dir)
        methods = load_paired(args.data_dir, robustness)
        conditions = verify_conditions(args.data_dir, methods)
        print_robustness(robustness)
        print_enhancement(robustness, methods, conditions)
    except (OSError, KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        parser.exit(1, f"复算失败。{error}\n")

    print("\n12 个增强条件已与正式条件表对校。图像质量使用归档分组均值加权，运行仅复算 CSV 汇总。")


if __name__ == "__main__":
    main()

