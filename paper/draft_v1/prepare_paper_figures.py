"""Typeset three paper assets from already verified aggregate CSV files."""

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
ANALYSIS = ROOT / "analysis/formal-v1-confirmed-01"
TABLES = ANALYSIS / "tables"
FIGURES = OUT / "figures"
METHODS = ("clip", "maple", "tcpt", "promptsrc")
DATASETS = ("dtd", "oxford_flowers")
TYPES = ("gaussian_noise", "gaussian_blur", "gamma_darkening", "jpeg_compression")
METHOD_NAMES = {"clip": "Zero-shot CLIP", "maple": "MaPLe", "tcpt": "MaPLe+TCPT", "promptsrc": "PromptSRC"}
DATASET_NAMES = {"dtd": "DTD", "oxford_flowers": "Flowers102"}
TYPE_NAMES = {"gaussian_noise": "Gaussian noise", "gaussian_blur": "Gaussian blur",
              "gamma_darkening": "Gamma darkening", "jpeg_compression": "JPEG compression"}
STRENGTHS = {"gaussian_noise": (0.08, 0.18, 0.38), "gaussian_blur": (1, 3, 6),
             "gamma_darkening": (1.3, 1.8, 2.5), "jpeg_compression": (70, 40, 15)}
PARAMETERS = {"gaussian_noise": "sigma", "gaussian_blur": "sigma (px)",
              "gamma_darkening": "gamma", "jpeg_compression": "quality"}
COLORS = {"clip": "#555D66", "maple": "#0072B2", "tcpt": "#D55E00", "promptsrc": "#009E73"}
LINES = {"clip": ":", "maple": "-", "tcpt": "--", "promptsrc": "-."}
MARKERS = {"clip": "o", "maple": "s", "tcpt": "^", "promptsrc": "D"}
SEED_MARKERS = {1: "o", 2: "s", 3: "^"}
EXPORTS = []
WIDTH_INCHES = 170 / 25.4

font_manager.fontManager.addfont("C:/Windows/Fonts/arial.ttf")
font_manager.fontManager.addfont("C:/Windows/Fonts/arialbd.ttf")
plt.rcParams.update({
    "font.family": "Arial", "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6, "axes.unicode_minus": False,
    "grid.color": "#E2E5E8", "grid.linewidth": 0.45, "xtick.major.width": 0.5,
    "ytick.major.width": 0.5, "xtick.major.size": 2.8, "ytick.major.size": 2.8,
    "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "clip-paper-draft-v1",
    "savefig.facecolor": "white",
})


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(figure, name, sources):
    FIGURES.mkdir(exist_ok=True)
    for extension in ("png", "pdf", "svg"):
        metadata = None
        if extension == "pdf":
            metadata = {"Creator": "CLIP course paper draft V1", "CreationDate": None, "ModDate": None}
        if extension == "svg":
            metadata = {"Creator": "CLIP course paper draft V1", "Date": None}
        path = FIGURES / f"{name}.{extension}"
        figure.savefig(path, dpi=450, metadata=metadata)
        EXPORTS.append(dict(path=path.relative_to(OUT).as_posix(), sha256=file_hash(path),
                            width_mm=170, data_sources=sources))
    plt.close(figure)


def curves():
    frame = pd.read_csv(TABLES / "rq2_condition_summary.csv").set_index(["dataset", "method", "corruption", "level"])
    figure, axes = plt.subplots(2, 4, figsize=(WIDTH_INCHES, 5.05), sharey=True)
    for row_index, dataset in enumerate(DATASETS):
        for column, corruption in enumerate(TYPES):
            axis = axes[row_index, column]
            for method in METHODS:
                rows = [frame.loc[(dataset, method, "clean", 0)]] + [frame.loc[(dataset, method, corruption, level)] for level in (1, 2, 3)]
                mean = np.array([row.new_accuracy_mean for row in rows])
                deviation = np.array([row.new_accuracy_std for row in rows])
                axis.fill_between(range(4), mean-deviation, mean+deviation, color=COLORS[method], alpha=0.13, linewidth=0)
                axis.plot(range(4), mean, color=COLORS[method], linestyle=LINES[method],
                          marker=MARKERS[method], markersize=3.5, linewidth=1.1)
            axis.set_xticks(range(4), ["Clean"]+[f"L{level}\n{strength:g}" for level, strength in enumerate(STRENGTHS[corruption], 1)])
            axis.set_ylim(0, 85)
            axis.set_yticks((0, 20, 40, 60, 80))
            axis.set_xlim(-0.13, 3.13)
            axis.set_title(f"{TYPE_NAMES[corruption]}\n{PARAMETERS[corruption]}", pad=7)
            axis.grid(axis="y")
            axis.set_axisbelow(True)
            if column == 0:
                axis.set_ylabel(f"{DATASET_NAMES[dataset]}\nNew accuracy (%)")
    handles = [Line2D([], [], color=COLORS[method], linestyle=LINES[method], marker=MARKERS[method],
                      markersize=4, linewidth=1.15, label=METHOD_NAMES[method]) for method in METHODS]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.998), ncol=4,
                  frameon=False, fontsize=8.4, handlelength=1.8, columnspacing=0.8, handletextpad=0.5)
    figure.subplots_adjust(left=0.105, right=0.993, top=0.84, bottom=0.108, wspace=0.20, hspace=0.83)
    export(figure, "figure_1_new_accuracy", ["rq2_condition_summary.csv"])


def paired_calibration():
    seed_frame = pd.read_csv(TABLES / "rq3_paired_condition_per_seed.csv")
    means = pd.read_csv(TABLES / "rq3_paired_condition_summary.csv").set_index(["dataset", "corruption", "level"])
    conditions = [("clean", 0)] + [(corruption, level) for corruption in TYPES for level in (1, 2, 3)]
    positions = {condition: position for position, condition in enumerate(conditions)}
    figure, axes = plt.subplots(2, 2, figsize=(WIDTH_INCHES, 5.3))
    for row_index, dataset in enumerate(DATASETS):
        dataset_seeds = seed_frame[seed_frame.dataset == dataset].set_index(["seed", "corruption", "level"])
        for column, metric in enumerate(("new_ece_10", "new_nll")):
            axis = axes[row_index, column]
            field = "tcpt_minus_maple_"+metric
            for start in (0.5, 6.5):
                axis.axvspan(start, start+3, color="#F2F4F5", zorder=0)
            for corruption in ("clean", *TYPES):
                group = [("clean", 0)] if corruption == "clean" else [(corruption, level) for level in (1, 2, 3)]
                for seed in (1, 2, 3):
                    x = [positions[condition]+(seed-2)*0.12 for condition in group]
                    values = [dataset_seeds.loc[(seed, *condition), field] for condition in group]
                    axis.plot(x, values, color="#727C86", linestyle=("-", "--", ":")[seed-1],
                              marker=SEED_MARKERS[seed], markerfacecolor="white", markeredgewidth=0.8,
                              markersize=3.4, alpha=0.74, linewidth=0.7, zorder=3)
                axis.plot([positions[condition] for condition in group],
                          [means.loc[(dataset, *condition), field+"_mean"] for condition in group],
                          color=COLORS["tcpt"], marker="D", markersize=4.2, linewidth=1.1, zorder=4)
            axis.axhline(0, color="#30363B", linewidth=0.75, zorder=2)
            axis.set_xticks(range(13), ["Clean"]+[f"L{level}" for corruption in TYPES for level in (1, 2, 3)])
            axis.get_xticklabels()[0].set_horizontalalignment("right")
            axis.set_xlim(-0.6, 12.5)
            for center, label in ((2, "Noise"), (5, "Blur"), (8, "Gamma"), (11, "JPEG")):
                axis.text(center, -0.23, label, ha="center", va="top", transform=axis.get_xaxis_transform(), fontsize=8)
            if metric == "new_nll":
                axis.set_ylim(-0.9, 0.9)
                axis.yaxis.set_major_locator(MultipleLocator(0.3))
                label = "Delta New NLL (nats)"
            else:
                axis.set_ylim(-25, 25)
                axis.yaxis.set_major_locator(MultipleLocator(10))
                label = "Delta New ECE10 (pp)"
            axis.set_ylabel(f"{DATASET_NAMES[dataset]}\n{label}")
            axis.grid(axis="y", alpha=0.8)
            axis.set_axisbelow(True)
    handles = [Line2D([], [], color="#727C86", marker=SEED_MARKERS[seed], markerfacecolor="white",
                      linestyle=("-", "--", ":")[seed-1], linewidth=0.8, markersize=4, label=f"Seed {seed}") for seed in (1, 2, 3)]
    handles.append(Line2D([], [], color=COLORS["tcpt"], marker="D", linewidth=1.1, markersize=4.3, label="Three-seed mean"))
    figure.suptitle("MaPLe+TCPT - MaPLe", y=0.998, fontsize=9)
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.964), ncol=4,
                  frameon=False, fontsize=8.1, handlelength=1.7, columnspacing=0.9, handletextpad=0.5)
    figure.subplots_adjust(left=0.12, right=0.99, top=0.84, bottom=0.115, wspace=0.43, hspace=0.83)
    export(figure, "figure_2_paired_calibration", ["rq3_paired_condition_per_seed.csv", "rq3_paired_condition_summary.csv"])


def summary_table():
    frame = pd.read_csv(TABLES / "key_experiment_summary.csv").set_index(["dataset", "method"])
    columns = (("base_accuracy", "_clean", "Clean\nBase (%)", True),
               ("new_accuracy", "_clean", "Clean\nNew (%)", True),
               ("h", "_clean", "Clean\nH (%)", True),
               ("new_accuracy", "_corrupted", "Corrupt\nNew (%)", True),
               ("h", "_corrupted", "Corrupt\nH (%)", True),
               ("new_accuracy_drop_pp", "", "New drop\n(pp)", False),
               ("h_drop_pp", "", "H drop\n(pp)", False))
    figure = plt.figure(figsize=(WIDTH_INCHES, 3.65))
    for dataset, bottom, title_y in (("dtd", 0.565, 0.975), ("oxford_flowers", 0.125, 0.535)):
        axis = figure.add_axes((0.005, bottom, 0.99, 0.355))
        axis.axis("off")
        rows = []
        for method in METHODS:
            row = frame.loc[(dataset, method)]
            rows.append([METHOD_NAMES[method]]+[f"{row[field+'_mean'+scope]:.2f} ± {row[field+'_std'+scope]:.2f}" for field, scope, _, _ in columns])
        table = axis.table(cellText=rows, colLabels=["Method"]+[column[2] for column in columns],
                           cellLoc="center", colLoc="center", bbox=[0, 0, 1, 1], colWidths=[0.17]+[0.83/7]*7)
        table.auto_set_font_size(False)
        table.set_fontsize(8.3)
        for (row_index, column), cell in table.get_celld().items():
            cell.set_facecolor("white")
            cell.set_edgecolor("#C9CED3")
            cell.set_linewidth(0)
            if row_index == 0:
                cell.get_text().set_fontsize(8.0)
                cell.get_text().set_weight("bold")
                cell.set_height(cell.get_height()*1.4)
                cell.visible_edges = "BT"
                cell.set_linewidth(0.6)
            if row_index and column == 0:
                cell.get_text().set_color(COLORS[METHODS[row_index-1]])
        for column, (field, scope, _, higher) in enumerate(columns, 1):
            values = [float(frame.loc[(dataset, method), field+"_mean"+scope]) for method in METHODS]
            best = max(values) if higher else min(values)
            for row_index, value in enumerate(values, 1):
                if abs(value-best) <= 1e-10:
                    table[row_index, column].get_text().set_weight("bold")
        figure.text(0.008, title_y, DATASET_NAMES[dataset], weight="bold", fontsize=9, va="top")
    figure.text(0.008, 0.035, "Mean ± sample SD (3 seed labels). Corrupt = equal weights over 4 types and 3 levels.", fontsize=7.7)
    export(figure, "table_1_summary", ["key_experiment_summary.csv"])


def main():
    curves()
    paired_calibration()
    summary_table()
    source_names = sorted({name for output in EXPORTS for name in output["data_sources"]})
    record = dict(source_run="formal-v1-confirmed-01", purpose="Typesetting from verified CSVs", width_mm=170,
                  source_tables={name: file_hash(TABLES / name) for name in source_names},
                  method_names=METHOD_NAMES, colors=COLORS, line_styles=LINES,
                  minimum_axis_font_pt=8, mean_sd_source="Saved verified aggregate fields",
                  outputs=EXPORTS)
    (OUT / "figure_manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print("Exported", len(EXPORTS), "paper asset files")


if __name__ == "__main__":
    main()
