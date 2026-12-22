"""Publication figures from accepted data and hash-verified image examples."""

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
from PIL import Image

OUT = Path(__file__).resolve().parent
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
METHODS = ("clip", "maple", "tcpt", "promptsrc")
DATASETS = ("dtd", "oxford_flowers")
CORRUPTIONS = ("gaussian_noise", "gaussian_blur", "gamma_darkening", "jpeg_compression")
NAMES = {"clip": "Zero-shot CLIP", "maple": "MaPLe", "tcpt": "MaPLe+TCPT", "promptsrc": "PromptSRC"}
DATASET_NAMES = {"dtd": "DTD", "oxford_flowers": "Flowers102"}
TYPE_NAMES = {"gaussian_noise": "Gaussian noise", "gaussian_blur": "Gaussian blur",
              "gamma_darkening": "Gamma darkening", "jpeg_compression": "JPEG compression"}
STRENGTHS = {"gaussian_noise": (0.08, 0.18, 0.38), "gaussian_blur": (1, 3, 6),
             "gamma_darkening": (1.3, 1.8, 2.5), "jpeg_compression": (70, 40, 15)}
PARAMETERS = {"gaussian_noise": "sigma", "gaussian_blur": "sigma (px)", "gamma_darkening": "gamma", "jpeg_compression": "quality"}
COLORS = {"clip": "#555D66", "maple": "#0072B2", "tcpt": "#D55E00", "promptsrc": "#009E73"}
LINES = {"clip": ":", "maple": "-", "tcpt": "--", "promptsrc": "-."}
MARKERS = {"clip": "o", "maple": "s", "tcpt": "^", "promptsrc": "D"}
SEED_MARKERS = {1: "o", 2: "s", 3: "^"}
EXPORTED = []

font_manager.fontManager.addfont("C:/Windows/Fonts/arial.ttf")
font_manager.fontManager.addfont("C:/Windows/Fonts/arialbd.ttf")
plt.rcParams.update({
    "font.family": "Arial", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.8, "ytick.major.size": 2.8, "axes.unicode_minus": False,
    "grid.color": "#E2E5E8", "grid.linewidth": 0.45, "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.fonttype": "none", "svg.image_inline": True, "savefig.facecolor": "white",
    "svg.hashsalt": "formal-v1-confirmed-01-analysis",
})


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(fig, name, audience, data_sources):
    directory = FIGURES / audience
    directory.mkdir(parents=True, exist_ok=True)
    formats = ("png", "pdf", "svg") if audience == "paper" else ("png", "svg")
    for extension in formats:
        path = directory / f"{name}.{extension}"
        metadata = None
        if extension == "pdf":
            metadata = {"Creator": "CLIP formal V1.0 analysis", "CreationDate": None, "ModDate": None}
        if extension == "svg":
            metadata = {"Creator": "CLIP formal V1.0 analysis", "Date": None}
        fig.savefig(path, dpi=400 if audience == "paper" else 220, bbox_inches="tight",
                    pad_inches=0.055, metadata=metadata)
        EXPORTED.append(dict(path=path.relative_to(OUT).as_posix(), sha256=sha256(path),
                             audience=audience, data_sources=data_sources))
    plt.close(fig)


def legend_handles():
    return [Line2D([], [], color=COLORS[method], linestyle=LINES[method], marker=MARKERS[method],
                   markersize=4.2, linewidth=1.25, label=NAMES[method]) for method in METHODS]


def curves(datasets, audience):
    rows = len(datasets)
    large = audience == "ppt"
    size = 15 if large else 8
    data = pd.read_csv(TABLES / "figure_A_curve_per_seed.csv")
    with plt.rc_context({"font.size": size, "axes.labelsize": size, "axes.titlesize": size,
                         "xtick.labelsize": size - 2, "ytick.labelsize": size - 1}):
        fig, axes = plt.subplots(rows, 4, figsize=(12.4, 3.8) if large else (7.6, 4.7), squeeze=False, sharey=True)
        for row_index, dataset in enumerate(datasets):
            for column, corruption in enumerate(CORRUPTIONS):
                ax = axes[row_index, column]
                group = data[(data.dataset == dataset) & (data.panel_corruption == corruption)]
                for method in METHODS:
                    pivot = group[group.method == method].pivot(index="level", columns="seed", values="new_accuracy").loc[[0, 1, 2, 3]]
                    mean = pivot.mean(axis=1).to_numpy()
                    std = pivot.std(axis=1, ddof=1).to_numpy()
                    x = np.arange(4)
                    ax.fill_between(x, mean - std, mean + std, color=COLORS[method], alpha=0.13, linewidth=0)
                    ax.plot(x, mean, color=COLORS[method], linestyle=LINES[method], marker=MARKERS[method],
                            markersize=5 if large else 3.3, linewidth=1.7 if large else 1.1, label=NAMES[method])
                ax.set_xticks(range(4), ["Clean"] + [f"L{level}\n{value:g}" for level, value in enumerate(STRENGTHS[corruption], 1)])
                ax.set_ylim(0, 85)
                ax.set_xlim(-0.12, 3.12)
                ax.set_yticks((0, 20, 40, 60, 80))
                ax.grid(axis="y")
                ax.set_axisbelow(True)
                ax.set_title(f"{TYPE_NAMES[corruption]}\n{PARAMETERS[corruption]}", pad=6)
                if column == 0:
                    ax.set_ylabel(DATASET_NAMES[dataset] + "\nNew accuracy (%)")
        fig.legend(handles=legend_handles(), loc="upper center", ncol=4, frameon=False,
                   bbox_to_anchor=(0.53, 1.01), fontsize=size - 0.5, handlelength=2.1, columnspacing=1.3)
        fig.subplots_adjust(left=0.086 if not large else 0.075, right=0.995, top=0.80 if large else 0.85,
                            bottom=0.16 if large else 0.105, wspace=0.16, hspace=0.72)
        name = "figure_A_new_accuracy_curves" if not large else f"figure_A_{datasets[0]}"
        export(fig, name, audience, ["tables/figure_A_curve_per_seed.csv"])


def scatter(audience):
    large = audience == "ppt"
    size = 15 if large else 8
    data = pd.read_csv(TABLES / "figure_B_scatter_per_seed.csv")
    with plt.rc_context({"font.size": size, "axes.labelsize": size, "axes.titlesize": size + 1,
                         "xtick.labelsize": size - 1, "ytick.labelsize": size - 1}):
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.1) if large else (7.6, 3.6))
        for ax, dataset in zip(axes, DATASETS):
            group = data[data.dataset == dataset]
            extents_x = []
            extents_y = []
            for method in METHODS:
                sample = group[group.method == method]
                x = sample.new_accuracy_clean.to_numpy()
                y = sample.new_accuracy_drop_pp.to_numpy()
                x_mean, y_mean = x.mean(), y.mean()
                x_std, y_std = x.std(ddof=1), y.std(ddof=1)
                extents_x.extend([*x, x_mean-x_std, x_mean+x_std])
                extents_y.extend([*y, y_mean-y_std, y_mean+y_std])
                ax.scatter(x, y, color=COLORS[method], marker=MARKERS[method], s=25 if large else 11,
                           alpha=0.30, edgecolors="none", zorder=3)
                ax.errorbar(x_mean, y_mean, xerr=x_std, yerr=y_std, color=COLORS[method],
                            marker=MARKERS[method], markersize=8 if large else 5.3, markeredgecolor="white",
                            markeredgewidth=0.55, linewidth=1.2 if large else 0.8, capsize=3 if large else 2.2, zorder=5)
            ax.set_xlim(min(extents_x)-1.4, max(extents_x)+1.6)
            ax.set_ylim(min(extents_y)-0.9, max(extents_y)+0.9)
            ax.grid(alpha=0.8)
            ax.set_axisbelow(True)
            ax.set_title(DATASET_NAMES[dataset], pad=7)
            ax.set_xlabel("Clean New accuracy (%)", labelpad=5)
            ax.set_ylabel("Mean New accuracy drop (pp)", labelpad=5)
        handles = [Line2D([], [], color=COLORS[method], marker=MARKERS[method], linestyle="None",
                          markersize=6 if large else 4.5, label=NAMES[method]) for method in METHODS]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 1.01), ncol=4,
                   frameon=False, fontsize=size-0.5, handletextpad=0.4, columnspacing=1.2)
        fig.subplots_adjust(left=0.08, right=0.98, bottom=0.18, top=0.82, wspace=0.30)
        export(fig, "figure_B_clean_vs_drop", audience, ["tables/figure_B_scatter_per_seed.csv"])


def paired_plot(datasets, fields, audience, sensitivity=False):
    large = audience == "ppt"
    size = 13.5 if large else 8
    frame = pd.read_csv(TABLES / "rq3_paired_condition_per_seed.csv")
    condition_order = [("clean", 0)] + [(name, level) for name in CORRUPTIONS for level in (1, 2, 3)]
    positions = {condition: index for index, condition in enumerate(condition_order)}
    with plt.rc_context({"font.size": size, "axes.labelsize": size, "xtick.labelsize": size-1.2,
                         "ytick.labelsize": size-0.6}):
        fig, axes = plt.subplots(len(datasets), 2, figsize=(12.3, 4.5) if large else (7.6, 4.9), squeeze=False)
        for row_index, dataset in enumerate(datasets):
            group = frame[frame.dataset == dataset]
            for column, field in enumerate(fields):
                ax = axes[row_index, column]
                for start in (0.5, 6.5):
                    ax.axvspan(start, start+3, color="#F2F4F5", zorder=0)
                for seed in (1, 2, 3):
                    values = group[group.seed == seed].set_index(["corruption", "level"])[field]
                    for corruption in ("clean", *CORRUPTIONS):
                        selected = [("clean", 0)] if corruption == "clean" else [(corruption, level) for level in (1, 2, 3)]
                        x = [positions[identity]+(seed-2)*0.14 for identity in selected]
                        y = [values.loc[identity] for identity in selected]
                        ax.plot(x, y, color="#6E7882", linestyle=("-", "--", ":")[seed-1], alpha=0.67,
                                marker=SEED_MARKERS[seed], markersize=5 if large else 3.3,
                                markerfacecolor="white", markeredgewidth=0.8, linewidth=0.7, zorder=3)
                mean = group.groupby(["corruption", "level"])[field].mean()
                for corruption in ("clean", *CORRUPTIONS):
                    selected = [("clean", 0)] if corruption == "clean" else [(corruption, level) for level in (1, 2, 3)]
                    ax.plot([positions[identity] for identity in selected], [mean.loc[identity] for identity in selected],
                            color=COLORS["tcpt"], marker="D", markersize=6 if large else 4.1,
                            linewidth=1.4 if large else 1.0, zorder=4)
                ax.axhline(0, color="#30363B", linewidth=0.75, zorder=2)
                ax.set_xticks(range(13), ["Clean"] + [f"L{level}" for name in CORRUPTIONS for level in (1, 2, 3)])
                ax.set_xlim(-0.45, 12.45)
                for center, label in ((2, "Noise"), (5, "Blur"), (8, "Gamma"), (11, "JPEG")):
                    ax.text(center, -0.21 if not large else -0.18, label, ha="center", va="top",
                            transform=ax.get_xaxis_transform(), fontsize=size-0.7)
                unit = "nats" if field.endswith("nll") else "pp"
                metric_name = "New NLL" if unit == "nats" else "New ECE" + field.rsplit("_", 1)[-1]
                ax.set_ylabel(f"{DATASET_NAMES[dataset]}\nDelta {metric_name} ({unit})")
                all_values = frame[field].to_numpy()
                bound = max(abs(all_values.min()), abs(all_values.max())) * 1.12
                if unit == "nats":
                    bound = np.ceil(bound*10)/10
                    ax.yaxis.set_major_locator(MultipleLocator(0.3))
                else:
                    bound = np.ceil(bound/5)*5
                    ax.yaxis.set_major_locator(MultipleLocator(10))
                ax.set_ylim(-bound, bound)
                ax.grid(axis="y", alpha=0.7)
                ax.set_axisbelow(True)
        handles = [Line2D([], [], color="#6E7882", marker=SEED_MARKERS[seed], markerfacecolor="white",
                          linestyle=("-", "--", ":")[seed-1], markersize=4, linewidth=0.8, label=f"Seed {seed}") for seed in (1, 2, 3)]
        handles.append(Line2D([], [], color=COLORS["tcpt"], marker="D", markersize=4.3, linewidth=1.2, label="Three-seed mean"))
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 1.00), ncol=4,
                   frameon=False, fontsize=size-0.5, handlelength=1.8, columnspacing=1.2)
        fig.subplots_adjust(left=0.095 if not large else 0.08, right=0.99, top=0.87 if not large else 0.83,
                            bottom=0.12 if not large else 0.18, hspace=0.63, wspace=0.31)
        name = "figure_S1_ece_binning_sensitivity" if sensitivity else "figure_C_paired_calibration"
        if large:
            name = f"figure_C_{datasets[0]}"
        export(fig, name, audience, ["tables/rq3_paired_condition_per_seed.csv"])


def image_examples(audience):
    large = audience == "ppt"
    size = 12.5 if large else 7.1
    figure = plt.figure(figsize=(12.8, 6.7) if large else (7.6, 4.65))
    subfigures = figure.subfigures(1, 2, wspace=0.035)
    provenance = json.loads((OUT / "assets/provenance.json").read_text(encoding="utf-8"))
    for subfigure, dataset in zip(subfigures, DATASETS):
        sample = next(row for row in provenance["checks"] if row["dataset"] == dataset)
        axes = subfigure.subplots(4, 4, gridspec_kw={"wspace": 0.025, "hspace": 0.24})
        for row, corruption in enumerate(CORRUPTIONS):
            for level in (0, 1, 2, 3):
                axis = axes[row, level]
                name = "clean" if level == 0 else corruption
                path = OUT / "assets" / f"{dataset}_{name}_L{level}.png"
                with Image.open(path) as image:
                    axis.imshow(np.array(image.convert("RGB")), interpolation="nearest")
                axis.set_xticks([])
                axis.set_yticks([])
                for spine in axis.spines.values():
                    spine.set_visible(False)
                label = "Clean" if level == 0 else f"L{level}  {STRENGTHS[corruption][level-1]:g}"
                axis.set_title(label, fontsize=size, pad=2)
                if level == 0:
                    row_label = TYPE_NAMES[corruption].replace(" ", "\n") if large else TYPE_NAMES[corruption]
                    axis.set_ylabel(row_label, rotation=90, fontsize=size, labelpad=4)
        subfigure.suptitle(f"{DATASET_NAMES[dataset]}   {Path(sample['image_id']).name}", fontsize=size+0.8, y=0.99)
        subfigure.subplots_adjust(left=0.08, right=0.995, top=0.925, bottom=0.025)
    export(figure, "figure_D_degradation_examples", audience, ["assets/provenance.json"])


def key_table(datasets, audience):
    large = audience == "ppt"
    frame = pd.read_csv(TABLES / "key_experiment_summary.csv").set_index(["dataset", "method"])
    columns = [
        ("base_accuracy", "clean", "Clean\nBase (%)", True),
        ("new_accuracy", "clean", "Clean\nNew (%)", True),
        ("h", "clean", "Clean\nH (%)", True),
        ("new_accuracy", "corrupted", "Corrupt\nNew (%)", True),
        ("h", "corrupted", "Corrupt\nH (%)", True),
        ("new_accuracy_drop_pp", "", "New drop\n(pp)", False),
        ("h_drop_pp", "", "H drop\n(pp)", False),
    ]
    row_keys = list((dataset, method) for dataset in datasets for method in METHODS)
    cells = []
    for dataset, method in row_keys:
        row = frame.loc[(dataset, method)]
        values = [DATASET_NAMES[dataset] if method == METHODS[0] else "", NAMES[method]]
        for field, scope, label, higher in columns:
            suffix = "_"+scope if scope else ""
            mean, std = row[field+"_mean"+suffix], row[field+"_std"+suffix]
            values.append(f"{mean:.2f} ± {std:.2f}")
        cells.append(values)
    fig, ax = plt.subplots(figsize=(12.5, 3.4) if large else (7.8, 3.15))
    ax.axis("off")
    headers = ["Dataset", "Method"] + [entry[2] for entry in columns]
    table = ax.table(cellText=cells, colLabels=headers, cellLoc="center", colLoc="center",
                     bbox=[0, 0.14, 1, 0.86], colWidths=[0.095, 0.145] + [0.1085]*7)
    table.auto_set_font_size(False)
    table.set_fontsize(13.4 if large else 7.35)
    for (row, column), cell in table.get_celld().items():
        cell.set_facecolor("white")
        cell.set_edgecolor("#C9CED3")
        cell.set_linewidth(0)
        if row == 0:
            cell.get_text().set_weight("bold")
            cell.set_height(cell.get_height()*1.45)
            cell.visible_edges = "BT"
            cell.set_linewidth(0.65)
        if column == 1 and row:
            cell.get_text().set_color(COLORS[row_keys[row-1][1]])
        if len(datasets) == 2 and row == 5:
            cell.visible_edges = "T"
            cell.set_linewidth(0.5)
    for index, (field, scope, label, higher) in enumerate(columns, 2):
        suffix = "_"+scope if scope else ""
        for dataset in datasets:
            means = [float(frame.loc[(dataset, method), field+"_mean"+suffix]) for method in METHODS]
            best = max(means) if higher else min(means)
            for row_index, (row_dataset, method) in enumerate(row_keys, 1):
                if row_dataset == dataset and abs(float(frame.loc[(dataset, method), field+"_mean"+suffix])-best) <= 1e-10:
                    table[row_index, index].get_text().set_weight("bold")
    ax.text(0, 0.025, "Mean ± sample SD across 3 seed labels. Corrupt means use equal weights for 4 types and 3 levels.",
            transform=ax.transAxes, fontsize=12 if large else 7.2, va="bottom")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.035)
    name = "table_1_key_results" if not large else f"table_1_{datasets[0]}"
    export(fig, name, audience, ["tables/key_experiment_summary.csv"])


def main():
    curves(DATASETS, "paper")
    scatter("paper")
    paired_plot(DATASETS, ("tcpt_minus_maple_new_ece_10", "tcpt_minus_maple_new_nll"), "paper")
    image_examples("paper")
    key_table(DATASETS, "paper")
    paired_plot(DATASETS, ("tcpt_minus_maple_new_ece_15", "tcpt_minus_maple_new_ece_20"), "paper", sensitivity=True)
    for dataset in DATASETS:
        curves((dataset,), "ppt")
        paired_plot((dataset,), ("tcpt_minus_maple_new_ece_10", "tcpt_minus_maple_new_nll"), "ppt")
        key_table((dataset,), "ppt")
    scatter("ppt")
    image_examples("ppt")
    record = dict(source_run="formal-v1-confirmed-01", font="Arial", colors=COLORS, line_styles=LINES,
                  method_names=NAMES, seed_information="Mean +/- sample SD for A/B, all three paired seeds and mean for C/S1",
                  units=dict(accuracy="percent", h="percent", accuracy_drop="percentage points", ece_delta="percentage points", nll_delta="nats per sample"),
                  outputs=EXPORTED)
    (OUT / "figures_manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print("Exported", len(EXPORTED), "figure files")


if __name__ == "__main__":
    main()
