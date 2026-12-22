"""Read the frozen formal exports and generate the error-transition tables and figures."""

from dataclasses import dataclass
from itertools import product
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
RUN = "formal-v1-confirmed-01"
FORMAL = ROOT / "outputs" / "course_robustness_v1" / RUN
AUDIT = ROOT / "execution" / RUN / "audit"
PREVIOUS = ROOT / "analysis" / RUN
DATASETS = {"dtd": "DTD", "oxford_flowers": "Flowers102"}
METHODS = {"clip": "Zero-shot CLIP", "maple": "MaPLe", "tcpt": "MaPLe+TCPT", "promptsrc": "PromptSRC"}
COLORS = {"clip": "#555D66", "maple": "#0072B2", "tcpt": "#D55E00", "promptsrc": "#009E73"}
MARKERS = {"clip": "o", "maple": "s", "tcpt": "D", "promptsrc": "^"}
CORRUPTIONS = {
    "gaussian_noise": "Gaussian noise", "gaussian_blur": "Gaussian blur",
    "gamma_darkening": "Gamma darkening", "jpeg_compression": "JPEG compression",
}
GROUPS = ("base", "new")
SEEDS = (1, 2, 3)
LEVELS = (1, 2, 3)
CONDITIONS = list(product(CORRUPTIONS, LEVELS))
STATES = np.array(["CC", "CW", "WC", "WW"])
KEY = ["dataset", "method", "seed", "group", "corruption", "level"]
SUMMARY_KEY = [field for field in KEY if field != "seed"]
TOLERANCE_PP = 1e-10
CANDIDATES_PER_CONDITION = 2


@dataclass
class TestSet:
    ids: np.ndarray
    labels: np.ndarray
    classes: np.ndarray


@dataclass
class Prediction:
    top1: np.ndarray
    confidence: np.ndarray


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prediction_path(key):
    dataset, method, seed, group, corruption, level = key
    return FORMAL / "predictions" / dataset / method / f"seed{seed}" / group / f"{corruption}_L{level}" / "predictions.npz"


def formal_references():
    manifest = read_json(FORMAL / "run_manifest.json")
    protocol = read_json(ROOT / "course_eval" / "protocol_v1.json")
    for name, expected in (("datasets", list(DATASETS)), ("methods", list(METHODS)), ("seeds", list(SEEDS))):
        require(manifest[name] == expected, f"Unexpected formal {name}")
    require({name: len(values) for name, values in protocol["corruptions"].items()}
            == dict.fromkeys(CORRUPTIONS, len(LEVELS)), "Unexpected formal corruption matrix")
    require(read_json(AUDIT / "acceptance.json")["passed"], "Formal acceptance did not pass")
    inputs = read_json(AUDIT / "input_consistency.json")
    require(inputs["passed"] and inputs["cross_method_seed_mismatches"] == 0,
            "Saved input audit does not confirm identical inputs across methods and seeds")

    expected = {(*key, *condition) for key in product(DATASETS, METHODS, SEEDS, GROUPS)
                for condition in [("clean", 0), *CONDITIONS]}
    paths = {prediction_path(key) for key in expected}
    found = set((FORMAL / "predictions").rglob("*.npz"))
    require(found == paths, f"NPZ inventory mismatch: {paths - found} missing, {found - paths} extra")
    index = pd.read_csv(AUDIT / "export_validation.csv").set_index(KEY)
    require(index.index.is_unique and set(index.index) == expected, "Formal export index has unexpected keys")
    for key, path in index["predictions"].items():
        require(path == prediction_path(key).relative_to(ROOT).as_posix(), f"Unexpected indexed path: {key}")
    metrics = pd.read_csv(AUDIT / "tables" / "group_metrics_per_seed.csv").set_index(KEY)
    require(metrics.index.is_unique and set(metrics.index) == expected, "Formal per-seed metrics have unexpected keys")
    historical = pd.read_csv(PREVIOUS / "tables" / "rq2_condition_summary.csv").set_index(
        ["dataset", "method", "corruption", "level"])
    require(historical.index.is_unique, "Historical summary has duplicate keys")
    return metrics, historical


def test_sets():
    result = {}
    for dataset, group in product(DATASETS, GROUPS):
        directory = ROOT / "records" / "manifests" / dataset
        classes = read_json(directory / "classes.json")[group]
        require([row["label"] for row in classes] == list(range(len(classes))),
                f"Noncontiguous class IDs: {dataset}/{group}")
        names = np.array([row["classname"] for row in classes])
        require(len(np.unique(names)) == len(names), f"Repeated class names: {dataset}/{group}")
        samples = None
        for seed in SEEDS:
            path = directory / f"seed{seed}" / f"test_{group}.json"
            rows = sorted(read_json(path), key=lambda row: row["image_id"])
            ids = np.array([row["image_id"] for row in rows])
            labels = np.array([row["label"] for row in rows])
            require(len(ids) > 0 and len(np.unique(ids)) == len(ids), f"Empty or repeated test IDs: {path}")
            require(np.all((labels >= 0) & (labels < len(names))) and
                    np.array_equal(names[labels], [row["classname"] for row in rows]), f"Invalid labels: {path}")
            if samples is None:
                samples = TestSet(ids, labels, names)
            require(np.array_equal(ids, samples.ids) and np.array_equal(labels, samples.labels),
                    f"Evaluation sample sets differ by seed: {path}")
        result[dataset, group] = samples
    for dataset in DATASETS:
        require(not np.intersect1d(result[dataset, "base"].ids, result[dataset, "new"].ids).size,
                f"Base/New image IDs overlap: {dataset}")
    return result


def read_prediction(path, tests):
    with np.load(path, allow_pickle=False) as data:
        require({"logits", "labels", "image_ids", "classnames"}.issubset(data.files), f"Missing NPZ fields: {path}")
        logits, labels, ids, names = (data[name] for name in ("logits", "labels", "image_ids", "classnames"))
    n = len(tests.ids)
    require(logits.dtype == np.float32 and logits.shape == (n, len(tests.classes)) and np.isfinite(logits).all(),
            f"Invalid logits: {path}")
    require(ids.shape == (n,) and ids.dtype.kind == "U" and labels.shape == (n,) and labels.dtype == np.int64,
            f"Invalid ID or label array: {path}")
    require(np.array_equal(names, tests.classes), f"Class order differs from manifest: {path}")
    order = np.argsort(ids)
    require(np.array_equal(ids[order], tests.ids) and np.array_equal(labels[order], tests.labels),
            f"IDs or labels differ from the unique test manifest: {path}")
    return logits[order], ids


def classify(logits):
    top1 = logits.argmax(axis=1)
    shifted = logits.astype(np.float64) - logits.max(axis=1, keepdims=True)
    confidence = 1 / np.exp(shifted).sum(axis=1)
    return Prediction(top1, confidence)


def state_codes(clean, corrupted, labels):
    return 2 * (clean != labels).astype(np.int8) + (corrupted != labels)


def transition(clean, corrupted, labels):
    n = len(labels)
    codes = state_codes(clean, corrupted, labels)
    cc, cw, wc, ww = np.bincount(codes, minlength=4)
    top1_changed = clean != corrupted
    ww_changed = np.count_nonzero(top1_changed & (codes == 3))
    require(cc + cw + wc + ww == n and np.count_nonzero(top1_changed) == cw + wc + ww_changed,
            "Transition counts are inconsistent")
    result = {f"{name.lower()}_count": int(count) for name, count in zip(STATES, (cc, cw, wc, ww))}
    result.update({f"{name.lower()}_pct": count * 100 / n for name, count in zip(STATES, (cc, cw, wc, ww))})
    clean_accuracy = (cc + cw) * 100 / n
    corrupted_accuracy = (cc + wc) * 100 / n
    return dict(result, clean_accuracy_pct=clean_accuracy, corrupted_accuracy_pct=corrupted_accuracy,
                accuracy_drop_pp=clean_accuracy - corrupted_accuracy,
                correctness_changed_pct=(cw + wc) * 100 / n,
                top1_changed_pct=np.count_nonzero(top1_changed) * 100 / n,
                ww_top1_changed_count=ww_changed, ww_top1_changed_pct=ww_changed * 100 / n,
                ww_top1_changed_within_ww_pct=ww_changed * 100 / ww if ww else np.nan)


def build_transitions(tests, formal):
    rows, new_predictions = [], {}
    reordered_pairs = 0
    for dataset in DATASETS:
        clip_logits = {}
        for method, seed, group in product(METHODS, SEEDS, GROUPS):
            key = (dataset, method, seed, group)
            test = tests[dataset, group]
            for corruption, level in [("clean", 0), *CONDITIONS]:
                full_key = (*key, corruption, level)
                logits, original_ids = read_prediction(prediction_path(full_key), test)
                formal_row = formal.loc[full_key]
                require((formal_row["n"], formal_row["classes"]) == (len(test.ids), len(test.classes)),
                        f"Formal metrics shape mismatch: {full_key}")
                if method == "clip":
                    clip_key = (group, corruption, level)
                    if seed == 1:
                        clip_logits[clip_key] = logits
                    require(np.array_equal(logits, clip_logits[clip_key]), f"Zero-shot logits differ by seed: {full_key}")
                pred = classify(logits)
                if group == "new" and (method != "clip" or seed == 1):
                    new_predictions[dataset, method, seed, corruption, level] = pred
                if corruption == "clean":
                    clean, clean_ids, formal_clean = pred, original_ids, formal_row["accuracy"]
                    continue
                reordered_pairs += int(not np.array_equal(original_ids, clean_ids))
                values = transition(clean.top1, pred.top1, test.labels)
                formal_drop = formal_row["accuracy_drop_pp"]
                errors = {
                    "clean_accuracy_abs_error_pp": abs(values["clean_accuracy_pct"] - formal_clean),
                    "corrupted_accuracy_abs_error_pp": abs(values["corrupted_accuracy_pct"] - formal_row["accuracy"]),
                    "formal_drop_abs_error_pp": abs(values["accuracy_drop_pp"] - formal_drop),
                    "cw_minus_wc_formal_abs_error_pp": abs(values["cw_pct"] - values["wc_pct"] - formal_drop),
                    "drop_identity_abs_error_pp": abs(values["accuracy_drop_pp"] - (values["cw_pct"] - values["wc_pct"])),
                }
                require(max(errors.values()) <= TOLERANCE_PP, f"Accuracy reconciliation failed: {full_key}, {errors}")
                rows.append(dict(zip(KEY, full_key), n=len(test.ids), n_classes=len(test.classes),
                                 seed_role="deterministic_alias" if method == "clip" else "training_seed",
                                 used_in_summary=(method != "clip" or seed == 1),
                                 formal_accuracy_drop_pp=formal_drop, **values, **errors))
    return pd.DataFrame(rows), new_predictions, reordered_pairs


def summarize(per_seed, historical):
    retained = per_seed[per_seed["used_in_summary"]]
    metrics = [column for column in retained if column.endswith(("_count", "_pct"))]
    metrics.append("accuracy_drop_pp")
    grouped = retained.groupby(SUMMARY_KEY, sort=False)
    summary = grouped[["n", "n_classes"]].first()
    summary["seed_label_count"] = per_seed.groupby(SUMMARY_KEY).size()
    summary["effective_seed_count"] = grouped.size()
    summary = summary.join(grouped[metrics].mean().add_suffix("_mean"))
    summary = summary.join(grouped[metrics].std(ddof=1).add_suffix("_std"))
    max_error = 0.0
    for (dataset, method, group, corruption, level), row in summary.iterrows():
        previous = historical.loc[(dataset, method, corruption, level)]
        clean = historical.loc[(dataset, method, "clean", 0)]
        errors = [abs(row["clean_accuracy_pct_mean"] - clean[f"{group}_accuracy_mean"]),
                  abs(row["corrupted_accuracy_pct_mean"] - previous[f"{group}_accuracy_mean"]),
                  abs(row["accuracy_drop_pp_mean"] - previous[f"{group}_accuracy_drop_pp_mean"])]
        if method != "clip":
            errors.append(abs(row["accuracy_drop_pp_std"] - previous[f"{group}_accuracy_drop_pp_std"]))
        require(max(errors) <= TOLERANCE_PP, f"Historical aggregate mismatch: {row.name}")
        max_error = max(max_error, *errors)
    return summary.reset_index(), max_error


def comparison_tables(summary):
    rates = ["cw_pct_mean", "wc_pct_mean", "accuracy_drop_pp_mean"]
    severity = summary.pivot(index=["dataset", "group", "method", "corruption"], columns="level", values=rates)
    severity.columns = [f"{metric}_l{level}" for metric, level in severity.columns]
    for metric in rates[:2]:
        for start, end in ((1, 2), (2, 3), (1, 3)):
            severity[f"{metric[:2]}_l{end}_minus_l{start}_pp"] = severity[f"{metric}_l{end}"] - severity[f"{metric}_l{start}"]
    comparison = summary.pivot(index=["dataset", "group", "corruption", "level"], columns="method", values=rates)
    comparison = comparison.reindex(columns=pd.MultiIndex.from_product([rates, METHODS]))
    comparison.columns = [f"{method}_{metric}" for metric, method in comparison.columns]
    for metric, name in zip(rates, ("cw", "wc", "accuracy_drop")):
        comparison[f"tcpt_minus_maple_{name}_pp"] = comparison[f"tcpt_{metric}"] - comparison[f"maple_{metric}"]
    return severity.reset_index(), comparison.reset_index()


def build_candidates(tests, predictions):
    rows = []
    for dataset in DATASETS:
        test = tests[dataset, "new"]

        def prediction(method, seed, corruption="clean", level=0):
            return predictions[dataset, method, seed, corruption, level]

        def add_cases(group, mask, corruption, members):
            # IDs were sorted once before joining any predictions.
            for index in np.flatnonzero(mask)[:CANDIDATES_PER_CONDITION]:
                for method, seed, level in members:
                    clean = prediction(method, seed)
                    corrupted = prediction(method, seed, corruption, level)
                    label = test.labels[index]
                    state = state_codes(clean.top1[index], corrupted.top1[index], label)
                    rows.append(dict(dataset=dataset, image_id=test.ids[index], true_class=test.classes[label],
                                     candidate_group=group, method=method, seed=seed, corruption=corruption, level=level,
                                     clean_top1=test.classes[clean.top1[index]], clean_confidence=clean.confidence[index],
                                     corrupted_top1=test.classes[corrupted.top1[index]],
                                     corrupted_confidence=corrupted.confidence[index], state=STATES[state],
                                     seed_role="deterministic_alias" if method == "clip" else "training_seed"))

        for method in METHODS:
            for seed, corruption in product((1,) if method == "clip" else SEEDS, CORRUPTIONS):
                clean = prediction(method, seed).top1
                levels = np.stack([prediction(method, seed, corruption, level).top1 for level in LEVELS])
                for level, corrupted in zip(LEVELS, levels):
                    codes = state_codes(clean, corrupted, test.labels)
                    add_cases("A", codes == 1, corruption, [(method, seed, level)])
                    add_cases("B", codes == 2, corruption, [(method, seed, level)])
                add_cases("D", np.any(levels != levels[0], axis=0), corruption,
                          [(method, seed, level) for level in LEVELS])

        trained_methods = [method for method in METHODS if method != "clip"]
        for seed, (corruption, level) in product(SEEDS, CONDITIONS):
            top1 = np.stack([prediction(method, seed, corruption, level).top1 for method in trained_methods])
            add_cases("C", np.any(top1 != top1[0], axis=0), corruption,
                      [(method, seed, level) for method in trained_methods])

    # D compares levels within a case. C compares methods within a case.
    candidates = pd.DataFrame(rows)
    case_columns = ["dataset", "candidate_group", "image_id", "corruption", "seed"]
    case_keys = candidates[case_columns].copy()
    case_keys["method"] = candidates["method"].where(candidates["candidate_group"] != "C", "")
    case_keys["level"] = candidates["level"].where(candidates["candidate_group"] != "D", 0)
    ordered_keys = case_keys.drop_duplicates().sort_values(case_columns + ["method", "level"])
    case_ids = pd.Series([f"{group}-{index:04d}" for index, group in enumerate(ordered_keys["candidate_group"], 1)],
                         index=pd.MultiIndex.from_frame(ordered_keys))
    candidates.insert(1, "case_id", case_ids.loc[pd.MultiIndex.from_frame(case_keys)].to_numpy())
    sort_order = ["dataset", "candidate_group", "image_id", "case_id", "method", "level"]
    return candidates.sort_values(sort_order).reset_index(drop=True)


def render_figures(summary, candidates):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": "#182532",
                         "axes.labelcolor": "#182532", "xtick.color": "#364550", "ytick.color": "#364550",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                         "axes.edgecolor": "#aeb9c2", "svg.fonttype": "none", "svg.hashsalt": RUN})
    figure_dir = OUT / "figures"
    figure_dir.mkdir(exist_ok=True)
    new = summary.query("group == 'new'").set_index(["dataset", "method", "corruption", "level"]).sort_index()
    useful_corruptions = list(CORRUPTIONS)[:2]
    rate_titles = {"cw": "CW · correct → wrong", "wc": "WC · wrong → correct"}
    figure_note = "Error bars show ±1 sample SD (percentage points) across three training seeds. Zero-shot CLIP has one result."

    def save(fig, stem):
        fig.savefig(figure_dir / f"{stem}.png", dpi=200, facecolor="white")
        fig.savefig(figure_dir / f"{stem}.svg", facecolor="white", metadata={"Date": None})
        plt.close(fig)

    def style_axes(ax, ceiling):
        ax.set_ylim(0, ceiling)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="y", color="#e0e7ec", linewidth=0.75)
        ax.tick_params(length=3, color="#aeb9c2")

    def ceiling(frame, rate):
        means = frame[f"{rate}_pct_mean"]
        deviations = frame[f"{rate}_pct_std"].fillna(0)
        return max(1, float((means + deviations).max()) * 1.12)

    def plot_header(fig, title, subtitle, linestyle="-"):
        handles = [Line2D([], [], color=COLORS[method], marker=MARKERS[method], label=label,
                          linewidth=2, linestyle=linestyle) for method, label in METHODS.items()]
        fig.text(0.10, 0.955, title, fontsize=19, weight="bold", va="top")
        fig.text(0.10, 0.897, subtitle, fontsize=10, va="top", color="#364550")
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.09, 0.855), ncol=4, frameon=False)
        fig.text(0.10, 0.035, figure_note, fontsize=9, color="#364550")

    noise_blur = new.loc[new.index.get_level_values("corruption").isin(useful_corruptions)]
    for dataset, label in DATASETS.items():
        fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharey="row", sharex=True)
        fig.subplots_adjust(left=0.10, right=0.965, top=0.756, bottom=0.125, wspace=0.14, hspace=0.32)
        plot_header(fig, f"{label} · New-class error transitions", "Top-1 correctness across Gaussian noise and blur levels")
        for row, rate in enumerate(rate_titles):
            for column, corruption in enumerate(useful_corruptions):
                ax = axes[row, column]
                for method in METHODS:
                    data = new.loc[(dataset, method, corruption)].loc[list(LEVELS)]
                    mean, std = data[f"{rate}_pct_mean"], data[f"{rate}_pct_std"]
                    ax.errorbar(LEVELS, mean, yerr=None if method == "clip" else std, linewidth=1.65,
                                color=COLORS[method], marker=MARKERS[method], markersize=5, capsize=3)
                ax.set_title(CORRUPTIONS[corruption] if row == 0 else "", loc="left", weight="bold")
                ax.set_xticks(LEVELS, [f"L{level}" for level in LEVELS])
                ax.set_xlim(0.8, 3.2)
                if column == 0:
                    ax.set_ylabel(f"{rate_titles[rate]} (%)")
                style_axes(ax, ceiling(noise_blur, rate))
        save(fig, f"figure_1_new_noise_blur_{dataset}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharex=True, sharey="col")
    fig.subplots_adjust(left=0.10, right=0.968, top=0.764, bottom=0.144, wspace=0.17, hspace=0.31)
    plot_header(fig, "New-class error transitions at L3", "Share of each dataset's New test images (%)", linestyle="none")
    severe = new.xs(3, level="level")
    categories = np.arange(len(CORRUPTIONS))
    for row, (dataset, label) in enumerate(DATASETS.items()):
        for column, rate in enumerate(rate_titles):
            ax = axes[row, column]
            for index, method in enumerate(METHODS):
                data = severe.loc[(dataset, method)].loc[list(CORRUPTIONS)]
                mean, std = data[f"{rate}_pct_mean"], data[f"{rate}_pct_std"]
                ax.errorbar(categories + (index - 1.5) * 0.17, mean, yerr=None if method == "clip" else std,
                            fmt=MARKERS[method], color=COLORS[method], markersize=6, elinewidth=1.4, capsize=3)
            if row == 0:
                ax.set_title(rate_titles[rate], loc="left", weight="bold")
            if column == 0:
                ax.set_ylabel(label, weight="bold")
            ax.set_xticks(categories, ["Gaussian\nnoise", "Gaussian\nblur", "Gamma\ndarkening", "JPEG\ncompression"])
            style_axes(ax, ceiling(severe, rate))
    save(fig, "figure_2_new_l3_cw_wc")

    fig, axes = plt.subplots(2, 1, figsize=(14.6, 7.6))
    fig.subplots_adjust(left=0.045, right=0.955, top=0.824, bottom=0.095, hspace=0.35)
    fig.text(0.045, 0.958, "New-class candidate predictions", fontsize=20, weight="bold", va="top")
    fig.text(0.045, 0.908, "A  Correct → wrong     B  Wrong → correct     C  Methods disagree     D  Top-1 differs across levels",
             fontsize=10.5, va="top")
    for (dataset, label), ax in zip(DATASETS.items(), axes):
        ax.set_axis_off()
        ax.set_title(label, loc="left", fontsize=14, weight="bold", pad=6)
        subset = candidates[candidates["dataset"] == dataset]
        first_cases = subset.groupby("candidate_group", sort=False)["case_id"].first()
        subset = subset[subset["case_id"].isin(first_cases)]
        rows = []
        for row in subset.itertuples(index=False):
            seed = "fixed" if row.method == "clip" else f"s{row.seed}"
            rows.append([row.candidate_group, Path(row.image_id).name, row.true_class,
                         f"{METHODS[row.method]} ({seed})", f"{CORRUPTIONS[row.corruption]} L{row.level}",
                         f"{row.clean_top1} ({row.clean_confidence:.1%})",
                         f"{row.corrupted_top1} ({row.corrupted_confidence:.1%})", row.state])
        table = ax.table(cellText=rows, colLabels=["Group", "File name", "True class", "Method (seed)", "Corruption",
                                                  "Clean Top-1 (%)", "Corrupted Top-1 (%)", "State"],
                         colWidths=[0.051, 0.135, 0.135, 0.151, 0.146, 0.164, 0.168, 0.050],
                         cellLoc="left", colLoc="left", bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        for (i, column), cell in table.get_celld().items():
            cell.set_edgecolor("white")
            cell.PAD = 0.05
            if i == 0:
                cell.set_facecolor("#e4ebf0")
                cell.get_text().set_weight("bold")
            else:
                cell.set_facecolor("#f3f6f8" if rows[i - 1][0] in ("A", "C") else "#ffffff")
                if column == 3:
                    cell.get_text().set_color(COLORS[subset.iloc[i - 1]["method"]])
    fig.text(0.045, 0.045, "First case in each dataset and group in sample_candidates.csv. Values in parentheses are temperature-1 softmax confidence.",
             fontsize=9, color="#364550")
    save(fig, "figure_3_new_candidate_predictions")


def main():
    formal, historical = formal_references()
    tests = test_sets()
    per_seed, new_predictions, reordered_pairs = build_transitions(tests, formal)
    summary, summary_error = summarize(per_seed, historical)
    severity, comparison = comparison_tables(summary)
    candidates = build_candidates(tests, new_predictions)
    zero_shot = per_seed.query("method == 'clip' and used_in_summary").drop(columns=["seed", "used_in_summary"])
    zero_shot["effective_prediction_count"] = 1
    zero_shot["verified_seed_labels"] = "/".join(map(str, SEEDS))
    tables = {"transition_per_seed": per_seed, "transition_summary": summary, "severity_cw_wc": severity,
              "method_comparison": comparison, "zero_shot_deterministic": zero_shot, "sample_candidates": candidates}
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig", float_format="%.17g")
        print(f"{name}: {len(table)} rows")
    with tempfile.TemporaryDirectory(prefix="clip-transition-mpl-") as cache:
        # Avoid writing a font cache inside the source tree or user profile.
        os.environ.setdefault("MPLCONFIGDIR", cache)
        render_figures(summary, candidates)
    print(f"Checked {len(formal)} NPZ files and {per_seed['n'].sum()} image pairs. Row order differed in {reordered_pairs} condition pairs.")
    print(per_seed.filter(like="abs_error_pp").max().to_string())
    print(f"Max historical aggregate difference: {summary_error:.3g} pp")
    print("Candidates by dataset and category:")
    print(candidates.groupby(["dataset", "candidate_group"])["case_id"].agg(["size", "nunique"]).to_string())


if __name__ == "__main__":
    main()
