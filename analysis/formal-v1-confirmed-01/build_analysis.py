"""Reproducible descriptive analysis of the accepted formal experiment."""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
AUDIT = ROOT / "execution/formal-v1-confirmed-01/audit"
RUN = ROOT / "outputs/course_robustness_v1/formal-v1-confirmed-01"
TABLES = OUT / "tables"
DATASETS = ("dtd", "oxford_flowers")
METHODS = ("clip", "maple", "tcpt", "promptsrc")
CORRUPTIONS = ("gaussian_noise", "gaussian_blur", "gamma_darkening", "jpeg_compression")
SEEDS = (1, 2, 3)
ZERO_TOLERANCE = 1e-10
METRICS = (
    "base_accuracy", "new_accuracy", "h", "base_accuracy_drop_pp", "new_accuracy_drop_pp", "h_drop_pp",
    "base_ece_10", "base_ece_15", "base_ece_20", "base_nll",
    "new_ece_10", "new_ece_15", "new_ece_20", "new_nll",
)
IDENTITY = ["dataset", "method", "seed", "corruption", "level"]


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_csv(name, frame):
    frame.to_csv(TABLES / name, index=False, encoding="utf-8", float_format="%.17g")


def sign(value):
    if abs(value) <= ZERO_TOLERANCE:
        return 0
    return 1 if value > 0 else -1


def source_rows(frame):
    return ",".join(str(value) for value in sorted(frame["source_row"].tolist()))


def statistics(frame, keys, fields):
    records = []
    for identity, group in frame.groupby(keys, sort=True):
        identity = identity if isinstance(identity, tuple) else (identity,)
        row = dict(zip(keys, identity))
        row["n_seeds"] = int(group["seed"].nunique())
        for field in fields:
            row[field + "_mean"] = float(group[field].mean())
            row[field + "_std"] = float(group[field].std(ddof=1))
        if "source_row" in group:
            row["formal_source_rows"] = source_rows(group)
        records.append(row)
    return pd.DataFrame(records)


def ranks(frame, keys):
    result = []
    preferences = {"new_accuracy_mean": True, "h_mean": True,
                   "new_accuracy_drop_pp_mean": False, "h_drop_pp_mean": False}
    for identity, group in frame.groupby(keys, sort=True):
        identity = identity if isinstance(identity, tuple) else (identity,)
        for field, higher in preferences.items():
            values = group.set_index("method")[field].to_dict()
            rank_map = {}
            for method in METHODS:
                if higher:
                    rank = 1 + sum(value > values[method] + ZERO_TOLERANCE for value in values.values())
                else:
                    rank = 1 + sum(value < values[method] - ZERO_TOLERANCE for value in values.values())
                rank_map[method] = rank
            ranking = " > ".join(" = ".join(method for method in METHODS if rank_map[method] == rank)
                                 for rank in sorted(set(rank_map.values())))
            for method in METHODS:
                result.append({**dict(zip(keys, identity)), "metric": field,
                               "higher_is_better": higher, "method": method,
                               "value": values[method], "rank": rank_map[method], "ordered_methods": ranking})
    return pd.DataFrame(result)


def main():
    TABLES.mkdir(exist_ok=True)
    snapshot = {path.relative_to(ROOT).as_posix(): file_hash(path)
                for base in (AUDIT, RUN) for path in sorted(base.rglob("*")) if path.is_file()}
    snapshot_path = OUT / "formal_source_hashes_before.json"
    if snapshot_path.exists():
        assert json.loads(snapshot_path.read_text(encoding="utf-8")) == snapshot, "Formal source changed"
    else:
        save_json(snapshot_path, snapshot)

    def read(name):
        frame = pd.read_csv(AUDIT / "tables" / name)
        frame["source_row"] = np.arange(len(frame)) + 2
        return frame

    summary = read("clean_corrupted_metrics_summary.csv")
    strength = read("corruption_strength_base_new_h.csv")
    seed = read("base_new_h_metrics_per_seed.csv")
    paired = read("maple_tcpt_paired_per_seed.csv")
    conditions = [("clean", 0)] + list(itertools.product(CORRUPTIONS, (1, 2, 3)))
    expected = set(itertools.product(DATASETS, METHODS, SEEDS, conditions))
    expected = {(*key[:3], *key[3]) for key in expected}
    assert set(seed[IDENTITY].itertuples(index=False, name=None)) == expected
    assert not seed.duplicated(IDENTITY).any() and len(seed) == 312
    assert len(summary) == 104 and len(strength) == 96 and len(paired) == 78
    assert seed[list(METRICS)].notna().all().all()
    recalculated = statistics(seed, ["dataset", "method", "corruption", "level"], METRICS)
    aligned = summary.merge(recalculated, on=["dataset", "method", "corruption", "level"], suffixes=("_formal", "_check"), validate="one_to_one")
    maximum_summary_error = 0.0
    for metric in METRICS:
        for statistic in ("mean", "std"):
            name = metric + "_" + statistic
            error = np.max(np.abs(aligned[name + "_formal"] - aligned[name + "_check"]))
            maximum_summary_error = max(maximum_summary_error, float(error))
            assert error < 1e-10, name

    seed_lookup = seed.set_index(IDENTITY)
    for row in paired.itertuples(index=False):
        key = (row.dataset, row.seed, row.corruption, row.level)
        maple = seed_lookup.loc[(key[0], "maple", *key[1:])]
        tcpt = seed_lookup.loc[(key[0], "tcpt", *key[1:])]
        for metric in METRICS:
            assert abs(getattr(row, "tcpt_minus_maple_" + metric) - (tcpt[metric] - maple[metric])) < 1e-10

    clean = seed[seed.corruption == "clean"].copy()
    clean_summary = statistics(clean, ["dataset", "method"], METRICS)
    reference = clean[clean.method == "clip"].set_index(["dataset", "seed"])
    clean_delta = clean[["dataset", "method", "seed", "source_row"]].copy()
    for metric in ("base_accuracy", "new_accuracy", "h"):
        clean_delta[metric] = clean[metric]
        clean_delta[metric + "_minus_clip"] = [row[metric] - reference.loc[(row.dataset, row.seed), metric]
                                                for _, row in clean.iterrows()]
    clean_delta_summary = statistics(clean_delta, ["dataset", "method"], [field + "_minus_clip" for field in ("base_accuracy", "new_accuracy", "h")])
    clean_summary = clean_summary.merge(clean_delta_summary.drop(columns=["n_seeds", "formal_source_rows"]), on=["dataset", "method"])
    save_csv("rq1_clean_results.csv", clean_summary)
    save_csv("rq1_clean_seed_differences_vs_clip.csv", clean_delta)

    corrupted = seed[seed.corruption != "clean"].copy()
    assert (corrupted.groupby(["dataset", "method", "seed", "corruption"]).size() == 3).all()
    assert (corrupted.groupby(["dataset", "method", "seed"]).size() == 12).all()
    type_seed = corrupted.groupby(["dataset", "method", "seed", "corruption"], as_index=False)[list(METRICS)].mean()
    type_seed["n_levels"] = 3
    type_summary = statistics(type_seed, ["dataset", "method", "corruption"], METRICS)
    average_seed = type_seed.groupby(["dataset", "method", "seed"], as_index=False)[list(METRICS)].mean()
    average_seed["n_types"] = 4
    average_seed["n_conditions"] = 12
    direct = corrupted.groupby(["dataset", "method", "seed"], as_index=False)[list(METRICS)].mean()
    assert np.allclose(average_seed[list(METRICS)], direct[list(METRICS)], atol=1e-12, rtol=0)
    average_summary = statistics(average_seed, ["dataset", "method"], METRICS)
    save_csv("rq2_corruption_type_per_seed.csv", type_seed)
    save_csv("rq2_corruption_type_summary.csv", type_summary)
    save_csv("rq2_equal_weight_average_per_seed.csv", average_seed)
    save_csv("rq2_equal_weight_average_summary.csv", average_summary)
    save_csv("rq2_condition_summary.csv", summary)
    condition_ranks = ranks(summary, ["dataset", "corruption", "level"])
    type_ranks = ranks(type_summary, ["dataset", "corruption"])
    average_ranks = ranks(average_summary, ["dataset"])
    save_csv("rq2_condition_rankings.csv", condition_ranks)
    save_csv("rq2_type_rankings.csv", type_ranks)
    save_csv("rq2_average_rankings.csv", average_ranks)

    transitions = []
    indexed_summary = summary.set_index(["dataset", "method", "corruption", "level"])
    for dataset, method, corruption, metric in itertools.product(DATASETS, METHODS, CORRUPTIONS, ("new_accuracy", "h")):
        rows = [indexed_summary.loc[(dataset, method, "clean", 0)]] + [indexed_summary.loc[(dataset, method, corruption, level)] for level in (1, 2, 3)]
        for level in (1, 2, 3):
            difference = float(rows[level][metric + "_mean"] - rows[level - 1][metric + "_mean"])
            transitions.append(dict(dataset=dataset, method=method, corruption=corruption, metric=metric,
                                    from_level=level - 1, to_level=level, difference_pp=difference,
                                    direction="increase" if sign(difference) > 0 else "decrease" if sign(difference) < 0 else "tie"))
    transitions = pd.DataFrame(transitions)
    save_csv("rq2_severity_transitions.csv", transitions)
    negative = summary[(summary.corruption != "clean") & ((summary.new_accuracy_drop_pp_mean < -ZERO_TOLERANCE) | (summary.h_drop_pp_mean < -ZERO_TOLERANCE))]
    save_csv("rq2_negative_drop_conditions.csv", negative)

    paired_fields = ["tcpt_minus_maple_" + field for field in ("new_accuracy", "h", "new_ece_10", "new_ece_15", "new_ece_20", "new_nll")]
    paired_summary = statistics(paired, ["dataset", "corruption", "level"], paired_fields)
    for field in paired_fields:
        counts = []
        for key, group in paired.groupby(["dataset", "corruption", "level"], sort=True):
            signs = [sign(value) for value in group[field]]
            counts.append({"dataset": key[0], "corruption": key[1], "level": key[2],
                           field + "_negative_seeds": signs.count(-1), field + "_positive_seeds": signs.count(1),
                           field + "_zero_seeds": signs.count(0),
                           field + "_seed_values": ", ".join(f"s{int(row.seed)}={getattr(row, field):+.9g}" for row in group.itertuples())})
        paired_summary = paired_summary.merge(pd.DataFrame(counts), on=["dataset", "corruption", "level"])
    paired_average_seed = paired[paired.corruption != "clean"].groupby(["dataset", "seed"], as_index=False)[paired_fields].mean()
    paired_average_summary = statistics(paired_average_seed, ["dataset"], paired_fields)
    paired_type_seed = paired[paired.corruption != "clean"].groupby(["dataset", "seed", "corruption"], as_index=False)[paired_fields].mean()
    paired_type_summary = statistics(paired_type_seed, ["dataset", "corruption"], paired_fields)
    save_csv("rq3_paired_condition_per_seed.csv", paired)
    save_csv("rq3_paired_condition_summary.csv", paired_summary)
    save_csv("rq3_paired_type_per_seed.csv", paired_type_seed)
    save_csv("rq3_paired_type_summary.csv", paired_type_summary)
    save_csv("rq3_paired_average_per_seed.csv", paired_average_seed)
    save_csv("rq3_paired_average_summary.csv", paired_average_summary)

    sensitivity = []
    for row in paired.itertuples(index=False):
        values = [getattr(row, f"tcpt_minus_maple_new_ece_{bins}") for bins in (10, 15, 20)]
        signs = [sign(value) for value in values]
        sensitivity.append(dict(dataset=row.dataset, seed=row.seed, corruption=row.corruption, level=row.level,
                                delta_ece_10_pp=values[0], delta_ece_15_pp=values[1], delta_ece_20_pp=values[2],
                                sign_10=signs[0], sign_15=signs[1], sign_20=signs[2],
                                direction_changes_across_bins=len(set(signs)) > 1, formal_paired_source_row=row.source_row))
    sensitivity = pd.DataFrame(sensitivity)
    mean_sensitivity = []
    for row in paired_summary.itertuples(index=False):
        values = [getattr(row, f"tcpt_minus_maple_new_ece_{bins}_mean") for bins in (10, 15, 20)]
        signs = [sign(value) for value in values]
        mean_sensitivity.append(dict(dataset=row.dataset, corruption=row.corruption, level=row.level,
                                     delta_ece_10_pp=values[0], delta_ece_15_pp=values[1], delta_ece_20_pp=values[2],
                                     direction_changes_across_bins=len(set(signs)) > 1))
    save_csv("rq3_binning_sensitivity_per_seed.csv", sensitivity)
    save_csv("rq3_binning_sensitivity_mean.csv", pd.DataFrame(mean_sensitivity))

    key = clean_summary[["dataset", "method"] + [field + suffix for field in ("base_accuracy", "new_accuracy", "h") for suffix in ("_mean", "_std")]].merge(
        average_summary, on=["dataset", "method"], suffixes=("_clean", "_corrupted"))
    save_csv("key_experiment_summary.csv", key)
    scatter = clean[["dataset", "method", "seed", "new_accuracy"]].merge(
        average_seed[["dataset", "method", "seed", "new_accuracy", "new_accuracy_drop_pp"]],
        on=["dataset", "method", "seed"], suffixes=("_clean", "_corrupted"))
    save_csv("figure_B_scatter_per_seed.csv", scatter)
    curve_rows = []
    for dataset, method, corruption, training_seed in itertools.product(DATASETS, METHODS, CORRUPTIONS, SEEDS):
        for level in (0, 1, 2, 3):
            data_corruption = "clean" if level == 0 else corruption
            row = seed_lookup.loc[(dataset, method, training_seed, data_corruption, level)]
            curve_rows.append(dict(dataset=dataset, method=method, seed=training_seed, panel_corruption=corruption,
                                   data_corruption=data_corruption, level=level, new_accuracy=row.new_accuracy,
                                   formal_source_row=int(row.source_row)))
    save_csv("figure_A_curve_per_seed.csv", pd.DataFrame(curve_rows))

    facts = dict(
        source_run="formal-v1-confirmed-01", source_summary_rows=104, source_per_seed_rows=312, source_paired_rows=78,
        maximum_summary_recalculation_error=maximum_summary_error,
        aggregation="Within each seed, average three levels per type, then average four types with weight 1/4. Summarize seeds with ddof=1.",
        sign_and_ranking_numerical_zero_tolerance_pp=ZERO_TOLERANCE,
        descriptive_seed_count=3, uncertainty="Sample standard deviation across the three seed-level results",
        zero_shot="The frozen zero-shot model is evaluated under the three protocol seed labels; repeated values do not constitute independently trained models.",
        tests="Descriptive comparisons only",
        increasing_severity_transitions=transitions[transitions.direction == "increase"].to_dict("records"),
        negative_drop_condition_count=len(negative),
        ece_seed_bin_sign_changes=int(sensitivity.direction_changes_across_bins.sum()),
        ece_mean_bin_sign_changes=int(pd.DataFrame(mean_sensitivity).direction_changes_across_bins.sum()),
    )
    save_json(OUT / "analysis_facts.json", facts)
    print("CLEAN")
    print(clean_summary[["dataset", "method", "base_accuracy_mean", "new_accuracy_mean", "h_mean", "new_accuracy_minus_clip_mean"]].to_string(index=False))
    print("AVERAGE CORRUPTION")
    print(average_summary[["dataset", "method", "new_accuracy_mean", "h_mean", "new_accuracy_drop_pp_mean", "h_drop_pp_mean", "new_ece_10_mean", "new_nll_mean"]].to_string(index=False))
    print("CALIBRATION PAIRS BY CONDITION")
    print(paired_summary[["dataset", "corruption", "level"] + [field + "_mean" for field in paired_fields]].to_string(index=False))
    print("BINNING", facts["ece_seed_bin_sign_changes"], facts["ece_mean_bin_sign_changes"])
    print("NONMONOTONIC TRANSITIONS", len(facts["increasing_severity_transitions"]))
    print("NEGATIVE DROPS", len(negative))


if __name__ == "__main__":
    main()
