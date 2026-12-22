"""Use the historical FP64 metric implementation on saved raw FP32 logits."""

import importlib.util
from pathlib import Path

import numpy as np

from .common import WORK, load_predictions

_spec = importlib.util.spec_from_file_location("archived_experiment_metrics", WORK / "experiment_metrics.py")
_historical = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_historical)
metrics = _historical.metrics


def all_metrics(logits, labels):
    results = {bins: metrics(logits, labels, bins=bins) for bins in (10, 15, 20)}
    return {"accuracy": results[10]["accuracy"], "nll": results[10]["nll"],
            "ece_10": results[10]["ece"], "ece_15": results[15]["ece"],
            "ece_20": results[20]["ece"], "n": len(labels)}


def compare_clean(current, historical, thresholds):
    for name in ("image_ids", "labels", "classnames"):
        if not np.array_equal(current[name], historical[name]):
            raise ValueError(f"Clean {name} differs from historical order")
    if current["logits"].shape != historical["logits"].shape:
        raise ValueError("Clean logits shape mismatch")
    difference = np.abs(current["logits"].astype(np.float64) - historical["logits"].astype(np.float64))
    measured = all_metrics(current["logits"], current["labels"])
    reference = all_metrics(historical["logits"], historical["labels"])
    deltas = {name: abs(measured[name] - reference[name])
              for name in ("accuracy", "ece_10", "ece_15", "ece_20", "nll")}
    max_error = float(difference.max())
    agreement = float(np.mean(current["logits"].argmax(1) == historical["logits"].argmax(1)))
    passed = (max_error <= thresholds["max_abs_logit_error"]
              and agreement == thresholds["top1_agreement"]
              and deltas["accuracy"] <= thresholds["accuracy_pp"]
              and deltas["nll"] <= thresholds["nll"]
              and max(deltas[name] for name in ("ece_10", "ece_15", "ece_20")) <= thresholds["ece_pp"])
    return dict(passed=passed, n=len(difference), max_abs_logit_error=max_error,
                top1_agreement=agreement, current=measured, historical=reference,
                absolute_metric_differences=deltas, thresholds=thresholds)


def paired_metrics(base, new, clean_base, clean_new):
    def harmonic(first, second):
        return 2 * first * second / (first + second) if first + second else 0.0

    result = {}
    for group, values, baseline in (("base", base, clean_base), ("new", new, clean_new)):
        result.update({f"{group}_{name}": value for name, value in values.items() if name != "n"})
        result[f"{group}_accuracy_drop_pp"] = baseline["accuracy"] - values["accuracy"]
    result["h"] = harmonic(base["accuracy"], new["accuracy"])
    result["h_drop_pp"] = harmonic(clean_base["accuracy"], clean_new["accuracy"]) - result["h"]
    return result


def summarize_seed_rows(rows):
    grouped = {}
    for row in rows:
        key = tuple(row[field] for field in ("dataset", "method", "corruption", "level"))
        grouped.setdefault(key, []).append(row)
    summaries = []
    for key, values in sorted(grouped.items()):
        seeds = [row["seed"] for row in values]
        if len(set(seeds)) != len(seeds):
            raise ValueError("Duplicate seed in a metric group")
        result = dict(zip(("dataset", "method", "corruption", "level"), key))
        result.update(seeds=sorted(seeds), seed_count=len(values))
        for field in values[0]["metrics"]:
            samples = np.asarray([row["metrics"][field] for row in values], dtype=np.float64)
            result[field] = {"mean": float(samples.mean()),
                             "std": float(samples.std(ddof=1)) if len(samples) > 1 else None}
        summaries.append(result)
    return summaries


def recompute_run(run_directory):
    records = {}
    for path in sorted(Path(run_directory).glob("predictions/**/metadata.json")):
        arrays, metadata = load_predictions(path.parent)
        if metadata.get("sample_scope") != "full":
            raise ValueError("Aggregate metrics require full test exports")
        key = tuple(metadata[field] for field in ("dataset", "method", "seed", "corruption", "level"))
        group = metadata["candidate_group"]
        group_records = records.setdefault(key, {})
        if group in group_records:
            raise ValueError("Duplicate prediction group")
        group_records[group] = all_metrics(arrays["logits"], arrays["labels"])
        group_records[f"{group}_arrays"] = arrays
        group_records[f"{group}_checkpoint"] = metadata.get("checkpoint_sha256")
    rows = []
    for key, groups in sorted(records.items()):
        if "base" not in groups or "new" not in groups:
            raise ValueError(f"Missing paired Base/New export: {key}")
        baseline = records[(*key[:3], "clean", 0)]
        for group in ("base", "new"):
            for field in ("image_ids", "labels", "classnames"):
                if not np.array_equal(groups[f"{group}_arrays"][field], baseline[f"{group}_arrays"][field]):
                    raise ValueError(f"Corrupted {field} differs from the paired Clean export")
            if groups[f"{group}_checkpoint"] != baseline[f"{group}_checkpoint"]:
                raise ValueError("Corrupted and Clean checkpoint hashes differ")
        row = dict(zip(("dataset", "method", "seed", "corruption", "level"), key))
        row["metrics"] = paired_metrics(groups["base"], groups["new"], baseline["base"], baseline["new"])
        rows.append(row)
    if not rows:
        raise ValueError("No full prediction exports found")
    return {"per_seed": rows, "summary": summarize_seed_rows(rows), "std_ddof": 1}
