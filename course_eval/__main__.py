import argparse
import gc
import itertools
import shutil
import sys
import traceback
from pathlib import Path

import numpy as np

from .common import (DATASETS, GROUPS, METHODS, REPO, SEEDS,
                     classnames, historical_prediction, load_predictions, new_run,
                     now, read_json, sample_manifest, sha256, source_hashes, versions,
                     write_json)
from .corruptions import SEVERITIES
from .metrics import all_metrics, compare_clean, recompute_run


def selection(args):
    return itertools.product(args.datasets, args.methods, args.seeds, GROUPS)


def prediction_directory(run, dataset, method, seed, group, corruption, level):
    return run / "predictions" / dataset / method / f"seed{seed}" / group / f"{corruption}_L{level}"


def subset_reference(arrays, image_ids):
    indices = {image_id: index for index, image_id in enumerate(arrays["image_ids"].tolist())}
    chosen = [indices[image_id] for image_id in image_ids]
    return {"logits": arrays["logits"][chosen], "labels": arrays["labels"][chosen],
            "image_ids": arrays["image_ids"][chosen], "classnames": arrays["classnames"]}


def check_export(directory, dataset, method, seed, group):
    current, _ = load_predictions(directory)
    historical, _ = load_predictions(historical_prediction(dataset, method, seed, group))
    reference = subset_reference(historical, current["image_ids"].tolist())
    thresholds = read_json(REPO / "course_eval" / "protocol_v1.json")["clean_thresholds"]
    return compare_clean(current, reference, thresholds)


def audit(args, run):
    rows, seen = [], set()
    for dataset, method, seed, group in selection(args):
        directory = historical_prediction(dataset, method, seed, group)
        if directory in seen:
            continue
        seen.add(directory)
        arrays, metadata = load_predictions(directory)
        path, samples = sample_manifest(dataset, seed, group)
        if arrays["image_ids"].tolist() != [row["image_id"] for row in samples]:
            raise ValueError("Historical image order differs from archived sample manifest")
        if arrays["labels"].tolist() != [row["label"] for row in samples]:
            raise ValueError("Historical labels differ from sample manifest")
        if arrays["classnames"].tolist() != classnames(dataset, group):
            raise ValueError("Historical candidate order differs from archived class manifest")
        measured = all_metrics(arrays["logits"], arrays["labels"])
        differences = {name: abs(measured[key] - metadata["online"][name])
                       for name, key in (("accuracy", "accuracy"), ("ece", "ece_10"), ("nll", "nll"))}
        if max(differences.values()) > 1e-8:
            raise ValueError("Historical online/offline metric mismatch")
        rows.append(dict(dataset=dataset, method=method, seed=metadata["seed"], group=group,
                         predictions_sha256=metadata["predictions_sha256"],
                         sample_manifest_sha256=sha256(path), metrics=measured,
                         online_metric_absolute_differences=differences))
    write_json(run / "archive_audit.json", dict(passed=True, unique_exports=len(rows), rows=rows,
                                                fresh_inference_performed=False))


def cpu_tests(run):
    import subprocess
    command = [sys.executable, "-m", "pytest", str(REPO / "course_eval" / "tests"),
               "-q", "-p", "no:cacheprovider", f"--junitxml={run / 'cpu_tests.xml'}"]
    with (run / "cpu_tests.log").open("x", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT)
    write_json(run / "cpu_tests.json", {"passed": result.returncode == 0, "command": command,
                                        "returncode": result.returncode})
    if result.returncode:
        raise RuntimeError(f"CPU tests failed. See {run / 'cpu_tests.log'}")


def gpu_evaluation(args, run):
    import torch
    from .inference import export, restored_model
    cpu_tests(run)
    validate_environment()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    checks, costs = [], []
    full = args.command == "clean-check"
    for dataset, method, seed, group in selection(args):
        output = prediction_directory(run, dataset, method, seed, group, "clean", 0)
        _, samples = sample_manifest(dataset, seed, group)
        with restored_model(dataset, method, seed, group, output, args.device) as harness:
            # Use a complete historical batch for the pilot Clean comparison.
            clean_rows = None if full else samples[:harness.cfg.DATALOADER.TEST.BATCH_SIZE]
            metadata = export(harness, output, "clean", 0, rows=clean_rows, data_root=args.data_root)
            cost = {field: metadata[field] for field in ("evaluation_seconds", "export_wall_seconds",
                    "initialization_seconds", "initialization_peak_memory_gib",
                    "peak_memory_gib", "peak_reserved_memory_gib", "n")}
            costs.append(dict(dataset=dataset, method=method, seed=seed, group=group,
                              corruption="clean", level=0, **cost))
            comparison = check_export(output, dataset, method, seed, group)
            checks.append(dict(dataset=dataset, method=method, seed=seed, group=group,
                               sample_scope="full" if full else "historical_first_batch",
                               prediction_directory=str(output.relative_to(run)), **comparison))
            print(dataset, method, seed, group, "Clean", comparison["passed"],
                  "max_error", comparison["max_abs_logit_error"], flush=True)
            if not comparison["passed"]:
                write_json(run / "clean_check.json", dict(passed=False, checks=checks,
                           thresholds_frozen=True, scope="full" if full else "pilot"))
                raise RuntimeError("Clean consistency failed. Further inference stopped")
            if not full:
                indices = np.linspace(0, len(clean_rows) - 1, min(args.samples, len(clean_rows)), dtype=int)
                selected = [clean_rows[index] for index in indices]
                for corruption, level in itertools.product(SEVERITIES, (1, 2, 3)):
                    output = prediction_directory(run, dataset, method, seed, group, corruption, level)
                    metadata = export(harness, output, corruption, level, rows=selected, data_root=args.data_root)
                    load_predictions(output)
                    cost = {field: metadata[field] for field in ("evaluation_seconds", "export_wall_seconds",
                            "initialization_seconds", "initialization_peak_memory_gib",
                            "peak_memory_gib", "peak_reserved_memory_gib", "n")}
                    costs.append(dict(dataset=dataset, method=method, seed=seed, group=group,
                                      corruption=corruption, level=level, **cost))
        del harness
        gc.collect()
        torch.cuda.empty_cache()
    report = dict(passed=True, scope="full" if full else "pilot", checks=checks,
                  thresholds_frozen=True, sources=source_hashes(), software=versions())
    write_json(run / "clean_check.json", report)
    write_json(run / "resource_measurements.json", dict(
        device=torch.cuda.get_device_name(), costs=costs,
        timing_scope="loader iteration, preprocessing, transfer, forward, GPU synchronization",
        memory_scope="torch.cuda.max_memory_allocated", measured=True,
    ))
    if not full:
        verify_shared_inputs(run)
        resource_budget(run, costs)


def verify_shared_inputs(run):
    identities = {}
    checked = 0
    for path in sorted(run.glob("predictions/**/metadata.json")):
        metadata = read_json(path)
        for row in metadata["sample_records"]:
            key = (metadata["dataset"], metadata["corruption"], metadata["level"], row["image_id"])
            signature = (row["rgb_uint8_sha256"], row["tensor_sha256"])
            if key in identities and identities[key] != signature:
                raise ValueError("Different model/seed received a different corrupted input")
            identities[key] = signature
            checked += 1
    write_json(run / "shared_inputs.json", {"passed": True, "sample_records_checked": checked,
                                            "unique_inputs": len(identities)})


def resource_budget(run, costs):
    estimates = []
    for dataset, method, group in itertools.product(DATASETS, METHODS, GROUPS):
        matching = [row for row in costs if (row["dataset"], row["method"], row["group"]) ==
                    (dataset, method, group)]
        if not matching:
            continue
        _, rows = sample_manifest(dataset, 1, group)
        conditions = {}
        for row in matching:
            conditions.setdefault((row["corruption"], row["level"]), []).append(row)
        if len(conditions) != 13:
            raise ValueError("Resource extrapolation requires Clean and all twelve pilot conditions")
        clean = conditions[("clean", 0)]
        corrupted = [row for row in matching if row["corruption"] != "clean"]
        clean_n = float(np.mean([row["n"] for row in clean]))
        corrupted_n = float(np.mean([row["n"] for row in corrupted]))
        clean_overhead = float(np.mean([row["export_wall_seconds"] - row["evaluation_seconds"] for row in clean]))
        corrupted_overhead = float(np.mean([row["export_wall_seconds"] - row["evaluation_seconds"]
                                            for row in corrupted]))
        per_image_overhead = max(0.0, (clean_overhead - corrupted_overhead) / (clean_n - corrupted_n))
        fixed_overhead = max(0.0, corrupted_overhead - per_image_overhead * corrupted_n)
        export_overhead = fixed_overhead + per_image_overhead * len(rows)
        durations = {condition: float(np.mean([row["evaluation_seconds"] / row["n"]
                                               for row in values]) * len(rows)) + export_overhead
                     for condition, values in conditions.items()}
        seconds = sum(durations.values())
        initialization = float(np.mean([row["initialization_seconds"] for row in clean]))
        estimates.append(dict(dataset=dataset, method=method, group=group, images=len(rows),
                              three_seed_seconds=seconds * 3,
                              three_seed_clean_seconds=durations[("clean", 0)] * 3,
                              three_seed_initialization_seconds=initialization * 3,
                              estimated_fixed_export_seconds=fixed_overhead,
                              estimated_per_image_export_overhead_seconds=per_image_overhead,
                              peak_memory_gib=max(row["peak_memory_gib"] for row in matching),
                              initialization_peak_memory_gib=max(row["initialization_peak_memory_gib"]
                                                                 for row in clean)))
    seconds = sum(row["three_seed_seconds"] + row["three_seed_initialization_seconds"] for row in estimates)
    clean_seconds = sum(row["three_seed_clean_seconds"] for row in estimates)
    write_json(run / "resource_budget.json", dict(
        basis="Scale loader/forward time per image. Estimate fixed and per-image export overhead from historical Clean batches and bounded corruption batches",
        estimates=estimates, estimated_inference_hours=seconds / 3600,
        estimated_additional_hours_reusing_clean=(seconds - clean_seconds) / 3600,
        planning_hours_with_2x_margin=seconds * 2 / 3600,
        includes="Measured model construction and export wall time, including checkpoint IO and output compression",
        excludes="Provisioning, dependency installation, and changes in disk contention",
        pilot_batch_note="Corrupted pilot batches contain at most 16 images. Full test batch size is 100",
    ))


def formal(args, run):
    import torch
    from .inference import export, restored_model
    clean_run = Path(args.clean_run).resolve()
    report = read_json(clean_run / "clean_check.json")
    if not report["passed"] or report["scope"] != "full":
        raise ValueError("Formal evaluation requires a passing full Clean comparison")
    if report["sources"] != source_hashes() or report["software"] != versions():
        raise ValueError("Sources or software changed since the Clean check. Repeat clean-check")
    approved = {(row["dataset"], row["method"], row["seed"], row["group"]): row
                for row in report["checks"] if row["passed"]}
    required = list(selection(args))
    if not set(required).issubset(approved):
        raise ValueError("Clean report does not cover all requested dataset/method/seed/groups")
    cpu_tests(run)
    validate_environment()
    for dataset, method, seed, group in required:
        source = clean_run / approved[(dataset, method, seed, group)]["prediction_directory"]
        comparison = check_export(source, dataset, method, seed, group)
        if not comparison["passed"]:
            raise ValueError("Clean prediction changed since its consistency check")
        arrays, metadata = load_predictions(source)
        if metadata["sample_scope"] != "full":
            raise ValueError("Clean baseline must contain the full test split")
        destination = prediction_directory(run, dataset, method, seed, group, "clean", 0)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, destination)
        with restored_model(dataset, method, seed, group, destination, args.device) as harness:
            if metadata["checkpoint_sha256"] != harness.reference["checkpoint_sha256"]:
                raise ValueError("Clean baseline checkpoint mismatch")
            for corruption, level in itertools.product(SEVERITIES, (1, 2, 3)):
                destination = prediction_directory(run, dataset, method, seed, group, corruption, level)
                export(harness, destination, corruption, level, data_root=args.data_root)
                load_predictions(destination)
        del arrays, harness
        gc.collect()
        torch.cuda.empty_cache()
    verify_shared_inputs(run)
    write_json(run / "metrics.json", recompute_run(run))


def validate_environment():
    expected = read_json(REPO / "course_eval" / "protocol_v1.json")["dependencies"]
    actual = versions()
    if not actual["python"].startswith("3.10."):
        raise ValueError("Historical inference requires Python 3.10.x")
    for name, version in expected.items():
        if name != "python" and str(actual.get(name)).split("+")[0] != version:
            raise ValueError(f"Dependency differs from V1.0 protocol: {name}")


def main():
    parser = argparse.ArgumentParser(description="Inference-only CLIP course robustness V1.0")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "test", "visualize", "pilot", "clean-check", "run", "recompute"):
        command = subparsers.add_parser(name)
        command.add_argument("--run-id", required=True)
        if name in ("audit", "pilot", "clean-check", "run"):
            command.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
            command.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
            command.add_argument("--seeds", nargs="+", type=int, choices=SEEDS,
                                 default=[1] if name == "pilot" else list(SEEDS))
        if name in ("pilot", "clean-check", "run"):
            command.add_argument("--device", default="cuda:0")
            command.add_argument("--data-root", type=Path)
        if name == "pilot":
            command.add_argument("--samples", type=int, choices=range(1, 17), default=8)
        if name == "run":
            command.add_argument("--clean-run", type=Path, required=True)
        if name == "visualize":
            command.add_argument("--data-root", type=Path, default=REPO / "datasets")
        if name == "recompute":
            command.add_argument("--prediction-run", type=Path, required=True)
    args = parser.parse_args()
    run = new_run(args.run_id)
    write_json(run / "run_manifest.json", dict(
        created_at=now(), protocol_version="1.0", command=sys.argv,
        software=versions(), sources=source_hashes(),
        protocol_sha256=sha256(REPO / "course_eval" / "protocol_v1.json"),
        datasets=getattr(args, "datasets", None), methods=getattr(args, "methods", None),
        seeds=getattr(args, "seeds", None),
    ))
    try:
        if args.command == "audit":
            audit(args, run)
        elif args.command == "test":
            cpu_tests(run)
        elif args.command == "visualize":
            from .visualize import grids
            grids(run, args.data_root)
        elif args.command in ("pilot", "clean-check"):
            gpu_evaluation(args, run)
        elif args.command == "run":
            formal(args, run)
        else:
            write_json(run / "metrics.json", recompute_run(args.prediction_run))
    except Exception as error:
        write_json(run / "failure.json", dict(type=type(error).__name__, message=str(error),
                                              traceback=traceback.format_exc(), at=now()))
        raise
    write_json(run / "completion.json", {"completed_at": now(), "command": args.command})
    print(run, flush=True)


if __name__ == "__main__":
    main()
