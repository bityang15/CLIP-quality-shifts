import itertools
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from course_eval.common import (DATASETS, GROUPS, METHODS, REPO, classnames,
                                historical_prediction, load_predictions, new_run,
                                read_json, sample_manifest, sha256, write_json)
from course_eval.metrics import (all_metrics, compare_clean, metrics, paired_metrics,
                                 recompute_run, summarize_seed_rows)


def saved_prediction(path, logits, labels, *, dataset="dtd", seed=1, group="base", condition="clean", level=0):
    path.mkdir(parents=True)
    names = np.asarray(["first", "second"], dtype=np.str_)
    ids = np.asarray([f"test/{index}.jpg" for index in range(len(labels))], dtype=np.str_)
    with (path / "predictions.npz").open("xb") as stream:
        np.savez_compressed(stream, logits=np.asarray(logits, dtype=np.float32),
                            labels=np.asarray(labels, dtype=np.int64), image_ids=ids, classnames=names)
    write_json(path / "metadata.json", dict(dataset=dataset, method="maple", seed=seed,
               corruption=condition, level=level, candidate_group=group, sample_scope="full",
               predictions_sha256=sha256(path / "predictions.npz"), n=len(labels), classes=2,
               classnames=names.tolist(), checkpoint_sha256="unit-test-checkpoint", sample_records=[]))


def test_metrics_from_saved_logits_and_seed_first_summary(tmp_path):
    root = tmp_path / "run"
    clean = [[2, 0], [0, 2]]
    corrupted = [[0, 2], [0, 2]]
    for seed, group, condition in itertools.product((1, 2, 3), GROUPS, ("clean", "gaussian_noise")):
        path = root / "predictions" / str(seed) / group / condition
        saved_prediction(path, clean if condition == "clean" else corrupted, [0, 1], seed=seed,
                         group=group, condition=condition, level=0 if condition == "clean" else 1)
    result = recompute_run(root)
    assert len(result["per_seed"]) == 6
    row = next(row for row in result["per_seed"] if row["corruption"] == "gaussian_noise")
    assert row["metrics"]["base_accuracy"] == 50.0
    assert row["metrics"]["base_accuracy_drop_pp"] == 50.0
    assert row["metrics"]["h"] == 50.0
    assert row["metrics"]["h_drop_pp"] == 50.0
    assert result["summary"][1]["seed_count"] == 3
    assert result["summary"][1]["base_accuracy"]["std"] == 0.0
    assert result["std_ddof"] == 1


def test_sample_std_is_ddof_one_and_h_is_computed_per_seed():
    rows = [dict(dataset="dtd", method="maple", corruption="clean", level=0, seed=seed,
                 metrics={"h": value}) for seed, value in enumerate((1.0, 2.0, 3.0), 1)]
    summary = summarize_seed_rows(rows)[0]
    assert summary["h"] == {"mean": 2.0, "std": 1.0}
    assert summarize_seed_rows(rows[:1])[0]["h"]["std"] is None
    baseline = {"accuracy": 100.0, "ece_10": 0, "ece_15": 0, "ece_20": 0, "nll": 0}
    base = {**baseline, "accuracy": 25.0}
    new = {**baseline, "accuracy": 75.0}
    assert paired_metrics(base, new, baseline, baseline)["h"] == 37.5


@pytest.mark.parametrize("bins", (10, 15, 20))
def test_nll_ece_match_independent_torch_computation(bins):
    logits = np.array([[0, 0], [20, -20], [-20, 20], [0.1, 0.2]], dtype=np.float32)
    labels = np.array([0, 1, 1, 0], dtype=np.int64)
    result = metrics(logits, labels, bins=bins)
    tensor = torch.tensor(logits, dtype=torch.float64)
    nll = torch.nn.functional.cross_entropy(tensor, torch.tensor(labels)).item()
    confidence, predicted = tensor.softmax(1).max(1)
    correct = predicted == torch.tensor(labels)
    ece = 0.0
    for index in range(bins):
        mask = (confidence > index / bins) & (confidence <= (index + 1) / bins)
        if mask.any():
            ece += float(mask.double().mean() * (confidence[mask].mean() - correct[mask].double().mean()).abs())
    assert result["nll"] == pytest.approx(nll, abs=1e-12)
    assert result["ece"] == pytest.approx(ece * 100, abs=1e-12)


def test_clean_check_rejects_changed_logits_even_with_same_top1():
    reference = dict(logits=np.array([[2, 0], [0, 2]], dtype=np.float32), labels=np.array([0, 1]),
                     image_ids=np.array(["a", "b"]), classnames=np.array(["x", "y"]))
    thresholds = read_json(REPO / "course_eval" / "protocol_v1.json")["clean_thresholds"]
    assert compare_clean(reference, reference, thresholds)["passed"]
    changed = {**reference, "logits": reference["logits"] + np.float32(0.01)}
    comparison = compare_clean(changed, reference, thresholds)
    assert comparison["top1_agreement"] == 1.0
    assert not comparison["passed"]
    with pytest.raises(ValueError):
        compare_clean({**reference, "image_ids": np.array(["b", "a"])}, reference, thresholds)


def test_prediction_hash_rejects_tampering(tmp_path):
    saved_prediction(tmp_path / "saved", [[1, 0]], [0])
    load_predictions(tmp_path / "saved")
    with (tmp_path / "saved" / "predictions.npz").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_predictions(tmp_path / "saved")


def test_never_overwrites_historical_or_course_outputs(tmp_path):
    historical = tmp_path / "outputs" / "B" / "sentinel.txt"
    historical.parent.mkdir(parents=True)
    historical.write_bytes(b"historical")
    run = new_run("test-01", repo=tmp_path)
    write_json(run / "result.json", {"value": 1})
    with pytest.raises(FileExistsError):
        new_run("test-01", repo=tmp_path)
    with pytest.raises(FileExistsError):
        write_json(run / "result.json", {"value": 2})
    for invalid in ("../B", "B/overwrite", "..\\B", "/tmp/test", ""):
        with pytest.raises(ValueError):
            new_run(invalid, repo=tmp_path)
    assert historical.read_bytes() == b"historical"
    assert read_json(run / "result.json") == {"value": 1}


def test_namespace_symlink_cannot_escape(tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    outputs = tmp_path / "repo" / "outputs"
    outputs.mkdir(parents=True)
    try:
        (outputs / "course_robustness_v1").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("OS does not permit creating a test symlink")
    with pytest.raises(ValueError):
        new_run("test", repo=tmp_path / "repo")
    assert not list(outside.iterdir())


ARCHIVE_CASES = [(dataset, method, seed, group)
                 for dataset, method, seed, group in itertools.product(DATASETS, METHODS, (1, 2, 3), GROUPS)
                 if method != "clip" or seed == 1]


@pytest.mark.parametrize("dataset,method,seed,group", ARCHIVE_CASES)
def test_archived_raw_logits_recompute_independently(dataset, method, seed, group):
    arrays, metadata = load_predictions(historical_prediction(dataset, method, seed, group))
    result = all_metrics(arrays["logits"], arrays["labels"])
    assert arrays["classnames"].tolist() == classnames(dataset, group)
    assert result["accuracy"] == pytest.approx(metadata["online"]["accuracy"], abs=1e-10)
    assert result["ece_10"] == pytest.approx(metadata["online"]["ece"], abs=1e-8)
    assert result["nll"] == pytest.approx(metadata["online"]["nll"], abs=1e-10)


def test_actual_historical_exporter_on_cpu(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, str(REPO / "code" / "Dassl.pytorch"))
    sys.path.insert(0, str(REPO / "code" / "PromptSRC_expB"))
    import experiment
    from dassl.evaluation.evaluator import Classification
    monkeypatch.setattr(experiment, "ROOT", tmp_path)
    for name in ("reset_peak_memory_stats", "synchronize"):
        monkeypatch.setattr(torch.cuda, name, lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    data_root = tmp_path / "datasets"
    output = tmp_path / "new_course_output"
    manifest = tmp_path / "records" / "manifests" / "dtd" / "seed1" / "test_base.json"
    manifest.parent.mkdir(parents=True)
    write_json(manifest, [{"image_id": "a.jpg", "label": 0, "classname": "first"},
                          {"image_id": "b.jpg", "label": 1, "classname": "second"}])
    write_json(tmp_path / "records" / "data_manifest.json", {})
    (tmp_path / "weights").mkdir()
    (tmp_path / "weights" / "ViT-B-16.pt").write_bytes(b"unit-test-placeholder")
    cfg = SimpleNamespace(EXPERIMENT=SimpleNamespace(EXPORT_DIR=str(output)),
                          DATASET=SimpleNamespace(ROOT=str(data_root), SUBSAMPLE_CLASSES="base"),
                          TEST=SimpleNamespace(SPLIT="test", PER_CLASS_RESULT=False, COMPUTE_CMAT=False),
                          SEED=1)
    batch = {"img": torch.tensor([[2.0, 0.0], [0.0, 2.0]]), "label": torch.tensor([0, 1]),
             "impath": [str(data_root / "a.jpg"), str(data_root / "b.jpg")]}
    harness = SimpleNamespace(cfg=cfg, evaluator=Classification(cfg), test_loader=[batch], val_loader=None,
                              dataset_key="dtd", method="clip", experiment_checkpoint=None,
                              config_sha256="test", dm=SimpleNamespace(dataset=SimpleNamespace(
                                  classnames=["first", "second"])),
                              set_model_mode=lambda mode: None,
                              parse_batch_test=lambda value: (value["img"], value["label"]),
                              model_inference=lambda value: value)
    assert experiment.ExperimentMixin.test(harness) == 100.0
    arrays, metadata = load_predictions(output)
    assert arrays["logits"].dtype == np.float32
    assert metadata["online_offline_check"]


@pytest.mark.parametrize("dataset,method,seed,group", itertools.product(DATASETS, METHODS, (1, 2, 3), GROUPS))
def test_historical_configuration_hashes(dataset, method, seed, group, tmp_path):
    from course_eval.inference import configuration
    cfg, reference, path = configuration(dataset, method, seed, group, tmp_path / "new-output")
    assert sha256(path) == reference["config_sha256"]
    assert cfg.DATASET.SUBSAMPLE_CLASSES == group
    assert cfg.SEED == seed
    assert cfg.MODEL.BACKBONE.NAME == "ViT-B/16"


@pytest.mark.parametrize("dataset,group", itertools.product(DATASETS, GROUPS))
def test_test_manifests_are_shared_across_seeds(dataset, group):
    _, reference = sample_manifest(dataset, 1, group)
    for seed in (2, 3):
        _, actual = sample_manifest(dataset, seed, group)
        assert actual == reference


def test_formal_run_rejects_pilot_clean_report(tmp_path):
    from course_eval.__main__ import formal
    write_json(tmp_path / "clean_check.json", {"passed": True, "scope": "pilot"})
    with pytest.raises(ValueError, match="full Clean"):
        formal(SimpleNamespace(clean_run=tmp_path), tmp_path / "new-run")


def test_failed_clean_check_stops_corruption_exports(tmp_path, monkeypatch):
    import contextlib
    import course_eval.__main__ as runner
    import course_eval.inference as inference
    calls = []
    cfg = SimpleNamespace(DATALOADER=SimpleNamespace(TEST=SimpleNamespace(BATCH_SIZE=100)))

    @contextlib.contextmanager
    def fake_model(*args):
        yield SimpleNamespace(cfg=cfg)

    def fake_export(harness, output, corruption, level, **kwargs):
        calls.append(corruption)
        return dict(evaluation_seconds=1, export_wall_seconds=1, initialization_seconds=1,
                    initialization_peak_memory_gib=1, peak_memory_gib=1, peak_reserved_memory_gib=1, n=100)

    monkeypatch.setattr(runner, "cpu_tests", lambda run: None)
    monkeypatch.setattr(runner, "validate_environment", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(inference, "restored_model", fake_model)
    monkeypatch.setattr(inference, "export", fake_export)
    monkeypatch.setattr(runner, "check_export", lambda *args: {"passed": False, "max_abs_logit_error": 1})
    args = SimpleNamespace(command="pilot", datasets=["dtd"], methods=["maple"], seeds=[1],
                           device="cuda:0", data_root=None, samples=8)
    with pytest.raises(RuntimeError, match="Further inference stopped"):
        runner.gpu_evaluation(args, tmp_path)
    assert calls == ["clean"]
    assert not read_json(tmp_path / "clean_check.json")["passed"]


@pytest.mark.parametrize("seeds", [(1,), (1, 2, 3)])
def test_budget_separates_fixed_export_cost_and_averages_seeds(tmp_path, seeds):
    from course_eval.__main__ import resource_budget
    from course_eval.corruptions import SEVERITIES
    costs = []
    conditions = [("clean", 0)] + [(name, level) for name in SEVERITIES for level in (1, 2, 3)]
    for seed, (corruption, level) in itertools.product(seeds, conditions):
        n = 100 if corruption == "clean" else 8
        costs.append(dict(dataset="dtd", method="maple", group="base", seed=seed,
                          corruption=corruption, level=level, n=n, evaluation_seconds=n * 0.01,
                          export_wall_seconds=n * 0.011 + 0.3, initialization_seconds=3.0,
                          initialization_peak_memory_gib=2.0, peak_memory_gib=1.0))
    resource_budget(tmp_path, costs)
    result = read_json(tmp_path / "resource_budget.json")
    estimate = result["estimates"][0]
    assert estimate["estimated_fixed_export_seconds"] == pytest.approx(0.3)
    assert estimate["estimated_per_image_export_overhead_seconds"] == pytest.approx(0.001)
    _, rows = sample_manifest("dtd", 1, "base")
    expected = (13 * (len(rows) * 0.011 + 0.3) * 3 + 9) / 3600
    assert result["estimated_inference_hours"] == pytest.approx(expected)


def test_formal_entrypoint_pairs_clean_exports_and_all_twelve_conditions(tmp_path, monkeypatch):
    import contextlib
    import course_eval.__main__ as runner
    import course_eval.inference as inference
    from course_eval.common import source_hashes, versions
    clean = tmp_path / "clean-run"
    output = tmp_path / "formal-unit-run"
    output.mkdir()
    checks = []
    for group in GROUPS:
        source = clean / "predictions" / group / "clean"
        saved_prediction(source, [[2, 0], [0, 2]], [0, 1], group=group)
        checks.append(dict(dataset="dtd", method="maple", seed=1, group=group,
                           passed=True, prediction_directory=str(source.relative_to(clean))))
    write_json(clean / "clean_check.json", dict(passed=True, scope="full", checks=checks,
                                                sources=source_hashes(), software=versions()))
    calls = []

    @contextlib.contextmanager
    def fake_model(dataset, method, seed, group, *args):
        yield SimpleNamespace(group=group, reference={"checkpoint_sha256": "unit-test-checkpoint"})

    def fake_export(harness, destination, corruption, level, **kwargs):
        calls.append((harness.group, corruption, level))
        saved_prediction(destination, [[2, 0], [0, 2]], [0, 1], group=harness.group,
                         condition=corruption, level=level)

    monkeypatch.setattr(runner, "cpu_tests", lambda run: None)
    monkeypatch.setattr(runner, "validate_environment", lambda: None)
    monkeypatch.setattr(runner, "check_export", lambda *args: {"passed": True})
    monkeypatch.setattr(inference, "restored_model", fake_model)
    monkeypatch.setattr(inference, "export", fake_export)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    args = SimpleNamespace(clean_run=clean, datasets=["dtd"], methods=["maple"], seeds=[1],
                           device="cuda:0", data_root=None)
    runner.formal(args, output)
    assert len(calls) == 24
    result = read_json(output / "metrics.json")
    assert len(result["per_seed"]) == 13
    assert all(row["metrics"]["h"] == 100.0 for row in result["per_seed"])
    assert len(list((output / "predictions").rglob("predictions.npz"))) == 26
