"""Independently validate report data and source integrity without model inference."""

from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import itertools
import json
import math
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import xml.etree.ElementTree as ElementTree

import numpy as np
from PIL import Image
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
TABLES = OUT / "tables"
AUDIT = ROOT / "execution/formal-v1-confirmed-01/audit"
RUN = ROOT / "outputs/course_robustness_v1/formal-v1-confirmed-01"
DATASETS = ("dtd", "oxford_flowers")
METHODS = ("clip", "maple", "tcpt", "promptsrc")
TYPES = ("gaussian_noise", "gaussian_blur", "gamma_darkening", "jpeg_compression")
METRICS = ("base_accuracy", "base_nll", "base_ece_10", "base_ece_15", "base_ece_20", "base_accuracy_drop_pp",
           "new_accuracy", "new_nll", "new_ece_10", "new_ece_15", "new_ece_20", "new_accuracy_drop_pp", "h", "h_drop_pp")
PAIR_METRICS = ("new_accuracy", "h", "new_ece_10", "new_ece_15", "new_ece_20", "new_nll")
MAXIMUM_ERRORS = defaultdict(float)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, record):
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def identity(row, fields):
    return tuple(str(row[field]) for field in fields)


def numeric_match(actual, expected, check, tolerance=1e-10):
    actual, expected = float(actual), float(expected)
    assert math.isfinite(actual) and math.isfinite(expected), check
    difference = abs(actual-expected)
    MAXIMUM_ERRORS[check] = max(MAXIMUM_ERRORS[check], difference)
    assert difference <= tolerance, (check, actual, expected)


def grouped(rows, fields):
    result = defaultdict(list)
    for row in rows:
        result[identity(row, fields)].append(row)
    return result


def check_statistics(rows, derived_name, fields, metrics):
    groups = grouped(rows, fields)
    saved = read_csv(TABLES / derived_name)
    assert set(groups) == {identity(row, fields) for row in saved}
    for row in saved:
        group = groups[identity(row, fields)]
        assert len(group) == 3
        for metric in metrics:
            values = [float(sample[metric]) for sample in group]
            numeric_match(row[metric+"_mean"], statistics.mean(values), derived_name)
            numeric_match(row[metric+"_std"], statistics.stdev(values), derived_name)


def main():
    before = read_json(OUT / "formal_source_hashes_before.json")
    after = {path.relative_to(ROOT).as_posix(): sha256(path)
             for directory in (AUDIT, RUN) for path in sorted(directory.rglob("*")) if path.is_file()}
    assert before == after, "Accepted formal data changed"
    save_json(OUT / "formal_source_hashes_after.json", after)
    acceptance = read_json(AUDIT / "acceptance.json")
    assert acceptance["passed"]
    assert sha256(AUDIT / "verification_report.json") == acceptance["verification_report_sha256"]
    assert sha256(AUDIT / "independent_metrics.json") == acceptance["independent_metrics_sha256"]

    source = read_csv(AUDIT / "tables/base_new_h_metrics_per_seed.csv")
    conditions = [("clean", 0)] + list(itertools.product(TYPES, (1, 2, 3)))
    fields = ("dataset", "method", "seed", "corruption", "level")
    expected = {(dataset, method, str(seed), corruption, str(level))
                for dataset, method, seed, (corruption, level) in itertools.product(DATASETS, METHODS, (1, 2, 3), conditions)}
    lookup = {identity(row, fields): row for row in source}
    assert len(source) == len(lookup) == 312 and set(lookup) == expected
    independent = read_json(AUDIT / "independent_metrics.json")["per_seed"]
    assert len(independent) == 312
    for row in independent:
        saved = lookup[identity(row, fields)]
        for metric in METRICS:
            numeric_match(saved[metric], row["metrics"][metric], "accepted_independent_metrics")
    for row in source:
        key = identity(row, fields)
        clean = lookup[(*key[:3], "clean", "0")]
        base, new = float(row["base_accuracy"]), float(row["new_accuracy"])
        numeric_match(row["h"], 2*base*new/(base+new), "per_seed_h")
        for metric, drop in (("base_accuracy", "base_accuracy_drop_pp"), ("new_accuracy", "new_accuracy_drop_pp"), ("h", "h_drop_pp")):
            numeric_match(row[drop], float(clean[metric])-float(row[metric]), "per_seed_clean_drop")

    check_statistics(source, "rq2_condition_summary.csv", ("dataset", "method", "corruption", "level"), METRICS)
    check_statistics([row for row in source if row["corruption"] == "clean"], "rq1_clean_results.csv", ("dataset", "method"), METRICS)
    for row in read_csv(AUDIT / "tables/corruption_strength_base_new_h.csv"):
        group = [sample for sample in source if identity(sample, ("dataset", "method", "corruption", "level")) == identity(row, ("dataset", "method", "corruption", "level"))]
        for metric in ("base_accuracy", "new_accuracy", "h", "base_accuracy_drop_pp", "new_accuracy_drop_pp", "h_drop_pp"):
            values = [float(sample[metric]) for sample in group]
            numeric_match(row[metric+"_mean"], statistics.mean(values), "formal_strength_table")
            numeric_match(row[metric+"_std"], statistics.stdev(values), "formal_strength_table")

    corrupted = [row for row in source if row["corruption"] != "clean"]
    type_seed = read_csv(TABLES / "rq2_corruption_type_per_seed.csv")
    groups = grouped(corrupted, ("dataset", "method", "seed", "corruption"))
    assert len(type_seed) == len(groups) == 96
    for row in type_seed:
        group = groups[identity(row, ("dataset", "method", "seed", "corruption"))]
        assert len(group) == 3
        for metric in METRICS:
            numeric_match(row[metric], statistics.mean(float(sample[metric]) for sample in group), "within_seed_three_levels")
    average_seed = read_csv(TABLES / "rq2_equal_weight_average_per_seed.csv")
    type_groups = grouped(type_seed, ("dataset", "method", "seed"))
    assert len(average_seed) == len(type_groups) == 24
    for row in average_seed:
        group = type_groups[identity(row, ("dataset", "method", "seed"))]
        assert len(group) == 4
        for metric in METRICS:
            numeric_match(row[metric], statistics.mean(float(sample[metric]) for sample in group), "within_seed_four_types")
    check_statistics(type_seed, "rq2_corruption_type_summary.csv", ("dataset", "method", "corruption"), METRICS)
    check_statistics(average_seed, "rq2_equal_weight_average_summary.csv", ("dataset", "method"), METRICS)
    clean_summary = {identity(row, ("dataset", "method")): row for row in read_csv(TABLES / "rq1_clean_results.csv")}
    average_summary = {identity(row, ("dataset", "method")): row for row in read_csv(TABLES / "rq2_equal_weight_average_summary.csv")}
    key_rows = read_csv(TABLES / "key_experiment_summary.csv")
    assert len(key_rows) == 8
    for row in key_rows:
        key = identity(row, ("dataset", "method"))
        for metric in ("base_accuracy", "new_accuracy", "h"):
            for statistic in ("mean", "std"):
                numeric_match(row[f"{metric}_{statistic}_clean"], clean_summary[key][f"{metric}_{statistic}"], "table_1_clean")
                numeric_match(row[f"{metric}_{statistic}_corrupted"], average_summary[key][f"{metric}_{statistic}"], "table_1_corrupted")
        for metric in ("new_accuracy_drop_pp", "h_drop_pp"):
            for statistic in ("mean", "std"):
                numeric_match(row[f"{metric}_{statistic}"], average_summary[key][f"{metric}_{statistic}"], "table_1_drop")

    for filename, group_fields in (("rq2_condition_rankings.csv", ("dataset", "corruption", "level", "metric")),
                                   ("rq2_type_rankings.csv", ("dataset", "corruption", "metric")),
                                   ("rq2_average_rankings.csv", ("dataset", "metric"))):
        for group in grouped(read_csv(TABLES / filename), group_fields).values():
            assert len(group) == 4
            for row in group:
                value = float(row["value"])
                if row["higher_is_better"] == "True":
                    rank = 1+sum(float(other["value"]) > value+1e-10 for other in group)
                else:
                    rank = 1+sum(float(other["value"]) < value-1e-10 for other in group)
                assert int(row["rank"]) == rank

    pairs = read_csv(TABLES / "rq3_paired_condition_per_seed.csv")
    source_pairs = read_csv(AUDIT / "tables/maple_tcpt_paired_per_seed.csv")
    assert len(pairs) == len(source_pairs) == 78
    pair_fields = ["tcpt_minus_maple_"+field for field in PAIR_METRICS]
    for row, original in zip(pairs, source_pairs):
        assert identity(row, ("dataset", "seed", "corruption", "level")) == identity(original, ("dataset", "seed", "corruption", "level"))
        for metric in PAIR_METRICS:
            maple = lookup[(row["dataset"], "maple", row["seed"], row["corruption"], row["level"])]
            tcpt = lookup[(row["dataset"], "tcpt", row["seed"], row["corruption"], row["level"])]
            name = "tcpt_minus_maple_"+metric
            numeric_match(row[name], float(tcpt[metric])-float(maple[metric]), "paired_same_seed_difference")
            numeric_match(row[name], original[name], "paired_formal_copy")
    check_statistics(pairs, "rq3_paired_condition_summary.csv", ("dataset", "corruption", "level"), pair_fields)
    paired_summary = read_csv(TABLES / "rq3_paired_condition_summary.csv")
    descriptive_counts = {}
    for dataset in DATASETS:
        subset = [row for row in paired_summary if row["dataset"] == dataset]
        counts = {}
        for metric in ("new_ece_10", "new_nll", "new_accuracy", "h"):
            field = "tcpt_minus_maple_"+metric
            counts[metric+"_negative_mean_conditions"] = sum(float(row[field+"_mean"]) < -1e-10 for row in subset)
            counts[metric+"_positive_mean_conditions"] = sum(float(row[field+"_mean"]) > 1e-10 for row in subset)
            counts[metric+"_mixed_seed_conditions"] = sum(int(row[field+"_negative_seeds"]) > 0 and int(row[field+"_positive_seeds"]) > 0 for row in subset)
        descriptive_counts[dataset] = counts
    assert descriptive_counts["dtd"]["new_accuracy_positive_mean_conditions"] == 11
    assert descriptive_counts["dtd"]["new_ece_10_mixed_seed_conditions"] == 9
    assert descriptive_counts["dtd"]["new_nll_mixed_seed_conditions"] == 12
    assert descriptive_counts["oxford_flowers"]["new_accuracy_positive_mean_conditions"] == 12
    assert descriptive_counts["oxford_flowers"]["new_accuracy_negative_mean_conditions"] == 1
    assert descriptive_counts["oxford_flowers"]["new_ece_10_mixed_seed_conditions"] == 11
    assert descriptive_counts["oxford_flowers"]["new_nll_mixed_seed_conditions"] == 13
    flower_jpeg3 = next(row for row in paired_summary if identity(row, ("dataset", "corruption", "level")) == ("oxford_flowers", "jpeg_compression", "3"))
    assert float(flower_jpeg3["tcpt_minus_maple_new_accuracy_mean"]) < 0

    transitions = read_csv(TABLES / "rq2_severity_transitions.csv")
    increasing = [row for row in transitions if row["direction"] == "increase"]
    within_corruption = [row for row in transitions if row["from_level"] != "0"]
    assert len(transitions) == 192 and len(within_corruption) == 128 and len(increasing) == 4
    assert all(float(row["difference_pp"]) <= 1e-10 for row in within_corruption)
    assert all(row["corruption"] == "gamma_darkening" and row["from_level"] == "0" for row in increasing)
    negative_conditions = read_csv(TABLES / "rq2_negative_drop_conditions.csv")
    expected_negative = [row for row in read_csv(TABLES / "rq2_condition_summary.csv") if row["corruption"] != "clean"
                         and (float(row["new_accuracy_drop_pp_mean"]) < -1e-10 or float(row["h_drop_pp_mean"]) < -1e-10)]
    assert len(negative_conditions) == len(expected_negative) == 4
    assert {identity(row, ("dataset", "method", "corruption", "level")) for row in negative_conditions} == {identity(row, ("dataset", "method", "corruption", "level")) for row in expected_negative}
    for row in read_csv(TABLES / "rq3_paired_average_per_seed.csv"):
        group = [sample for sample in pairs if sample["corruption"] != "clean" and identity(sample, ("dataset", "seed")) == identity(row, ("dataset", "seed"))]
        assert len(group) == 12
        for metric in pair_fields:
            numeric_match(row[metric], statistics.mean(float(sample[metric]) for sample in group), "paired_equal_weight_average")
    for row in pairs:
        signs = [0 if abs(float(row["tcpt_minus_maple_new_ece_"+str(bins)])) < 1e-10 else math.copysign(1, float(row["tcpt_minus_maple_new_ece_"+str(bins)])) for bins in (10, 15, 20)]
        assert len(set(signs)) == 1

    curve_rows = read_csv(TABLES / "figure_A_curve_per_seed.csv")
    assert len(curve_rows) == 384
    for row in curve_rows:
        saved = lookup[(row["dataset"], row["method"], row["seed"], row["data_corruption"], row["level"])]
        numeric_match(row["new_accuracy"], saved["new_accuracy"], "figure_A_data")
    average_lookup = {identity(row, ("dataset", "method", "seed")): row for row in average_seed}
    scatter_rows = read_csv(TABLES / "figure_B_scatter_per_seed.csv")
    assert len(scatter_rows) == 24
    for row in scatter_rows:
        key = identity(row, ("dataset", "method", "seed"))
        numeric_match(row["new_accuracy_clean"], lookup[(*key, "clean", "0")]["new_accuracy"], "figure_B_clean")
        numeric_match(row["new_accuracy_drop_pp"], average_lookup[key]["new_accuracy_drop_pp"], "figure_B_drop")

    provenance = read_json(OUT / "assets/provenance.json")
    assert provenance["passed"] and len(provenance["checks"]) == 26
    for row in provenance["checks"]:
        path = OUT / row["asset"]
        assert sha256(path) == row["asset_file_sha256"]
        metadata_path = ROOT / row["formal_metadata_path"]
        assert sha256(metadata_path) == row["formal_metadata_sha256"]
        expected_sample = next(sample for sample in read_json(metadata_path)["sample_records"] if sample["image_id"] == row["image_id"])
        with Image.open(path) as image:
            pixels = np.array(image)
            assert image.mode == "RGB" and pixels.shape == (224, 224, 3) and pixels.dtype == np.uint8
        assert hashlib.sha256(pixels.tobytes()).hexdigest() == row["formal_rgb_uint8_sha256"] == expected_sample["rgb_uint8_sha256"]

    figure_manifest = read_json(OUT / "figures_manifest.json")
    assert len(figure_manifest["outputs"]) == 34
    pdf_records = []
    png_count, svg_count = 0, 0
    for output in figure_manifest["outputs"]:
        path = OUT / output["path"]
        assert sha256(path) == output["sha256"], path
        assert all((OUT / name).exists() for name in output["data_sources"])
        if path.suffix == ".png":
            png_count += 1
            with Image.open(path) as image:
                assert min(image.size) > 600
        if path.suffix == ".svg":
            svg_count += 1
            text = path.read_text(encoding="utf-8")
            assert "<svg" in text and "<text" in text
            ElementTree.parse(path)
        if path.suffix == ".pdf":
            reader = PdfReader(path)
            assert len(reader.pages) == 1
            page = reader.pages[0]
            assert page.extract_text().strip()
            embedded_fonts = []
            for font_ref in page["/Resources"]["/Font"].get_object().values():
                font = font_ref.get_object()
                descendant = font["/DescendantFonts"][0].get_object()
                assert "/FontFile2" in descendant["/FontDescriptor"]
                embedded_fonts.append(str(font["/BaseFont"]))
            pdf_records.append(dict(file=output["path"], pages=1, fonts=embedded_fonts,
                                    width_pt=float(page.mediabox.width), height_pt=float(page.mediabox.height)))
    assert len(pdf_records) == 6 and png_count == svg_count == 14
    review = read_json(OUT / "VISUAL_REVIEW.json")
    assert review["passed"] and len(review["paper_pdf_reviews"]) == 6 and len(review["ppt_reviews"]) == 8
    for entry in review["paper_pdf_reviews"]:
        assert sha256(OUT / entry["pdf"]) == entry["pdf_sha256"]
        assert sha256(OUT / entry["rendered_png"]) == entry["rendered_png_sha256"]
    for entry in review["ppt_reviews"]:
        assert sha256(OUT / entry["png"]) == entry["png_sha256"]

    report_links = 0
    for filename in ("PAPER_RESULTS_ANALYSIS.md", "PAPER_FIGURE_PLAN.md"):
        text = (OUT / filename).read_text(encoding="utf-8")
        assert "formal-v1-confirmed-01" in text and "\ufffd" not in text
        for target in re.findall(r"\]\(<([^>]+)>\)", text):
            pending_outputs = {OUT / "ANALYSIS_VALIDATION.json", OUT / "analysis_environment.json"}
            assert Path(target).exists() or Path(target) in pending_outputs, target
            report_links += 1

    environment = dict(python=platform.python_version(), python_executable=sys.executable,
                       platform=platform.platform(), packages={name: importlib.metadata.version(name)
                       for name in ("numpy", "pandas", "matplotlib", "Pillow", "pypdf")},
                       font="Arial", font_sha256=sha256(Path("C:/Windows/Fonts/arial.ttf")),
                       pdf_renderer=subprocess.run(["pdftoppm", "-v"], capture_output=True, text=True, check=True).stderr.strip(),
                       image_software=provenance["software"])
    save_json(OUT / "analysis_environment.json", environment)
    record = dict(passed=True, completed_at=datetime.now(timezone.utc).isoformat(), source_run="formal-v1-confirmed-01",
                  formal_source_integrity=dict(file_count=len(after), before_after_equal=True,
                                               snapshot_before_sha256=sha256(OUT / "formal_source_hashes_before.json"),
                                               snapshot_after_sha256=sha256(OUT / "formal_source_hashes_after.json")),
                  accepted_audit_hashes_verified=True, source_per_seed_rows=312, paired_rows=78,
                  numerical_check_maximum_absolute_errors=dict(MAXIMUM_ERRORS),
                  paired_descriptive_direction_counts=descriptive_counts,
                  severity_checks=dict(total_transitions=192, within_corruption_nonincreasing=128,
                                       clean_to_gamma_increases=4, negative_drop_condition_rows=4),
                  equal_weighting="Within seed: 1/3 for each level, then 1/4 for each type. Across seeds: sample SD ddof=1.",
                  ece_bin_direction_flips=0, verified_image_assets=26, figure_files=34,
                  figure_png_count=png_count, figure_svg_count=svg_count, pdf_checks=pdf_records,
                  report_links_checked=report_links,
                  visual_review_passed=True,
                  visual_review_evidence="VISUAL_REVIEW.json records the final rendered PDF images and PPT PNGs reviewed by the author.")
    save_json(OUT / "ANALYSIS_VALIDATION.json", record)
    print(json.dumps(dict(passed=True, formal_files=len(after), numerical_maximum_error=max(MAXIMUM_ERRORS.values()),
                          image_hashes=26, figures=34, pdfs=len(pdf_records), report_links=report_links), ensure_ascii=False))


if __name__ == "__main__":
    main()
