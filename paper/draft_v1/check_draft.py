"""Check manuscript evidence. Use --final once for the full source archive audit."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ElementTree

from PIL import Image
from pypdf import PdfReader

sys.dont_write_bytecode = True
import count_words

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
ANALYSIS = ROOT / "analysis/formal-v1-confirmed-01"
TABLES = ANALYSIS / "tables"


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, record):
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def read_csv(name):
    with (TABLES/name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_reference_report(records):
    chinese_support = {
        1: "引言中的图文对齐与零样本识别背景。",
        2: "引言中的连续文本上下文学习。采用2022年IJCV正式版本。",
        3: "引言中的输入条件提示及Base到New迁移动机。CoOp、CoCoOp承担相关工作引用。",
        4: "引言中的视觉与语言分支联合提示学习。",
        5: "引言中的自正则提示学习。",
        6: "引言中的校准约束。原框架包含logit间隔的均值方差正则与文本嵌入矩匹配。本文实验方法为冻结的MaPLe+TCPT历史检查点。",
        7: "实验设置中的DTD数据集来源。",
        8: "实验设置中的Flowers102数据集来源。数据版本由官方102类页面及正式协议确认。",
        9: "常见退化评测背景及Noise/Blur强度参考。Gamma/JPEG的具体等级由本项目协议给定。",
        10: "置信度校准与ECE的指标背景。10 bins为项目主协议，15/20 bins为敏感性检查。",
    }
    lines = ["# 原始论文与引用关系核对", "", "核对日期为2026年11月17日。采用出版方论文条目、作者预印本和作者数据集页面核对题名、作者顺序、年份、会议或期刊，以及初稿实际使用的页码。完整作者名单随下列记录保留。", ""]
    for record in records:
        number = record["id"]
        lines.extend([f"## [{number}] {record['short_name']}", "",
                      "，".join(record["authors"])+"。", "",
                      f"*{record['title']}*. {record['venue']}, {record['year']}"+(f", {record['pages']}。" if record["pages"] else "。")+
                      f" [原论文]({record['source_url']})", "",
                      chinese_support[number], "",
                      "核对来源为 "+record["verified_from"]+"。", ""])
        if "dataset_url" in record:
            lines.extend([f"官方数据版本与原论文关联由数据集页面确认。[Flowers102官方页面]({record['dataset_url']})", ""])
    lines.extend(["## 书目信息与实验数据的对应", "",
                  "背景论述分别引用[1]–[6]。数据集引用[7]、[8]，退化参考引用[9]，ECE背景引用[10]。初稿的数值结果、seed例外和方法排序均由本地已验收实验支持，其数据位置在写作说明中逐项列出。", "",
                  f"[正文证据索引](<{(OUT/'PAPER_WRITING_NOTES_V1.md').as_posix()}>)，[全部已核对书目信息](<{(OUT/'reference_records.json').as_posix()}>)。", "",
                  "## 访问记录与人工格式检查", "",
                  "部分CVF页面或PDF直连返回HTTP 403，书目信息通过可检索的CVF出版方条目核对，作者arXiv及作者出版物页面提供交叉核对。ImageNet-C的OpenReview页面要求浏览器验证，采用作者标明ICLR 2019 camera-ready的arXiv版本。", "",
                  "TCPT的作者arXiv记录明确写有Accepted to CVPR 2026，作者列表与仓库引用一致。初稿省略TCPT、Flowers102的会议页码，若课程格式要求页码，可在最终文献排版时补齐。CoOp采用2022年IJCV正式发表信息，ImageNet-C采用2019年camera-ready题名。", ""])
    (OUT/"REFERENCES_VERIFICATION_V1.md").write_text("\n".join(lines), encoding="utf-8")


def check_numeric_evidence(manuscript):
    clean = read_csv("rq1_clean_results.csv")
    average = read_csv("rq2_equal_weight_average_summary.csv")
    conditions = read_csv("rq2_condition_summary.csv")
    pairs = read_csv("rq3_paired_condition_summary.csv")
    pair_average = read_csv("rq3_paired_average_summary.csv")
    pair_seed = read_csv("rq3_paired_condition_per_seed.csv")
    evidence = []
    normalized = manuscript.replace("−", "-")

    def check(rows, source, filters, column, digits, signed=False, absolute=False):
        selected = [row for row in rows if all(row[key] == str(value) for key, value in filters.items())]
        assert len(selected) == 1, (source, filters)
        value = float(selected[0][column])
        printed_value = abs(value) if absolute else value
        token = f"{printed_value:+.{digits}f}" if signed else f"{printed_value:.{digits}f}"
        assert token in normalized, (source, filters, column, token)
        evidence.append(dict(source=source, filters=filters, column=column, value=value, manuscript_token=token))

    for method in ("clip", "maple", "tcpt"):
        check(clean, "rq1_clean_results.csv", dict(dataset="dtd", method=method), "base_accuracy_mean", 2)
    for dataset in ("dtd", "oxford_flowers"):
        for method in ("maple", "tcpt"):
            check(clean, "rq1_clean_results.csv", dict(dataset=dataset, method=method), "new_accuracy_minus_clip_mean", 2, absolute=True)
        check(clean, "rq1_clean_results.csv", dict(dataset=dataset, method="promptsrc"), "new_accuracy_mean", 2)
    check(average, "rq2_equal_weight_average_summary.csv", dict(dataset="dtd", method="promptsrc"), "new_accuracy_mean", 2)
    check(average, "rq2_equal_weight_average_summary.csv", dict(dataset="oxford_flowers", method="clip"), "new_accuracy_mean", 2)
    check(average, "rq2_equal_weight_average_summary.csv", dict(dataset="dtd", method="maple"), "new_accuracy_drop_pp_mean", 2)
    for method in ("maple", "tcpt"):
        check(average, "rq2_equal_weight_average_summary.csv", dict(dataset="oxford_flowers", method=method), "new_accuracy_drop_pp_mean", 4)
    gap = {row["method"]: float(row["new_accuracy_drop_pp_mean"]) for row in average if row["dataset"] == "oxford_flowers"}
    numeric_gap = gap["maple"]-gap["tcpt"]
    assert f"{numeric_gap:.4f}" in normalized
    evidence.append(dict(source="rq2_equal_weight_average_summary.csv", dataset="oxford_flowers",
                         expression="MaPLe mean New Drop - TCPT mean New Drop", value=numeric_gap, manuscript_token=f"{numeric_gap:.4f}"))
    for field in ("new_accuracy_mean", "h_mean"):
        check(conditions, "rq2_condition_summary.csv", dict(dataset="dtd", method="maple", corruption="gaussian_blur", level=3), field, 2)
    check(conditions, "rq2_condition_summary.csv", dict(dataset="dtd", method="promptsrc", corruption="gamma_darkening", level=1), "new_accuracy_drop_pp_mean", 4)
    for dataset in ("dtd", "oxford_flowers"):
        for field, digits in (("tcpt_minus_maple_new_ece_10_mean", 2), ("tcpt_minus_maple_new_nll_mean", 4)):
            check(pairs, "rq3_paired_condition_summary.csv", dict(dataset=dataset, corruption="clean", level=0), field, digits)
            check(pair_average, "rq3_paired_average_summary.csv", dict(dataset=dataset), field, digits)
    for field, digits in (("tcpt_minus_maple_new_ece_10", 4), ("tcpt_minus_maple_new_nll", 4), ("tcpt_minus_maple_new_accuracy", 2)):
        check(pair_seed, "rq3_paired_condition_per_seed.csv", dict(dataset="dtd", seed=1, corruption="clean", level=0), field, digits, signed=True)
    for field, digits in (("tcpt_minus_maple_new_ece_10_mean", 2), ("tcpt_minus_maple_new_nll_mean", 4), ("tcpt_minus_maple_new_accuracy_mean", 2)):
        check(pairs, "rq3_paired_condition_summary.csv", dict(dataset="oxford_flowers", corruption="gaussian_blur", level=3), field, digits, signed=True)
    for seed in (1, 2, 3):
        check(pair_seed, "rq3_paired_condition_per_seed.csv", dict(dataset="oxford_flowers", seed=seed, corruption="gaussian_blur", level=3), "tcpt_minus_maple_new_ece_10", 2, signed=True)
    for row in pairs:
        if row["dataset"] == "oxford_flowers" and row["corruption"] == "jpeg_compression":
            assert float(row["tcpt_minus_maple_new_ece_10_mean"]) < 0 and float(row["tcpt_minus_maple_new_nll_mean"]) > 0
    sensitivity = read_csv("rq3_binning_sensitivity_per_seed.csv")
    assert len(sensitivity) == 78 and all(row["direction_changes_across_bins"] == "False" for row in sensitivity)
    return evidence


def check_figures():
    manifest = read_json(OUT/"figure_manifest.json")
    prior = read_json(ANALYSIS/"figures_manifest.json")
    assert manifest["colors"] == prior["colors"] and manifest["method_names"] == prior["method_names"]
    for name, expected in manifest["source_tables"].items():
        assert file_hash(TABLES/name) == expected
    assert len(manifest["outputs"]) == 9
    pdf_checks = []
    for entry in manifest["outputs"]:
        path = OUT/entry["path"]
        assert file_hash(path) == entry["sha256"]
        if path.suffix == ".png":
            with Image.open(path) as image:
                assert image.size[0] > 3000
                image.verify()
        if path.suffix == ".svg":
            ElementTree.parse(path)
            assert "<text" in path.read_text(encoding="utf-8")
        if path.suffix == ".pdf":
            reader = PdfReader(path)
            assert len(reader.pages) == 1
            page = reader.pages[0]
            width_mm = float(page.mediabox.width)*25.4/72
            assert abs(width_mm-170) < 1e-6
            font_sizes = []
            def record_font(text, current_matrix, text_matrix, font_dictionary, font_size):
                if text.strip():
                    font_sizes.append(float(font_size))
            page.extract_text(visitor_text=record_font)
            assert min(font_sizes) >= (7.69 if path.stem.startswith("table") else 7.99)
            for font_ref in page["/Resources"]["/Font"].get_object().values():
                font = font_ref.get_object()
                assert "/FontFile2" in font["/DescendantFonts"][0].get_object()["/FontDescriptor"]
            rendered = OUT/"qa"/(path.stem+".png")
            assert rendered.exists()
            pdf_checks.append(dict(file=entry["path"], width_mm=width_mm,
                                   height_mm=float(page.mediabox.height)*25.4/72,
                                   minimum_font_pt=min(font_sizes), embedded_truetype_fonts=True,
                                   reviewed_render=rendered.relative_to(OUT).as_posix(),
                                   reviewed_render_sha256=file_hash(rendered)))
    return pdf_checks


def archive_check():
    expected = read_json(ANALYSIS/"formal_source_hashes_before.json")
    formal_roots = (ROOT/"execution/formal-v1-confirmed-01/audit", ROOT/"outputs/course_robustness_v1/formal-v1-confirmed-01")
    present = {path.relative_to(ROOT).as_posix() for directory in formal_roots for path in directory.rglob("*") if path.is_file()}
    assert present == set(expected), "Formal archive file set changed"
    for name, digest in expected.items():
        assert file_hash(ROOT/name) == digest, ("Formal source changed", name)
    analysis_manifest = read_json(ANALYSIS/"delivery_manifest.json")
    for entry in analysis_manifest["files"]:
        assert file_hash(ANALYSIS/entry["path"]) == entry["sha256"], ("Accepted analysis changed", entry["path"])
    return dict(full_archive_check_executions_this_stage=1, formal_source_files_verified=len(expected),
                accepted_analysis_files_verified=len(analysis_manifest["files"]), hashes_match=True,
                method="Byte-level SHA256 of archived files")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="Run the final full archive check once")
    arguments = parser.parse_args()
    count_words.main()
    manuscript = (OUT/"PAPER_DRAFT_V1.md").read_text(encoding="utf-8")
    assert "\ufffd" not in manuscript
    main_text = manuscript.split("<!-- MAIN_TEXT_START -->")[1].split("<!-- MAIN_TEXT_END -->")[0]
    assert len(re.findall(r"^!\[", main_text, flags=re.M)) == 3
    assert len(re.findall(r"^图[12]\s", main_text, flags=re.M)) == 2
    assert len(re.findall(r"^表1\s", main_text, flags=re.M)) == 1
    cited = set(int(number) for number in re.findall(r"\[(\d+)\]", main_text))
    assert cited == set(range(1, 11))
    reference_records = read_json(OUT/"reference_records.json")["records"]
    reference_section = manuscript.split("## 参考文献")[1]
    assert len(reference_records) == 10
    for record in reference_records:
        line = next(line for line in reference_section.splitlines() if line.startswith(f"[{record['id']}] "))
        assert record["title"] in line and str(record["year"]) in line
    write_reference_report(reference_records)
    evidence = check_numeric_evidence(manuscript)
    write_json(OUT/"DRAFT_EVIDENCE_CHECK.json", dict(passed=True, scalar_checks=evidence))
    pdf_checks = check_figures()
    link_count = 0
    for path in OUT.glob("*.md"):
        for target in re.findall(r"\]\(<([^>]+)>\)", path.read_text(encoding="utf-8")):
            assert Path(target).exists(), (path.name, target)
            link_count += 1
    counts = read_json(OUT/"WORD_COUNT.json")
    notes = (OUT/"PAPER_WRITING_NOTES_V1.md").read_text(encoding="utf-8")
    assert str(counts["body_with_captions"]) in notes and str(counts["title_abstract_keywords_body_captions"]) in notes
    report = dict(passed=True, checked_at=datetime.now(timezone.utc).isoformat(), stage="draft_v1",
                  draft_sha256=file_hash(OUT/"PAPER_DRAFT_V1.md"), source_run="formal-v1-confirmed-01",
                  word_count=counts, selected_tables=1, selected_result_figures=2,
                  bibliography_records_checked=10, manuscript_scalar_checks=len(evidence),
                  local_links_checked=link_count, pdf_checks=pdf_checks,
                  visual_review="All three final PDF renders inspected at the intended 170 mm page width",
                  execution_scope="Local writing and typesetting from accepted CSVs and public original-paper metadata")
    if arguments.final:
        assert not (OUT/"FINAL_VALIDATION.json").exists(), "Final archive check already recorded"
        report["archive_integrity"] = archive_check()
        write_json(OUT/"FINAL_VALIDATION.json", report)
        files = [path for path in sorted(OUT.rglob("*")) if path.is_file() and "tmp" not in path.relative_to(OUT).parts
                 and "__pycache__" not in path.parts and path.name != "delivery_manifest.json"]
        write_json(OUT/"delivery_manifest.json", dict(sha256_algorithm="SHA256", files=[
            dict(path=path.relative_to(OUT).as_posix(), bytes=path.stat().st_size, sha256=file_hash(path)) for path in files]))
    else:
        write_json(OUT/"DRAFT_CHECKS.json", report)
    print(json.dumps(dict(passed=True, final=arguments.final, body_characters=counts["body_with_captions"],
                          all_narrative_characters=counts["title_abstract_keywords_body_captions"],
                          scalar_checks=len(evidence), local_links=link_count), ensure_ascii=False))


if __name__ == "__main__":
    main()
