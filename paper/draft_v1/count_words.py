"""Count visible manuscript text using a conservative character-based rule."""

import hashlib
import json
from pathlib import Path
import re

OUT = Path(__file__).resolve().parent
DRAFT = OUT / "PAPER_DRAFT_V1.md"


def visible_text(text):
    text = re.sub(r"<!--[\s\S]*?-->", "", text)
    text = re.sub(r"!\[[^\]]*\]\([^\n]+\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\(<[^>]+>\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\(https?://[^)]+\)", r"\1", text)
    text = re.sub(r"^#+\s*", "", text, flags=re.M)
    return text.replace("**", "").replace("`", "")


def count(text):
    return len(re.sub(r"\s+", "", visible_text(text)))


def main():
    manuscript = DRAFT.read_text(encoding="utf-8")
    front, remainder = manuscript.split("<!-- MAIN_TEXT_START -->")
    main_text, references = remainder.split("<!-- MAIN_TEXT_END -->")
    sections = []
    chunks = re.split(r"(?=^#{2,3} )", main_text, flags=re.M)
    for chunk in chunks:
        if chunk.strip():
            heading = chunk.strip().splitlines()[0].lstrip("# ")
            sections.append(dict(section=heading, nonwhitespace_visible_characters=count(chunk)))
    captions = "\n".join(line for line in main_text.splitlines() if re.match(r"^(表1|图1|图2)\s", line))
    main_count = count(main_text)
    combined_count = main_count+count(front)
    record = dict(draft_sha256=hashlib.sha256(DRAFT.read_bytes()).hexdigest(),
                  rule="Remove Markdown control syntax, image declarations and link targets. Count each visible non-whitespace Unicode character, including Latin letters, digits, punctuation and numeric citations, as one.",
                  primary_scope="Sections 1-4, including section headings and all three figure/table captions.",
                  excluded="Reference list, image declarations and text embedded inside figures/tables.",
                  limit=2000, body_with_captions=main_count,
                  body_without_captions=main_count-count(captions), captions=count(captions),
                  title_abstract_keywords=count(front),
                  title_abstract_keywords_body_captions=combined_count,
                  body_cjk_characters=len(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", visible_text(main_text))),
                  references_nonwhitespace_visible_characters=count(references),
                  sections=sections, within_limit=main_count <= 2000,
                  all_narrative_text_within_limit=combined_count <= 2000)
    assert record["within_limit"] and record["all_narrative_text_within_limit"], record
    (OUT / "WORD_COUNT.json").write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    lines = ["# 初稿字数统计", "", f"正文连同三条图表图注共 **{main_count} 字**。计入题名、摘要与关键词后共 **{combined_count} 字**。两种口径均小于 2000。", "",
             "统计按可见非空白字符逐个计数。汉字、英文字母、数字、标点和正文中的数字引文标记各计 1 字。Markdown 控制符、图片路径和参考文献另计。图内文字与表内数值随图呈现。", "",
             "| 范围 | 字数 |", "| --- | --- |",
             f"| 正文含章节标题，不含图注 | {record['body_without_captions']} |",
             f"| 三条图表图注 | {record['captions']} |", f"| 正文与图注 | {main_count} |",
             f"| 题名、摘要与关键词 | {record['title_abstract_keywords']} |", f"| 以上合计 | {combined_count} |", "",
             "## 分节统计", "", "| 章节 | 字数 |", "| --- | --- |"]
    lines.extend(f"| {entry['section']} | {entry['nonwhitespace_visible_characters']} |" for entry in sections)
    lines.extend(["", "课程对摘要、图注、参考文献及表内数值的计入规则需要按正式要求人工确认。本版额外报告了包含摘要和图注的字符统计。", "",
                  f"精确规则与稿件 SHA256 见 [统计 JSON](<{(OUT/'WORD_COUNT.json').as_posix()}>)。复核入口为 [计数脚本](<{Path(__file__).resolve().as_posix()}>)。", ""])
    (OUT / "WORD_COUNT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(dict(body_with_captions=main_count, all_narrative=combined_count, passed=True), ensure_ascii=False))


if __name__ == "__main__":
    main()
