#!/usr/bin/env python3
"""
小说 RAG 建库预处理：文本清洗与章节拆分。

默认输入 data/txt/novel_raw.txt，输出：
- data/txt/novel_clean.txt
- data/txt/chapters/novel_chapter_xx.txt
- data/txt/chapters.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "txt" / "novel_raw.txt"
DEFAULT_CLEAN_OUTPUT = PROJECT_ROOT / "data" / "txt" / "novel_clean.txt"
DEFAULT_CHAPTER_OUTPUT_DIR = PROJECT_ROOT / "data" / "txt" / "chapters"
DEFAULT_CHAPTERS_JSONL = PROJECT_ROOT / "data" / "txt" / "chapters.jsonl"

CHAPTER_TITLE_RE = re.compile(r"^([一二三四五六七八九十百千万两〇零]+)\s+([\u4e00-\u9fff]{2})$")
CHAPTER_TITLE_LINE_RE = re.compile(r"(?m)^([一二三四五六七八九十百千万两〇零]+)\s+([\u4e00-\u9fff]{2})$")
AD_LINE_RE = re.compile(
    r"("
    r"本书来自|更多.*小说|请访问|最新网址|最新章节|无弹窗|"
    r"txt下载|TXT下载|电子书下载|手机阅读|"
    r"https?://|www\.|\.com|\.net|\.org"
    r")",
    re.IGNORECASE,
)
ZERO_WIDTH_CHARS = dict.fromkeys(map(ord, "\ufeff\u200b\u200c\u200d"), None)


def chinese_number_to_int(text: str) -> int:
    """转换本书章标题使用的中文数字，支持一到几十章。"""
    text = text.replace("两", "二").replace("〇", "零")
    digit_map = {
        "零": 0,
        "一": 1,
        "二": 2,
        "三": 3,
        "四": 4,
        "五": 5,
        "六": 6,
        "七": 7,
        "八": 8,
        "九": 9,
    }
    unit_map = {"十": 10, "百": 100, "千": 1000, "万": 10000}

    total = 0
    section = 0
    number = 0
    for char in text:
        if char in digit_map:
            number = digit_map[char]
        elif char in unit_map:
            unit = unit_map[char]
            if unit == 10000:
                section = (section + number) * unit
                total += section
                section = 0
            else:
                section += (number or 1) * unit
            number = 0
        else:
            raise ValueError(f"无法识别中文数字: {text}")
    return total + section + number


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return path.read_text(encoding="gb18030")


def clean_text(raw_text: str) -> str:
    text = raw_text.translate(ZERO_WIDTH_CHARS)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    cleaned_lines: list[str] = []
    previous_blank = False
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        line = re.sub(r"[ \t\u3000]+", " ", line)

        if line and AD_LINE_RE.search(line):
            continue

        if not line:
            if not previous_blank and cleaned_lines:
                cleaned_lines.append("")
            previous_blank = True
            continue

        cleaned_lines.append(line)
        previous_blank = False

    while cleaned_lines and cleaned_lines[-1] == "":
        cleaned_lines.pop()
    return "\n".join(cleaned_lines) + "\n"


def parse_chapters(clean_text_content: str) -> list[dict[str, object]]:
    chapter_matches = list(CHAPTER_TITLE_LINE_RE.finditer(clean_text_content))
    chapters: list[dict[str, object]] = []

    for index, match in enumerate(chapter_matches):
        char_start = match.start()
        char_end = chapter_matches[index + 1].start() if index + 1 < len(chapter_matches) else len(clean_text_content)
        number_text, short_title = match.groups()
        title = match.group(0).strip()
        chapters.append(
            {
                "chapter_id": f"ch_{index + 1:06d}",
                "chapter_no": chinese_number_to_int(number_text),
                "number_text": number_text,
                "title": title,
                "short_title": short_title,
                "volume": "",
                "text": clean_text_content[char_start:char_end],
                "char_start": char_start,
                "char_end": char_end,
            }
        )
    return chapters


def split_chapters(clean_text_content: str) -> list[dict[str, object]]:
    return parse_chapters(clean_text_content)


def validate_chapters(chapters: list[dict[str, object]], expected_count: int | None, strict: bool) -> list[str]:
    warnings: list[str] = []
    numbers = [int(chapter["chapter_no"]) for chapter in chapters]

    if not chapters:
        warnings.append("未识别到任何章节标题")
    elif numbers != list(range(1, len(numbers) + 1)):
        warnings.append(f"章节序号不连续: {numbers}")

    if expected_count is not None and len(chapters) != expected_count:
        warnings.append(f"识别到 {len(chapters)} 章，预期 {expected_count} 章")

    if strict and warnings:
        raise ValueError("; ".join(warnings))
    return warnings


def write_chapters(chapters: list[dict[str, object]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_file in output_dir.glob("novel_chapter_*.txt"):
        old_file.unlink()

    for chapter in chapters:
        chapter_no = int(chapter["chapter_no"])
        chapter_path = output_dir / f"novel_chapter_{chapter_no:02d}.txt"
        chapter_path.write_text(str(chapter["text"]), encoding="utf-8")


def write_chapters_jsonl(chapters: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for chapter in chapters:
            record = {
                "chapter_id": chapter["chapter_id"],
                "chapter_no": chapter["chapter_no"],
                "title": chapter["title"],
                "volume": chapter["volume"],
                "text": chapter["text"],
                "char_start": chapter["char_start"],
                "char_end": chapter["char_end"],
            }
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="清洗小说原文并按章节拆分")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="原始小说 txt 路径")
    parser.add_argument("--clean-output", type=Path, default=DEFAULT_CLEAN_OUTPUT, help="清洗后 txt 输出路径")
    parser.add_argument("--chapter-output-dir", type=Path, default=DEFAULT_CHAPTER_OUTPUT_DIR, help="章节文件输出目录")
    parser.add_argument("--chapters-jsonl", type=Path, default=DEFAULT_CHAPTERS_JSONL, help="章节解析 JSONL 输出路径")
    parser.add_argument("--expected-chapters", type=int, default=40, help="预期章节数；传 0 可跳过检查")
    parser.add_argument("--strict", action="store_true", help="发现章节数量或序号异常时直接失败")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    expected_count = args.expected_chapters or None

    raw_text = read_text(args.input)
    cleaned = clean_text(raw_text)
    args.clean_output.parent.mkdir(parents=True, exist_ok=True)
    args.clean_output.write_text(cleaned, encoding="utf-8")

    chapters = split_chapters(cleaned)
    warnings = validate_chapters(chapters, expected_count=expected_count, strict=args.strict)
    write_chapters(chapters, args.chapter_output_dir)
    write_chapters_jsonl(chapters, args.chapters_jsonl)

    print(f"清洗完成: {args.clean_output}")
    print(f"章节拆分完成: {args.chapter_output_dir} ({len(chapters)} 章)")
    print(f"章节解析完成: {args.chapters_jsonl} ({len(chapters)} 条)")
    for chapter in chapters:
        print(f"  {int(chapter['chapter_no']):02d} {chapter['title']}")
    for warning in warnings:
        print(f"警告: {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
