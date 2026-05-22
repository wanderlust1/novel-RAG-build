#!/usr/bin/env python3
"""第 14 步：原文 Chunk 切片。

按 500~1000 字切片，重叠 150 字，不跨章节，保留章节号、标题、段落位置。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

DEFAULT_CHAPTERS_PATH = DATA_DIR / "txt" / "chapters.jsonl"
DEFAULT_OUTPUT_PATH = DATA_DIR / "chunks.jsonl"
DEFAULT_STATS_PATH = DATA_DIR / "chunks_stats.json"

DEFAULT_CHUNK_SIZE = 800
DEFAULT_OVERLAP = 150


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def split_long_paragraph(text: str, max_len: int) -> list[str]:
    """将超长段落按句子边界切分为不超过 max_len 的片段。"""
    if len(text) <= max_len:
        return [text]
    import re
    sentences = re.split(r'(?<=[。！？；])', text)
    pieces: list[str] = []
    current = ""
    for sent in sentences:
        if not sent:
            continue
        if current and len(current) + len(sent) > max_len:
            pieces.append(current)
            current = sent
        else:
            current += sent
    if current:
        pieces.append(current)
    return pieces


def split_into_paragraphs(text: str, max_para_len: int = 0) -> list[tuple[int, str]]:
    """将文本按段落拆分，返回 (段落在文本中的字符偏移, 段落内容) 列表。
    如果 max_para_len > 0，超长段落会按句子边界二次切分。
    """
    paragraphs: list[tuple[int, str]] = []
    offset = 0
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped:
            if max_para_len > 0 and len(stripped) > max_para_len:
                sub_offset = offset
                for piece in split_long_paragraph(stripped, max_para_len):
                    paragraphs.append((sub_offset, piece))
                    sub_offset += len(piece)
            else:
                paragraphs.append((offset, stripped))
        offset += len(line) + 1  # +1 for \n
    return paragraphs


def chunk_chapter(
    chapter: dict[str, Any],
    chunk_size: int,
    overlap: int,
    global_idx: list[int],
) -> list[dict[str, Any]]:
    """将单个章节切成 chunk，尽量在段落边界切分。"""
    chapter_id = chapter["chapter_id"]
    chapter_no = chapter["chapter_no"]
    title = chapter["title"]
    text = chapter.get("text", "")
    char_start_global = chapter.get("char_start", 0)

    paragraphs = split_into_paragraphs(text, max_para_len=chunk_size // 2)
    if not paragraphs:
        return []

    chunks: list[dict[str, Any]] = []
    current_paras: list[str] = []
    current_char_start = paragraphs[0][0] if paragraphs else 0
    current_len = 0
    para_idx_start = 0

    def flush_chunk(para_idx_end: int) -> None:
        nonlocal current_paras, current_char_start, current_len, para_idx_start
        if not current_paras:
            return
        global_idx[0] += 1
        chunk_text = "\n".join(current_paras)
        chunks.append({
            "chunk_id": f"chunk_{global_idx[0]:05d}",
            "chapter_id": chapter_id,
            "chapter_no": chapter_no,
            "chapter_title": title,
            "para_start": para_idx_start,
            "para_end": para_idx_end,
            "char_offset_in_chapter": current_char_start,
            "char_offset_global": char_start_global + current_char_start,
            "text": chunk_text,
            "char_count": len(chunk_text),
        })

    for i, (offset, para) in enumerate(paragraphs):
        para_len = len(para)

        # 如果加上当前段落超过 chunk_size，先 flush
        if current_len > 0 and current_len + para_len + 1 > chunk_size:
            flush_chunk(i - 1)

            # 回溯 overlap：从已有段落尾部往回取，但不能让 overlap + 新段落超过 chunk_size
            overlap_paras: list[str] = []
            overlap_len = 0
            max_overlap = min(overlap, chunk_size - para_len - 1)
            if max_overlap > 0:
                for j in range(len(current_paras) - 1, -1, -1):
                    p = current_paras[j]
                    if overlap_len + len(p) + 1 > max_overlap and overlap_paras:
                        break
                    overlap_paras.insert(0, p)
                    overlap_len += len(p) + 1

            current_paras = overlap_paras
            current_len = overlap_len
            # 计算新的 char_start：找到 overlap 起始段落的偏移
            overlap_start_idx = i - len(overlap_paras)
            if overlap_start_idx >= 0 and overlap_start_idx < len(paragraphs):
                current_char_start = paragraphs[overlap_start_idx][0]
                para_idx_start = overlap_start_idx
            else:
                current_char_start = offset
                para_idx_start = i

        if current_len == 0:
            current_char_start = offset
            para_idx_start = i

        current_paras.append(para)
        current_len += para_len + 1

    # 最后剩余内容
    if current_paras:
        flush_chunk(len(paragraphs) - 1)

    return chunks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="第 14 步：原文 Chunk 切片")
    parser.add_argument("--chapters", type=Path, default=DEFAULT_CHAPTERS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--stats-output", type=Path, default=DEFAULT_STATS_PATH)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    chapters = load_jsonl(args.chapters)
    chapters.sort(key=lambda c: c["chapter_no"])
    print(f"章节数: {len(chapters)}")
    print(f"切片参数: chunk_size={args.chunk_size}, overlap={args.overlap}")

    global_idx = [0]
    all_chunks: list[dict[str, Any]] = []

    for chapter in chapters:
        chunks = chunk_chapter(chapter, args.chunk_size, args.overlap, global_idx)
        all_chunks.extend(chunks)

    write_jsonl(args.output, all_chunks)

    # 统计
    char_counts = [c["char_count"] for c in all_chunks]
    chunks_per_chapter = {}
    for c in all_chunks:
        cno = c["chapter_no"]
        chunks_per_chapter[cno] = chunks_per_chapter.get(cno, 0) + 1

    stats = {
        "total_chunks": len(all_chunks),
        "total_chapters": len(chapters),
        "chunk_size_config": args.chunk_size,
        "overlap_config": args.overlap,
        "char_count_min": min(char_counts),
        "char_count_max": max(char_counts),
        "char_count_avg": round(sum(char_counts) / len(char_counts), 1),
        "chunks_per_chapter_min": min(chunks_per_chapter.values()),
        "chunks_per_chapter_max": max(chunks_per_chapter.values()),
        "chunks_per_chapter_avg": round(sum(chunks_per_chapter.values()) / len(chunks_per_chapter), 1),
    }
    write_json(args.stats_output, stats)

    print(f"\n总 chunk 数: {len(all_chunks)}")
    print(f"字符数: min={stats['char_count_min']}, max={stats['char_count_max']}, avg={stats['char_count_avg']}")
    print(f"每章 chunk 数: min={stats['chunks_per_chapter_min']}, max={stats['chunks_per_chapter_max']}, avg={stats['chunks_per_chapter_avg']}")
    print(f"\n输出: {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
