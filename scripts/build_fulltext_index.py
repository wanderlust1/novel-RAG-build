#!/usr/bin/env python3
"""第 16 步：全文检索索引构建。

使用 jieba 分词构建倒排索引，支持 BM25 评分。
索引文档包括：原文 chunk、实体、事件。
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import jieba

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_DIR = DATA_DIR / "fulltext_index"

BM25_K1 = 1.5
BM25_B = 0.75


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_custom_dict(entities: list[dict[str, Any]]) -> list[str]:
    """从实体列表中提取人名、地名等作为 jieba 自定义词典。"""
    words = []
    for e in entities:
        words.append(e["name"])
        for alias in e.get("aliases", []):
            if len(alias) >= 2:
                words.append(alias)
    return words


def tokenize(text: str) -> list[str]:
    """分词并过滤单字和停用词。"""
    tokens = jieba.cut_for_search(text)
    return [t for t in tokens if len(t) >= 2 and t.strip()]


def prepare_documents(
    chunks: list[dict[str, Any]],
    entities: list[dict[str, Any]],
    events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """准备索引文档列表。"""
    docs: list[dict[str, Any]] = []

    for c in chunks:
        docs.append({
            "doc_id": c["chunk_id"],
            "doc_type": "chunk",
            "text": c["text"],
            "metadata": {
                "chapter_no": c["chapter_no"],
                "chapter_title": c["chapter_title"],
            },
        })

    for e in entities:
        aliases_str = "、".join(e.get("aliases", [])[:10])
        text = f"{e['name']}（{e['type']}）"
        if aliases_str:
            text += f" 别名：{aliases_str}"
        text += f" {e.get('description', '')}"
        docs.append({
            "doc_id": e["entity_id"],
            "doc_type": "entity",
            "text": text,
            "metadata": {
                "entity_type": e["type"],
                "name": e["name"],
            },
        })

    for ev in events:
        participants = [p["name"] for p in ev.get("participants", []) if isinstance(p, dict)]
        text = f"{ev['title']}（{ev.get('event_type', '')}）{ev.get('summary', '')}"
        if participants:
            text += f" 参与者：{'、'.join(participants[:8])}"
        docs.append({
            "doc_id": ev["event_id"],
            "doc_type": "event",
            "text": text,
            "metadata": {
                "chapter_nos": ev.get("chapter_nos", []),
                "event_type": ev.get("event_type", ""),
            },
        })

    # 章节摘要
    summaries = load_jsonl(DATA_DIR / "chapter_summaries.jsonl")
    for s in summaries:
        ch_no = s["chapter_no"]
        text = f"第{ch_no}章 {s['title']}\n{s['summary']}"
        docs.append({
            "doc_id": f"summary_{s['chapter_id']}",
            "doc_type": "chapter_summary",
            "text": text,
            "metadata": {"chapter_no": ch_no},
        })

    # 阶段摘要
    range_summaries = load_jsonl(DATA_DIR / "range_summaries.jsonl")
    for i, rs in enumerate(range_summaries):
        range_label = rs.get("range", "")
        range_type = rs.get("range_type", "")
        prefix = ""
        if range_type in ("per_5", "per_10"):
            prefix = f"第{range_label}章摘要 前{range_label.split('-')[-1]}章 "
        elif range_type == "full":
            prefix = "全书主线摘要 "
        text = f"{prefix}{rs.get('summary', '')}"
        docs.append({
            "doc_id": f"range_{i:03d}",
            "doc_type": "range_summary",
            "text": text,
            "metadata": {"range": range_label, "range_type": range_type},
        })

    return docs


def build_inverted_index(docs: list[dict[str, Any]]) -> tuple[dict[str, list[tuple[int, int]]], list[int]]:
    """构建倒排索引。返回 {term: [(doc_idx, tf), ...]} 和每篇文档的长度。"""
    inverted: dict[str, list[tuple[int, int]]] = defaultdict(list)
    doc_lengths: list[int] = []

    for idx, doc in enumerate(docs):
        tokens = tokenize(doc["text"])
        doc_lengths.append(len(tokens))
        tf_map: dict[str, int] = defaultdict(int)
        for t in tokens:
            tf_map[t] += 1
        for term, tf in tf_map.items():
            inverted[term].append((idx, tf))

    return dict(inverted), doc_lengths


def save_index(
    output_dir: Path,
    docs: list[dict[str, Any]],
    inverted: dict[str, list[tuple[int, int]]],
    doc_lengths: list[int],
) -> None:
    """保存索引到磁盘。"""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 文档元数据（不含全文）
    doc_meta = []
    for i, d in enumerate(docs):
        doc_meta.append({
            "index": i,
            "doc_id": d["doc_id"],
            "doc_type": d["doc_type"],
            "metadata": d["metadata"],
            "text_preview": d["text"][:80],
        })
    write_json(output_dir / "doc_meta.json", doc_meta)

    # 完整文本
    doc_texts = [{"index": i, "doc_id": d["doc_id"], "text": d["text"]} for i, d in enumerate(docs)]
    with (output_dir / "doc_texts.jsonl").open("w", encoding="utf-8") as f:
        for rec in doc_texts:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 倒排索引
    with (output_dir / "inverted_index.jsonl").open("w", encoding="utf-8") as f:
        for term, postings in inverted.items():
            f.write(json.dumps({"term": term, "postings": postings}, ensure_ascii=False) + "\n")

    # 文档长度和统计信息
    stats = {
        "total_docs": len(docs),
        "vocab_size": len(inverted),
        "avg_doc_length": round(sum(doc_lengths) / len(doc_lengths), 1) if doc_lengths else 0,
        "doc_lengths": doc_lengths,
        "bm25_k1": BM25_K1,
        "bm25_b": BM25_B,
    }
    write_json(output_dir / "index_stats.json", stats)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="第 16 步：全文检索索引构建")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    chunks = load_jsonl(DATA_DIR / "chunks.jsonl")
    entities = load_jsonl(DATA_DIR / "entities_merged.jsonl")
    events = load_jsonl(DATA_DIR / "events_merged.jsonl")

    # 加载实体名作为自定义词典
    custom_words = build_custom_dict(entities)
    for w in custom_words:
        jieba.add_word(w)
    print(f"自定义词典: {len(custom_words)} 词")

    docs = prepare_documents(chunks, entities, events)
    print(f"索引文档: chunk={len(chunks)}, entity={len(entities)}, event={len(events)}, 总计={len(docs)}")

    print("构建倒排索引...")
    inverted, doc_lengths = build_inverted_index(docs)
    print(f"词表大小: {len(inverted)}")
    print(f"平均文档长度: {sum(doc_lengths) / len(doc_lengths):.1f} tokens")

    save_index(args.output_dir, docs, inverted, doc_lengths)
    print(f"\n索引已保存: {args.output_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
