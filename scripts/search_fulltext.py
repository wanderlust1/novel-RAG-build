#!/usr/bin/env python3
"""全文检索测试工具（BM25）。

用法：
  python3 scripts/search_fulltext.py "令狐冲"
  python3 scripts/search_fulltext.py "辟邪剑谱" --top-k 20
  python3 scripts/search_fulltext.py "独孤九剑" --type entity
  python3 scripts/search_fulltext.py  # 交互模式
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
INDEX_DIR = PROJECT_ROOT / "data" / "fulltext_index"


class FulltextSearcher:
    def __init__(self, index_dir: Path):
        self.doc_meta = json.loads((index_dir / "doc_meta.json").read_text("utf-8"))
        self.texts = [json.loads(l) for l in (index_dir / "doc_texts.jsonl").read_text("utf-8").splitlines() if l.strip()]
        stats = json.loads((index_dir / "index_stats.json").read_text("utf-8"))
        self.doc_lengths = stats["doc_lengths"]
        self.avg_dl = stats["avg_doc_length"]
        self.k1 = stats["bm25_k1"]
        self.b = stats["bm25_b"]
        self.N = stats["total_docs"]

        # 加载倒排索引
        self.inverted: dict[str, list[tuple[int, int]]] = {}
        for line in (index_dir / "inverted_index.jsonl").read_text("utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            self.inverted[rec["term"]] = [tuple(p) for p in rec["postings"]]

        # 加载实体名到 jieba
        entities = [json.loads(l) for l in (PROJECT_ROOT / "data" / "entities_merged.jsonl").read_text("utf-8").splitlines() if l.strip()]
        for e in entities:
            jieba.add_word(e["name"])
            for alias in e.get("aliases", []):
                if len(alias) >= 2:
                    jieba.add_word(alias)

    def search(self, query: str, top_k: int = 10, doc_types: list[str] | None = None) -> list[dict[str, Any]]:
        tokens = [t for t in jieba.cut_for_search(query) if len(t) >= 2]
        if not tokens:
            return []

        scores: dict[int, float] = defaultdict(float)
        for term in tokens:
            postings = self.inverted.get(term)
            if not postings:
                continue
            df = len(postings)
            idf = math.log((self.N - df + 0.5) / (df + 0.5) + 1)
            for doc_idx, tf in postings:
                dl = self.doc_lengths[doc_idx]
                tf_norm = (tf * (self.k1 + 1)) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avg_dl))
                scores[doc_idx] += idf * tf_norm

        if doc_types:
            scores = {i: s for i, s in scores.items() if self.doc_meta[i]["doc_type"] in doc_types}

        ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
        results = []
        for rank, (idx, score) in enumerate(ranked, 1):
            results.append({
                "rank": rank,
                "score": round(score, 4),
                "doc_id": self.doc_meta[idx]["doc_id"],
                "doc_type": self.doc_meta[idx]["doc_type"],
                "metadata": self.doc_meta[idx]["metadata"],
                "text": self.texts[idx]["text"],
            })
        return results


def format_result(r: dict[str, Any], verbose: bool = False) -> str:
    from scripts.search_vector import DOC_TYPE_LABELS
    label = DOC_TYPE_LABELS.get(r["doc_type"], r["doc_type"])
    text = r["text"]
    if not verbose:
        text = text[:150].replace("\n", " ")
        if len(r["text"]) > 150:
            text += "..."
    meta_parts = []
    m = r["metadata"]
    if "chapter_no" in m:
        meta_parts.append(f"ch{m['chapter_no']}")
    if "name" in m:
        meta_parts.append(m["name"])
    meta_str = " ".join(meta_parts)
    return f"  {r['rank']:>2}. [{label}] score={r['score']:.4f} {meta_str}\n      {text}"


DOC_TYPE_LABELS = {
    "chunk": "原文",
    "chapter_summary": "章节摘要",
    "range_summary": "阶段摘要",
    "entity": "实体",
    "event": "事件",
    "character_arc": "角色线",
}


def format_result(r: dict[str, Any], verbose: bool = False) -> str:
    label = DOC_TYPE_LABELS.get(r["doc_type"], r["doc_type"])
    text = r["text"]
    if not verbose:
        text = text[:150].replace("\n", " ")
        if len(r["text"]) > 150:
            text += "..."
    meta_parts = []
    m = r["metadata"]
    if "chapter_no" in m:
        meta_parts.append(f"ch{m['chapter_no']}")
    if "name" in m:
        meta_parts.append(m["name"])
    meta_str = " ".join(meta_parts)
    return f"  {r['rank']:>2}. [{label}] score={r['score']:.4f} {meta_str}\n      {text}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="全文检索测试工具")
    parser.add_argument("query", nargs="?", default="", help="查询文本，留空进入交互模式")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--type", nargs="+", dest="doc_types", default=None)
    parser.add_argument("--verbose", "-v", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    searcher = FulltextSearcher(INDEX_DIR)
    print(f"索引加载完成: {searcher.N} 条文档, {len(searcher.inverted)} 词")

    if not args.query:
        print("全文检索交互模式（输入 q 退出）")
        while True:
            try:
                query = input("查询> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not query or query.lower() == "q":
                break
            results = searcher.search(query, top_k=args.top_k, doc_types=args.doc_types)
            print(f'\n"{query}" 共 {len(results)} 条结果:\n')
            for r in results:
                print(format_result(r, verbose=args.verbose))
            print()
    else:
        results = searcher.search(args.query, top_k=args.top_k, doc_types=args.doc_types)
        print(f'\n"{args.query}" 共 {len(results)} 条结果:\n')
        for r in results:
            print(format_result(r, verbose=args.verbose))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
