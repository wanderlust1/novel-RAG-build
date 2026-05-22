#!/usr/bin/env python3
"""向量检索测试工具。

用法：
  python3 scripts/search_vector.py "令狐冲为什么被逐出华山派"
  python3 scripts/search_vector.py "任盈盈是谁" --top-k 20
  python3 scripts/search_vector.py "辟邪剑谱的来历" --type entity event
  python3 scripts/search_vector.py "第10章发生了什么" --type chapter_summary
  python3 scripts/search_vector.py  # 交互模式
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from zhipuai import ZhipuAI

from api_config import get_zhipuai_api_key


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = PROJECT_ROOT / "data" / "vector_index"
EMBEDDING_MODEL = "embedding-3"

DOC_TYPE_LABELS = {
    "chunk": "原文",
    "chapter_summary": "章节摘要",
    "range_summary": "阶段摘要",
    "entity": "实体",
    "event": "事件",
    "character_arc": "角色线",
}


class VectorSearcher:
    def __init__(self, index_dir: Path, api_key: str):
        self.vectors = np.load(index_dir / "vectors.npy")
        self.meta = [json.loads(l) for l in (index_dir / "doc_meta.jsonl").read_text("utf-8").splitlines() if l.strip()]
        self.texts = [json.loads(l) for l in (index_dir / "doc_texts.jsonl").read_text("utf-8").splitlines() if l.strip()]
        # 预计算归一化向量
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1
        self.normed_vectors = self.vectors / norms
        self.client = ZhipuAI(api_key=api_key)

    def search(
        self,
        query: str,
        top_k: int = 10,
        doc_types: list[str] | None = None,
        chapter_range: tuple[int, int] | None = None,
    ) -> list[dict[str, Any]]:
        q_vec = np.array(
            self.client.embeddings.create(model=EMBEDDING_MODEL, input=[query]).data[0].embedding,
            dtype=np.float32,
        )
        q_norm = q_vec / (np.linalg.norm(q_vec) or 1)
        scores = self.normed_vectors @ q_norm

        # 过滤
        if doc_types or chapter_range:
            for i, m in enumerate(self.meta):
                if doc_types and m["doc_type"] not in doc_types:
                    scores[i] = -1
                if chapter_range:
                    ch = m["metadata"].get("chapter_no")
                    chs = m["metadata"].get("chapter_nos", [])
                    if ch is not None:
                        if not (chapter_range[0] <= ch <= chapter_range[1]):
                            scores[i] = -1
                    elif chs:
                        if not any(chapter_range[0] <= c <= chapter_range[1] for c in chs):
                            scores[i] = -1

        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            if scores[idx] < 0:
                break
            results.append({
                "rank": len(results) + 1,
                "score": float(scores[idx]),
                "doc_id": self.meta[idx]["doc_id"],
                "doc_type": self.meta[idx]["doc_type"],
                "metadata": self.meta[idx]["metadata"],
                "text": self.texts[idx]["text"],
            })
        return results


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
    if "chapter_nos" in m:
        meta_parts.append(f"ch{m['chapter_nos']}")
    if "name" in m:
        meta_parts.append(m["name"])
    if "range" in m:
        meta_parts.append(m["range"])
    if "character" in m:
        meta_parts.append(m["character"])
    meta_str = " ".join(meta_parts)

    return f"  {r['rank']:>2}. [{label}] score={r['score']:.4f} {meta_str}\n      {text}"


def interactive_mode(searcher: VectorSearcher, top_k: int, doc_types: list[str] | None, verbose: bool) -> None:
    print("向量检索交互模式（输入 q 退出）")
    print(f"参数: top_k={top_k}, doc_types={doc_types or '全部'}")
    print()
    while True:
        try:
            query = input("查询> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query or query.lower() == "q":
            break
        results = searcher.search(query, top_k=top_k, doc_types=doc_types)
        print(f'\n"{query}" 共 {len(results)} 条结果:\n')
        for r in results:
            print(format_result(r, verbose=verbose))
        print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="向量检索测试工具")
    parser.add_argument("query", nargs="?", default="", help="查询文本，留空进入交互模式")
    parser.add_argument("--top-k", type=int, default=10, help="返回条数")
    parser.add_argument("--type", nargs="+", dest="doc_types", default=None,
                        help="限定文档类型: chunk chapter_summary range_summary entity event character_arc")
    parser.add_argument("--chapter", type=str, default=None,
                        help="限定章节范围，如 1-10 或 5")
    parser.add_argument("--verbose", "-v", action="store_true", help="显示完整文本")
    parser.add_argument("--api-key", default=None, help="可选；未传时从环境变量或 config/api_keys.json 读取")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    api_key = (args.api_key or get_zhipuai_api_key()).strip()
    if not api_key:
        raise ValueError("未提供 API key，请传入 --api-key，或设置 ZHIPUAI_API_KEY，或在 config/api_keys.json 中配置 zhipuai_api_key")
    searcher = VectorSearcher(INDEX_DIR, api_key)
    print(f"索引加载完成: {len(searcher.meta)} 条文档")

    chapter_range = None
    if args.chapter:
        parts = args.chapter.split("-")
        if len(parts) == 2:
            chapter_range = (int(parts[0]), int(parts[1]))
        else:
            chapter_range = (int(parts[0]), int(parts[0]))

    if not args.query:
        interactive_mode(searcher, args.top_k, args.doc_types, args.verbose)
    else:
        results = searcher.search(args.query, top_k=args.top_k, doc_types=args.doc_types, chapter_range=chapter_range)
        print(f'\n"{args.query}" 共 {len(results)} 条结果:\n')
        for r in results:
            print(format_result(r, verbose=args.verbose))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
