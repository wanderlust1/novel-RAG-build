#!/usr/bin/env python3
"""第 18 步：检索评测。

对测试问题集执行向量检索 + 全文检索，生成评测报告。
不使用 LLM 评分——仅基于关键词命中率和文档类型命中统计。
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np
import jieba
from zhipuai import ZhipuAI

from api_config import get_zhipuai_api_key

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
VECTOR_INDEX_DIR = DATA_DIR / "vector_index"
FULLTEXT_INDEX_DIR = DATA_DIR / "fulltext_index"
DB_PATH = DATA_DIR / "metadata.db"
TEST_QUESTIONS_PATH = DATA_DIR / "test_questions.json"
OUTPUT_DIR = DATA_DIR / "eval"

EMBEDDING_MODEL = "embedding-3"
TOP_K = 10


class VectorSearcher:
    def __init__(self, index_dir: Path, client: ZhipuAI):
        self.vectors = np.load(index_dir / "vectors.npy")
        self.meta = [json.loads(l) for l in (index_dir / "doc_meta.jsonl").read_text("utf-8").splitlines() if l.strip()]
        self.texts = [json.loads(l) for l in (index_dir / "doc_texts.jsonl").read_text("utf-8").splitlines() if l.strip()]
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1
        self.normed_vectors = self.vectors / norms
        self.client = client

    def search(self, query: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
        q_vec = np.array(
            self.client.embeddings.create(model=EMBEDDING_MODEL, input=[query]).data[0].embedding,
            dtype=np.float32,
        )
        q_norm = q_vec / (np.linalg.norm(q_vec) or 1)
        scores = self.normed_vectors @ q_norm
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            results.append({
                "score": float(scores[idx]),
                "doc_id": self.meta[idx]["doc_id"],
                "doc_type": self.meta[idx]["doc_type"],
                "metadata": self.meta[idx]["metadata"],
                "text": self.texts[idx]["text"],
            })
        return results


class FulltextSearcher:
    def __init__(self, index_dir: Path):
        import math
        self.doc_meta = json.loads((index_dir / "doc_meta.json").read_text("utf-8"))
        self.texts = [json.loads(l) for l in (index_dir / "doc_texts.jsonl").read_text("utf-8").splitlines() if l.strip()]
        stats = json.loads((index_dir / "index_stats.json").read_text("utf-8"))
        self.doc_lengths = stats["doc_lengths"]
        self.avg_dl = stats["avg_doc_length"]
        self.k1 = stats["bm25_k1"]
        self.b = stats["bm25_b"]
        self.N = stats["total_docs"]
        self.inverted: dict[str, list[tuple[int, int]]] = {}
        for line in (index_dir / "inverted_index.jsonl").read_text("utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            self.inverted[rec["term"]] = [tuple(p) for p in rec["postings"]]

    def search(self, query: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
        import math
        from collections import defaultdict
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
        ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
        results = []
        for idx, score in ranked:
            results.append({
                "score": round(score, 4),
                "doc_id": self.doc_meta[idx]["doc_id"],
                "doc_type": self.doc_meta[idx]["doc_type"],
                "metadata": self.doc_meta[idx]["metadata"],
                "text": self.texts[idx]["text"],
            })
        return results


def keyword_hit_rate(results: list[dict[str, Any]], keywords: list[str]) -> float:
    """Top-K 结果中包含至少一个关键词的文档比例。"""
    if not results or not keywords:
        return 0.0
    hits = 0
    for r in results:
        text = r["text"]
        if any(kw in text for kw in keywords):
            hits += 1
    return hits / len(results)


def type_hit(results: list[dict[str, Any]], expected_type: str) -> bool:
    """Top-K 中是否有期望类型的文档。"""
    return any(r["doc_type"] == expected_type for r in results)


def intent_route(question: str, db_path: Path) -> list[dict[str, Any]]:
    """意图路由：章节号/范围查询走 metadata.db。"""
    import re
    results = []
    conn = sqlite3.connect(str(db_path))

    # "第X章" 精确查询
    m = re.search(r'第(\d+)章', question)
    if m:
        ch_no = int(m.group(1))
        row = conn.execute("SELECT chapter_id, title, summary, one_sentence FROM chapters WHERE chapter_no=?", (ch_no,)).fetchone()
        if row:
            results.append({
                "score": 100.0,
                "doc_id": f"summary_{row[0]}",
                "doc_type": "chapter_summary",
                "metadata": {"chapter_no": ch_no},
                "text": f"第{ch_no}章 {row[1]}\n{row[2]}",
            })

    # 人物首次出场查询
    m = re.search(r'(.{2,6})(第一次出场|首次出场|首次出现|第一次出现)', question)
    if m:
        name = m.group(1).strip()
        row = conn.execute("SELECT entity_id, name, type, description, first_chapter FROM entities WHERE name=?", (name,)).fetchone()
        if not row:
            row = conn.execute("SELECT e.entity_id, e.name, e.type, e.description, e.first_chapter FROM entity_aliases a JOIN entities e ON a.entity_id=e.entity_id WHERE a.alias=?", (name,)).fetchone()
        if row:
            results.append({
                "score": 100.0,
                "doc_id": row[0],
                "doc_type": "entity",
                "metadata": {"name": row[1], "first_chapter": row[4]},
                "text": f"{row[1]}（{row[2]}）{row[3] or ''}",
            })

    # "前X章" 范围查询
    m = re.search(r'前(\d+)章', question)
    if m:
        n = int(m.group(1))
        rows = conn.execute("SELECT range_label, summary FROM range_summaries WHERE range_type IN ('per_5','per_10','full')").fetchall()
        if not rows:
            rows = conn.execute("SELECT range_label, summary FROM range_summaries").fetchall()
        for row in rows:
            range_label = row[0]
            # 检查范围是否在前N章内，如 "1-5", "1-10"
            rm = re.match(r'(\d+)-(\d+)', range_label)
            if rm and int(rm.group(1)) == 1 and int(rm.group(2)) <= n:
                results.append({
                    "score": 99.0,
                    "doc_id": f"range_{range_label}",
                    "doc_type": "range_summary",
                    "metadata": {"range": range_label},
                    "text": f"第{range_label}章摘要 {row[1]}",
                })
            elif range_label == "full" or range_label == "全书":
                results.append({
                    "score": 50.0,
                    "doc_id": "range_full",
                    "doc_type": "range_summary",
                    "metadata": {"range": "full"},
                    "text": f"全书主线摘要 {row[1]}",
                })

    conn.close()
    return results


def evaluate(questions: list[dict[str, Any]], vec_searcher: VectorSearcher, ft_searcher: FulltextSearcher) -> list[dict[str, Any]]:
    results = []
    for i, q in enumerate(questions):
        print(f"  [{i+1}/{len(questions)}] {q['question'][:30]}...", flush=True)
        vec_results = vec_searcher.search(q["question"])
        ft_results = ft_searcher.search(q["question"])
        route_results = intent_route(q["question"], DB_PATH)

        vec_kw_hit = keyword_hit_rate(vec_results, q.get("keywords", []))
        ft_kw_hit = keyword_hit_rate(ft_results, q.get("keywords", []))
        vec_type_hit = type_hit(vec_results, q.get("expected_type", ""))
        ft_type_hit = type_hit(ft_results, q.get("expected_type", ""))

        # 合并去重（路由优先 > 向量 > 全文）
        seen_ids = set()
        merged = []
        for r in route_results + vec_results + ft_results:
            if r["doc_id"] not in seen_ids:
                seen_ids.add(r["doc_id"])
                merged.append(r)
        merged_kw_hit = keyword_hit_rate(merged[:TOP_K], q.get("keywords", []))

        entry = {
            "id": q["id"],
            "category": q["category"],
            "question": q["question"],
            "keywords": q.get("keywords", []),
            "expected_type": q.get("expected_type", ""),
            "vector_keyword_hit_rate": round(vec_kw_hit, 3),
            "fulltext_keyword_hit_rate": round(ft_kw_hit, 3),
            "merged_keyword_hit_rate": round(merged_kw_hit, 3),
            "vector_type_hit": vec_type_hit,
            "fulltext_type_hit": ft_type_hit,
            "vector_top3": [{"doc_id": r["doc_id"], "doc_type": r["doc_type"], "score": r["score"], "text": r["text"][:100]} for r in vec_results[:3]],
            "fulltext_top3": [{"doc_id": r["doc_id"], "doc_type": r["doc_type"], "score": r["score"], "text": r["text"][:100]} for r in ft_results[:3]],
        }
        results.append(entry)
    return results


def generate_report(eval_results: list[dict[str, Any]]) -> str:
    lines = ["# 检索评测报告\n"]

    # 总体指标
    vec_kw_avg = sum(r["vector_keyword_hit_rate"] for r in eval_results) / len(eval_results)
    ft_kw_avg = sum(r["fulltext_keyword_hit_rate"] for r in eval_results) / len(eval_results)
    merged_kw_avg = sum(r["merged_keyword_hit_rate"] for r in eval_results) / len(eval_results)
    vec_type_avg = sum(1 for r in eval_results if r["vector_type_hit"]) / len(eval_results)
    ft_type_avg = sum(1 for r in eval_results if r["fulltext_type_hit"]) / len(eval_results)

    lines.append("## 总体指标\n")
    lines.append(f"| 指标 | 向量检索 | 全文检索 | 融合 |")
    lines.append(f"|------|---------|---------|------|")
    lines.append(f"| 关键词命中率（Top-10 平均） | {vec_kw_avg:.1%} | {ft_kw_avg:.1%} | {merged_kw_avg:.1%} |")
    lines.append(f"| 期望类型命中率 | {vec_type_avg:.1%} | {ft_type_avg:.1%} | - |")
    lines.append("")

    # 按类别分组
    from collections import defaultdict
    by_cat: dict[str, list] = defaultdict(list)
    for r in eval_results:
        by_cat[r["category"]].append(r)

    lines.append("## 按类别\n")
    lines.append("| 类别 | 题数 | 向量KW命中 | 全文KW命中 | 融合KW命中 |")
    lines.append("|------|------|-----------|-----------|-----------|")
    for cat, items in by_cat.items():
        v = sum(r["vector_keyword_hit_rate"] for r in items) / len(items)
        f = sum(r["fulltext_keyword_hit_rate"] for r in items) / len(items)
        m = sum(r["merged_keyword_hit_rate"] for r in items) / len(items)
        lines.append(f"| {cat} | {len(items)} | {v:.1%} | {f:.1%} | {m:.1%} |")
    lines.append("")

    # Bad cases
    bad_cases = [r for r in eval_results if r["merged_keyword_hit_rate"] < 0.3]
    if bad_cases:
        lines.append("## Bad Cases（融合命中率 < 30%）\n")
        for r in bad_cases:
            lines.append(f"- **{r['id']}** [{r['category']}] {r['question']}")
            lines.append(f"  - 向量={r['vector_keyword_hit_rate']:.1%}, 全文={r['fulltext_keyword_hit_rate']:.1%}")
    else:
        lines.append("## Bad Cases\n\n无（所有问题融合命中率均 ≥ 30%）\n")

    return "\n".join(lines)


def main() -> int:
    api_key = get_zhipuai_api_key().strip()
    if not api_key:
        print("错误：未配置 ZhipuAI API key")
        return 1

    client = ZhipuAI(api_key=api_key)

    # 加载实体名到 jieba
    entities = [json.loads(l) for l in (DATA_DIR / "entities_merged.jsonl").read_text("utf-8").splitlines() if l.strip()]
    for e in entities:
        jieba.add_word(e["name"])
        for alias in e.get("aliases", []):
            if len(alias) >= 2:
                jieba.add_word(alias)

    print("加载向量索引...")
    vec_searcher = VectorSearcher(VECTOR_INDEX_DIR, client)
    print("加载全文索引...")
    ft_searcher = FulltextSearcher(FULLTEXT_INDEX_DIR)

    questions = json.loads(TEST_QUESTIONS_PATH.read_text("utf-8"))
    print(f"测试问题: {len(questions)} 条\n")

    print("开始评测...")
    eval_results = evaluate(questions, vec_searcher, ft_searcher)

    # 保存
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / "retrieval_debug.jsonl").open("w", encoding="utf-8") as f:
        for r in eval_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    bad_cases = [r for r in eval_results if r["merged_keyword_hit_rate"] < 0.3]
    with (OUTPUT_DIR / "bad_cases.jsonl").open("w", encoding="utf-8") as f:
        for r in bad_cases:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = generate_report(eval_results)
    (OUTPUT_DIR / "eval_report.md").write_text(report, encoding="utf-8")

    print(f"\n评测完成:")
    print(f"  报告: {OUTPUT_DIR / 'eval_report.md'}")
    print(f"  详情: {OUTPUT_DIR / 'retrieval_debug.jsonl'}")
    print(f"  Bad cases: {len(bad_cases)} 条")

    # 打印总体指标
    vec_kw_avg = sum(r["vector_keyword_hit_rate"] for r in eval_results) / len(eval_results)
    ft_kw_avg = sum(r["fulltext_keyword_hit_rate"] for r in eval_results) / len(eval_results)
    merged_kw_avg = sum(r["merged_keyword_hit_rate"] for r in eval_results) / len(eval_results)
    print(f"\n  关键词命中率: 向量={vec_kw_avg:.1%}, 全文={ft_kw_avg:.1%}, 融合={merged_kw_avg:.1%}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
