#!/usr/bin/env python3
"""小说专家 Agent 查询工具。

用法：
  python3 scripts/query.py "令狐冲为什么被逐出华山派"
  python3 scripts/query.py "第5章发生了什么" --top-k 8
  python3 scripts/query.py --no-llm "独孤九剑"
  python3 scripts/query.py  # 交互模式
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import jieba
import numpy as np
from zhipuai import ZhipuAI

from api_config import get_zhipuai_api_key, get_deepseek_api_key
from deepseek_client import DeepSeekClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
VECTOR_INDEX_DIR = DATA_DIR / "vector_index"
FULLTEXT_INDEX_DIR = DATA_DIR / "fulltext_index"
DB_PATH = DATA_DIR / "metadata.db"

EMBEDDING_MODEL = "embedding-3"
LLM_MODEL = "deepseek-v4-pro"
RETRIEVAL_TOP_K = 15
RRF_K = 60

DOC_TYPE_LABELS = {
    "chunk": "原文",
    "chapter_summary": "章节摘要",
    "range_summary": "阶段摘要",
    "entity": "实体",
    "event": "事件",
    "character_arc": "角色线",
}

SYSTEM_PROMPT = """你是《笑傲江湖》小说专家。请根据下方提供的参考资料，准确回答用户的问题。

要求：
1. 仅基于参考资料中的信息回答，不要编造。
2. 如果参考资料不足以回答问题，请明确说明。
3. 回答应简洁有条理，必要时引用原文。
4. 如果问题涉及具体章节，请标注章节号。
5. 正文中不要出现"根据参考资料[x]"之类的引用标注。
6. 在回答正文结束后，另起一行输出"---"分隔线，然后列出"参考来源："，逐条列出你实际使用的参考资料编号和关键信息摘要（一句话），格式如：
   [1] 第18章 岳不群逐令狐冲出师门
   [3] 实体：令狐冲——华山派大弟子"""


# ═══════════════════════════════════════════════════════════════════
# 检索器
# ═══════════════════════════════════════════════════════════════════

class VectorSearcher:
    def __init__(self, index_dir: Path, client: ZhipuAI):
        self.vectors = np.load(index_dir / "vectors.npy")
        self.meta = [json.loads(l) for l in (index_dir / "doc_meta.jsonl").read_text("utf-8").splitlines() if l.strip()]
        self.texts = [json.loads(l) for l in (index_dir / "doc_texts.jsonl").read_text("utf-8").splitlines() if l.strip()]
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1
        self.normed_vectors = self.vectors / norms
        self.client = client

    def search(self, query: str, top_k: int = RETRIEVAL_TOP_K) -> tuple[list[dict[str, Any]], float]:
        t0 = time.time()
        q_vec = np.array(
            self.client.embeddings.create(model=EMBEDDING_MODEL, input=[query]).data[0].embedding,
            dtype=np.float32,
        )
        embed_time = time.time() - t0
        q_norm = q_vec / (np.linalg.norm(q_vec) or 1)
        scores = self.normed_vectors @ q_norm
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            results.append({
                "doc_id": self.meta[idx]["doc_id"],
                "doc_type": self.meta[idx]["doc_type"],
                "score": float(scores[idx]),
                "metadata": self.meta[idx]["metadata"],
                "text": self.texts[idx]["text"],
            })
        return results, embed_time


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
        self.inverted: dict[str, list[tuple[int, int]]] = {}
        for line in (index_dir / "inverted_index.jsonl").read_text("utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            self.inverted[rec["term"]] = [tuple(p) for p in rec["postings"]]

    def search(self, query: str, top_k: int = RETRIEVAL_TOP_K) -> list[dict[str, Any]]:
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
                "doc_id": self.doc_meta[idx]["doc_id"],
                "doc_type": self.doc_meta[idx]["doc_type"],
                "score": round(score, 4),
                "metadata": self.doc_meta[idx]["metadata"],
                "text": self.texts[idx]["text"],
            })
        return results


# ═══════════════════════════════════════════════════════════════════
# 意图路由
# ═══════════════════════════════════════════════════════════════════

INTENT_PROMPT = """你是一个查询意图分类器。根据用户关于《笑傲江湖》的问题，判断是否需要精确查询。

可识别的意图类型：
1. chapter_query — 询问某一章或某几章的内容。提取 chapter_nos（整数列表）。
2. range_query — 询问某个范围/阶段的剧情，如"前10章"、"中期剧情"。提取 chapter_range（如 [1,10]）。
3. entity_lookup — 查询某个人物、门派、武功、物品的信息。提取 entity_name。
4. character_first_appearance — 询问某人物首次出场/登场。提取 entity_name。
5. character_arc — 询问某人物的经历、成长、命运变化。提取 entity_name。
6. general — 通用问题，不需要精确查询。

输出 JSON（可以有多个意图）：
{"intents": [{"type": "...", "params": {...}, "reason": "一句话说明"}]}

示例：
问题："令狐冲在第18章做了什么" → {"intents": [{"type": "chapter_query", "params": {"chapter_nos": [18]}, "reason": "询问第18章内容"}, {"type": "entity_lookup", "params": {"entity_name": "令狐冲"}, "reason": "涉及令狐冲"}]}
问题："东方不败是谁" → {"intents": [{"type": "entity_lookup", "params": {"entity_name": "东方不败"}, "reason": "查询人物信息"}]}
问题："辟邪剑谱的来历" → {"intents": [{"type": "entity_lookup", "params": {"entity_name": "辟邪剑谱"}, "reason": "查询物品信息"}]}
问题："笑傲江湖的主旨是什么" → {"intents": [{"type": "general", "params": {}, "reason": "通用问题"}]}

只输出 JSON，不要其他内容。"""


def intent_route(question: str, llm_client: DeepSeekClient) -> tuple[list[dict[str, Any]], list[str]]:
    """LLM 意图识别 + metadata.db 精确查询。"""
    # Step 1: LLM 分类
    t0 = time.time()
    raw = llm_client.chat(
        messages=[
            {"role": "system", "content": INTENT_PROMPT},
            {"role": "user", "content": question},
        ],
        model=LLM_MODEL,
        temperature=0.0,
        max_tokens=512,
    )
    llm_time = time.time() - t0

    from llm_json import parse_json_output
    parsed = parse_json_output(raw)
    if not parsed or "intents" not in parsed:
        return [], [f"意图解析失败 ({llm_time:.2f}s)"]

    intent_list = parsed["intents"]
    descriptions = []
    results = []
    conn = sqlite3.connect(str(DB_PATH))

    for intent in intent_list:
        itype = intent.get("type", "general")
        params = intent.get("params", {})
        reason = intent.get("reason", "")

        if itype == "chapter_query":
            chapter_nos = params.get("chapter_nos", [])
            descriptions.append(f"章节查询: 第{'、'.join(str(c) for c in chapter_nos)}章 ({reason})")
            for ch_no in chapter_nos:
                row = conn.execute("SELECT chapter_id, title, summary FROM chapters WHERE chapter_no=?", (ch_no,)).fetchone()
                if row:
                    results.append({
                        "doc_id": f"summary_{row[0]}",
                        "doc_type": "chapter_summary",
                        "score": 999.0,
                        "metadata": {"chapter_no": ch_no},
                        "text": f"第{ch_no}章 {row[1]}\n{row[2]}",
                    })

        elif itype == "range_query":
            ch_range = params.get("chapter_range", [])
            if len(ch_range) == 2:
                lo, hi = ch_range
                descriptions.append(f"范围查询: 第{lo}-{hi}章 ({reason})")
                rows = conn.execute("SELECT range_label, range_type, summary FROM range_summaries").fetchall()
                for row in rows:
                    range_label, range_type, summary = row
                    import re as _re
                    rm = _re.match(r'(\d+)-(\d+)', range_label)
                    if rm:
                        r_lo, r_hi = int(rm.group(1)), int(rm.group(2))
                        if r_lo >= lo and r_hi <= hi:
                            results.append({
                                "doc_id": f"range_{range_label}",
                                "doc_type": "range_summary",
                                "score": 999.0,
                                "metadata": {"range": range_label},
                                "text": f"第{range_label}章摘要 {summary}",
                            })

        elif itype == "character_first_appearance":
            name = params.get("entity_name", "")
            descriptions.append(f"人物出场查询: {name} ({reason})")
            row = conn.execute("SELECT entity_id, name, type, description, first_chapter FROM entities WHERE name=?", (name,)).fetchone()
            if not row:
                row = conn.execute(
                    "SELECT e.entity_id, e.name, e.type, e.description, e.first_chapter "
                    "FROM entity_aliases a JOIN entities e ON a.entity_id=e.entity_id WHERE a.alias=?",
                    (name,)
                ).fetchone()
            if row:
                results.append({
                    "doc_id": row[0],
                    "doc_type": "entity",
                    "score": 999.0,
                    "metadata": {"name": row[1], "first_chapter": row[4]},
                    "text": f"{row[1]}（{row[2]}）{row[3] or ''}",
                })

        elif itype == "entity_lookup":
            name = params.get("entity_name", "")
            descriptions.append(f"实体查询: {name} ({reason})")
            row = conn.execute("SELECT entity_id, name, type, description FROM entities WHERE name=?", (name,)).fetchone()
            if not row:
                row = conn.execute(
                    "SELECT e.entity_id, e.name, e.type, e.description "
                    "FROM entity_aliases a JOIN entities e ON a.entity_id=e.entity_id WHERE a.alias=?",
                    (name,)
                ).fetchone()
            if row:
                results.append({
                    "doc_id": row[0],
                    "doc_type": "entity",
                    "score": 999.0,
                    "metadata": {"name": row[1]},
                    "text": f"{row[1]}（{row[2]}）{row[3] or ''}",
                })

        elif itype == "character_arc":
            name = params.get("entity_name", "")
            descriptions.append(f"角色经历查询: {name} ({reason})")
            row = conn.execute("SELECT character, arc_summary FROM character_arcs WHERE character=?", (name,)).fetchone()
            if row:
                results.append({
                    "doc_id": f"arc_{row[0]}",
                    "doc_type": "character_arc",
                    "score": 999.0,
                    "metadata": {"character": row[0]},
                    "text": f"{row[0]}成长线\n{row[1]}",
                })

        elif itype == "general":
            descriptions.append(f"通用检索 ({reason})")

    conn.close()
    descriptions.insert(0, f"LLM 意图识别耗时: {llm_time:.2f}s")
    return results, descriptions


# ═══════════════════════════════════════════════════════════════════
# RRF 融合
# ═══════════════════════════════════════════════════════════════════

def rrf_fuse(
    route_results: list[dict[str, Any]],
    vec_results: list[dict[str, Any]],
    ft_results: list[dict[str, Any]],
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """RRF 融合排序。意图路由结果强制置顶。"""
    doc_map: dict[str, dict[str, Any]] = {}
    rrf_scores: dict[str, float] = defaultdict(float)

    # 意图路由结果
    for r in route_results:
        doc_map[r["doc_id"]] = r
        rrf_scores[r["doc_id"]] = 999.0

    # 向量检索
    for rank, r in enumerate(vec_results, 1):
        if r["doc_id"] not in doc_map:
            doc_map[r["doc_id"]] = r
        rrf_scores[r["doc_id"]] += 1.0 / (RRF_K + rank)

    # 全文检索
    for rank, r in enumerate(ft_results, 1):
        if r["doc_id"] not in doc_map:
            doc_map[r["doc_id"]] = r
        rrf_scores[r["doc_id"]] += 1.0 / (RRF_K + rank)

    ranked = sorted(rrf_scores.items(), key=lambda x: -x[1])[:top_k]
    return [doc_map[doc_id] for doc_id, _ in ranked]


# ═══════════════════════════════════════════════════════════════════
# 输出格式
# ═══════════════════════════════════════════════════════════════════

def print_header(question: str) -> None:
    print("\n" + "═" * 50)
    print(f" 问题: {question}")
    print("═" * 50)


def print_step(step: int, title: str) -> None:
    print(f"\n[步骤{step}] {title}")


def print_results_preview(results: list[dict[str, Any]], limit: int = 3) -> None:
    for i, r in enumerate(results[:limit], 1):
        label = DOC_TYPE_LABELS.get(r["doc_type"], r["doc_type"])
        meta_hint = ""
        m = r.get("metadata", {})
        if "chapter_no" in m:
            meta_hint = f" ch{m['chapter_no']}"
        elif "name" in m:
            meta_hint = f" {m['name']}"
        text_preview = r["text"][:60].replace("\n", " ")
        print(f"    {i}. [{label}{meta_hint}] score={r['score']:.4f} \"{text_preview}...\"")


def format_context(results: list[dict[str, Any]]) -> str:
    parts = []
    for i, r in enumerate(results, 1):
        label = DOC_TYPE_LABELS.get(r["doc_type"], r["doc_type"])
        meta_hint = ""
        m = r.get("metadata", {})
        if "chapter_no" in m:
            meta_hint = f", 第{m['chapter_no']}章"
        elif "name" in m:
            meta_hint = f", {m['name']}"
        elif "range" in m:
            meta_hint = f", 第{m['range']}章"
        parts.append(f"[{i}] (类型: {label}{meta_hint})\n{r['text']}")
    return "\n\n".join(parts)


# ═══════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════

def query_pipeline(
    question: str,
    vec_searcher: VectorSearcher,
    ft_searcher: FulltextSearcher,
    llm_client: DeepSeekClient,
    top_k: int = 8,
    verbose: bool = False,
    no_llm: bool = False,
) -> str:
    print_header(question)

    # Step 1: 意图路由
    print_step(1, "意图分析 (LLM)")
    if no_llm:
        route_results, intents = [], ["跳过（--no-llm 模式）"]
    else:
        route_results, intents = intent_route(question, llm_client)
    for desc in intents:
        print(f"  • {desc}")
    if route_results:
        print(f"  • 精确匹配结果: {len(route_results)} 条")

    # Step 2: 向量检索
    print_step(2, "向量检索 (embedding-3)")
    t0 = time.time()
    vec_results, embed_time = vec_searcher.search(question)
    vec_time = time.time() - t0
    print(f"  • 查询向量化: {embed_time:.2f}s")
    print(f"  • 检索耗时: {vec_time:.2f}s")
    print(f"  • 命中文档: {len(vec_results)} 条")
    print(f"  • Top-3 预览:")
    print_results_preview(vec_results)

    # Step 3: 全文检索
    print_step(3, "全文检索 (BM25)")
    t0 = time.time()
    ft_results = ft_searcher.search(question)
    ft_time = time.time() - t0
    print(f"  • 检索耗时: {ft_time:.3f}s")
    print(f"  • 命中文档: {len(ft_results)} 条")
    print(f"  • Top-3 预览:")
    print_results_preview(ft_results)

    # Step 4: 融合排序
    print_step(4, f"融合排序 (RRF k={RRF_K})")
    all_doc_ids = set(r["doc_id"] for r in route_results + vec_results + ft_results)
    print(f"  • 去重后文档: {len(all_doc_ids)} 条")
    fused = rrf_fuse(route_results, vec_results, ft_results, top_k=top_k)
    context_text = format_context(fused)
    context_chars = sum(len(r["text"]) for r in fused)
    print(f"  • 选取 top-{len(fused)} 作为上下文")
    print(f"  • 上下文总字数: {context_chars}")

    if verbose:
        print("\n  [上下文详情]")
        for i, r in enumerate(fused, 1):
            label = DOC_TYPE_LABELS.get(r["doc_type"], r["doc_type"])
            print(f"  --- [{i}] {label} ---")
            print(f"  {r['text'][:300]}")

    if no_llm:
        print("\n" + "─" * 50)
        print("(--no-llm 模式，跳过 LLM 生成)")
        print("─" * 50)
        return ""

    # Step 5: LLM 回答
    print_step(5, f"LLM 生成回答 ({LLM_MODEL})")
    user_message = f"参考资料：\n{context_text}\n\n问题：{question}"
    input_chars = len(SYSTEM_PROMPT) + len(user_message)
    print(f"  • 输入字符数: {input_chars}")

    t0 = time.time()
    answer = llm_client.chat(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        model=LLM_MODEL,
        temperature=0.3,
        max_tokens=2048,
    )
    llm_time = time.time() - t0
    print(f"  • 生成耗时: {llm_time:.1f}s")
    print(f"  • 回答字数: {len(answer)}")

    print("\n" + "─" * 50)
    print("回答:")
    print("─" * 50)
    print(answer)
    print("─" * 50)

    return answer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="小说专家 Agent 查询工具")
    parser.add_argument("query", nargs="?", default="", help="问题文本，留空进入交互模式")
    parser.add_argument("--top-k", type=int, default=8, help="融合后取多少条 context")
    parser.add_argument("--verbose", "-v", action="store_true", help="显示完整上下文")
    parser.add_argument("--no-llm", action="store_true", help="仅检索不调用 LLM")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # 初始化
    print("正在加载索引...")
    zhipu_client = ZhipuAI(api_key=get_zhipuai_api_key().strip())
    vec_searcher = VectorSearcher(VECTOR_INDEX_DIR, zhipu_client)
    print(f"  向量索引: {len(vec_searcher.meta)} 条文档")

    # jieba 加载实体词典
    entities = [json.loads(l) for l in (DATA_DIR / "entities_merged.jsonl").read_text("utf-8").splitlines() if l.strip()]
    for e in entities:
        jieba.add_word(e["name"])
        for alias in e.get("aliases", []):
            if len(alias) >= 2:
                jieba.add_word(alias)

    ft_searcher = FulltextSearcher(FULLTEXT_INDEX_DIR)
    print(f"  全文索引: {ft_searcher.N} 条文档, {len(ft_searcher.inverted)} 词")

    llm_client = None
    if not args.no_llm:
        llm_client = DeepSeekClient(model=LLM_MODEL, timeout=120, log_enabled=False)
        print(f"  LLM: {LLM_MODEL}")

    print("加载完成。\n")

    if args.query:
        query_pipeline(args.query, vec_searcher, ft_searcher, llm_client,
                       top_k=args.top_k, verbose=args.verbose, no_llm=args.no_llm)
    else:
        print("交互模式（输入 q 退出）\n")
        while True:
            try:
                question = input("问题> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not question or question.lower() == "q":
                break
            query_pipeline(question, vec_searcher, ft_searcher, llm_client,
                           top_k=args.top_k, verbose=args.verbose, no_llm=args.no_llm)
            print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
