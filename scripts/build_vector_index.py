#!/usr/bin/env python3
"""第 15 步：向量索引构建。

使用智谱 embedding-3 模型对所有文档进行向量化，构建统一向量索引。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from zhipuai import ZhipuAI

from api_config import get_zhipuai_api_key


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

DEFAULT_OUTPUT_DIR = DATA_DIR / "vector_index"
EMBEDDING_MODEL = "embedding-3"
EMBEDDING_DIM = 2048
BATCH_SIZE = 32
MAX_RETRIES = 3
RETRY_DELAY = 2


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def embed_batch(client: ZhipuAI, texts: list[str]) -> list[list[float]]:
    """调用 embedding-3 批量获取向量，带重试。"""
    for attempt in range(MAX_RETRIES):
        try:
            response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
            return [item.embedding for item in response.data]
        except Exception as e:
            print(f"[{_now()}] embedding 失败 attempt={attempt+1}/{MAX_RETRIES}: {e}", flush=True)
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY * (2 ** attempt))
    raise RuntimeError(f"embedding 失败，重试 {MAX_RETRIES} 次")


def prepare_documents() -> list[dict[str, Any]]:
    """收集所有需要向量化的文档，返回统一格式的文档列表。"""
    docs: list[dict[str, Any]] = []

    # 1. 原文 chunk
    chunks = load_jsonl(DATA_DIR / "chunks.jsonl")
    for c in chunks:
        docs.append({
            "doc_id": c["chunk_id"],
            "doc_type": "chunk",
            "text": c["text"],
            "metadata": {
                "chapter_id": c["chapter_id"],
                "chapter_no": c["chapter_no"],
                "chapter_title": c["chapter_title"],
                "char_offset_global": c.get("char_offset_global", 0),
            },
        })

    # 2. 章节摘要
    summaries = load_jsonl(DATA_DIR / "chapter_summaries.jsonl")
    for s in summaries:
        ch_no = s["chapter_no"]
        text = f"第{ch_no}章 {s['title']}\n{s['summary']}"
        docs.append({
            "doc_id": f"summary_{s['chapter_id']}",
            "doc_type": "chapter_summary",
            "text": text,
            "metadata": {
                "chapter_id": s["chapter_id"],
                "chapter_no": s["chapter_no"],
            },
        })

    # 3. 阶段摘要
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
            "metadata": {
                "range": range_label,
                "range_type": range_type,
            },
        })

    # 4. 实体描述
    entities = load_jsonl(DATA_DIR / "entities_merged.jsonl")
    for e in entities:
        aliases_str = "、".join(e.get("aliases", [])[:5])
        text = f"{e['name']}（{e['type']}）"
        if aliases_str:
            text += f"，别名：{aliases_str}"
        text += f"\n{e.get('description', '')}"
        docs.append({
            "doc_id": e["entity_id"],
            "doc_type": "entity",
            "text": text,
            "metadata": {
                "entity_type": e["type"],
                "name": e["name"],
            },
        })

    # 5. 事件描述
    events = load_jsonl(DATA_DIR / "events_merged.jsonl")
    for ev in events:
        participants = [p["name"] for p in ev.get("participants", []) if isinstance(p, dict)]
        text = f"{ev['title']}（{ev.get('event_type', '')}）\n{ev.get('summary', '')}"
        if participants:
            text += f"\n参与者：{'、'.join(participants[:8])}"
        docs.append({
            "doc_id": ev["event_id"],
            "doc_type": "event",
            "text": text,
            "metadata": {
                "chapter_nos": ev.get("chapter_nos", []),
                "event_type": ev.get("event_type", ""),
            },
        })

    # 6. 角色成长线摘要
    arcs = load_jsonl(DATA_DIR / "character_arc_summaries.jsonl")
    for arc in arcs:
        char_name = arc.get("character", "")
        text = f"{char_name}成长线\n{arc.get('arc_summary', '')}"
        docs.append({
            "doc_id": f"arc_{char_name}",
            "doc_type": "character_arc",
            "text": text,
            "metadata": {
                "character": char_name,
            },
        })

    return docs


def build_index(
    client: ZhipuAI,
    docs: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    """批量 embedding 并保存索引。"""
    output_dir.mkdir(parents=True, exist_ok=True)

    texts = [d["text"] for d in docs]
    total = len(texts)
    all_embeddings: list[list[float]] = []

    print(f"开始 embedding，共 {total} 条，batch_size={BATCH_SIZE}")
    for start in range(0, total, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total)
        batch_texts = texts[start:end]
        print(f"[{_now()}] embedding {start+1}-{end}/{total} ...", flush=True)
        embeddings = embed_batch(client, batch_texts)
        all_embeddings.extend(embeddings)

    # 保存向量矩阵
    matrix = np.array(all_embeddings, dtype=np.float32)
    np.save(output_dir / "vectors.npy", matrix)
    print(f"向量矩阵: {matrix.shape} -> {output_dir / 'vectors.npy'}")

    # 保存文档元数据（不含 text，检索时按需从原文件加载）
    meta_records = []
    for i, d in enumerate(docs):
        meta_records.append({
            "index": i,
            "doc_id": d["doc_id"],
            "doc_type": d["doc_type"],
            "text_preview": d["text"][:100],
            "metadata": d["metadata"],
        })
    write_jsonl(output_dir / "doc_meta.jsonl", meta_records)
    print(f"文档元数据: {len(meta_records)} 条 -> {output_dir / 'doc_meta.jsonl'}")

    # 保存完整文本（检索后用于拼装上下文）
    text_records = [{"index": i, "doc_id": d["doc_id"], "text": d["text"]} for i, d in enumerate(docs)]
    write_jsonl(output_dir / "doc_texts.jsonl", text_records)
    print(f"完整文本: {len(text_records)} 条 -> {output_dir / 'doc_texts.jsonl'}")

    # 保存索引信息
    index_info = {
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dim": EMBEDDING_DIM,
        "total_docs": total,
        "doc_type_counts": {},
    }
    from collections import Counter
    type_counts = Counter(d["doc_type"] for d in docs)
    index_info["doc_type_counts"] = dict(type_counts.most_common())
    (output_dir / "index_info.json").write_text(
        json.dumps(index_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"索引信息: {output_dir / 'index_info.json'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="第 15 步：向量索引构建")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--api-key", default=None, help="可选；未传时从环境变量或 config/api_keys.json 读取")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    api_key = (args.api_key or get_zhipuai_api_key()).strip()
    if not api_key:
        raise ValueError("未提供 API key，请传入 --api-key，或设置 ZHIPUAI_API_KEY，或在 config/api_keys.json 中配置 zhipuai_api_key")
    client = ZhipuAI(api_key=api_key)

    docs = prepare_documents()
    from collections import Counter
    type_counts = Counter(d["doc_type"] for d in docs)
    print("文档统计:")
    for dtype, count in type_counts.most_common():
        print(f"  {dtype}: {count}")
    print(f"  总计: {len(docs)}")

    build_index(client, docs, args.output_dir)

    print(f"\n索引构建完成: {args.output_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
