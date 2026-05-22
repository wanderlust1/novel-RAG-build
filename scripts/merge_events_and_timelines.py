#!/usr/bin/env python3
"""第 11 步：事件合并与时间线整理。

分两个阶段：
1. 代码筛选候选重复事件对
2. 调用 LLM 判定合并/分离/因果
3. 应用判定结果，生成 merged 事件和时间线
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from deepseek_client import DeepSeekClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

DEFAULT_EVENTS_RAW_PATH = DATA_DIR / "events_raw.jsonl"
DEFAULT_ENTITIES_MERGED_PATH = DATA_DIR / "entities_merged.jsonl"
DEFAULT_PROMPT_PATH = DATA_DIR / "prompts" / "event_merge_review_v1.md"
DEFAULT_CANDIDATES_PATH = DATA_DIR / "event_merge_candidates.json"
DEFAULT_DECISIONS_PATH = DATA_DIR / "event_merge_decisions.deepseek.jsonl"
DEFAULT_OUTPUT_MERGED_PATH = DATA_DIR / "events_merged.jsonl"
DEFAULT_TIMELINES_DIR = DATA_DIR / "timelines"

DEFAULT_MODEL = "deepseek-v4-pro"
TITLE_SIM_THRESHOLD = 0.6


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def chunk_list(items: list, size: int) -> list[list]:
    return [items[i:i + size] for i in range(0, len(items), size)]


# ── 阶段 1：候选筛选 ──

def find_candidates(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """找出标题相似且有共同参与者的跨章事件对。"""
    candidates: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for i, a in enumerate(events):
        for b in events[i + 1:]:
            if a["chapter_no"] == b["chapter_no"]:
                continue
            sim = SequenceMatcher(None, a["title"], b["title"]).ratio()
            if sim < TITLE_SIM_THRESHOLD:
                continue

            p_a = {p["name"] for p in a["participants"]}
            p_b = {p["name"] for p in b["participants"]}
            shared = sorted(p_a & p_b)

            # 至少标题很相似，或者有共同参与者
            if sim < 0.7 and not shared:
                continue

            pair_key = tuple(sorted([a["raw_event_id"], b["raw_event_id"]]))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            candidates.append({
                "event_a_id": a["raw_event_id"],
                "event_b_id": b["raw_event_id"],
                "title_similarity": round(sim, 2),
                "shared_participants": shared,
                "chapter_a": a["chapter_no"],
                "chapter_b": b["chapter_no"],
                "title_a": a["title"],
                "title_b": b["title"],
            })

    candidates.sort(key=lambda x: (-x["title_similarity"], x["chapter_a"], x["chapter_b"]))
    return candidates


# ── 阶段 2：LLM 判定 ──

def build_batch_payload(
    batch_id: str,
    batch_candidates: list[dict[str, Any]],
    events_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    payload_candidates = []
    for idx, cand in enumerate(batch_candidates, start=1):
        a = events_by_id[cand["event_a_id"]]
        b = events_by_id[cand["event_b_id"]]
        payload_candidates.append({
            "candidate_index": idx,
            "event_a": {
                "raw_event_id": a["raw_event_id"],
                "chapter_no": a["chapter_no"],
                "title": a["title"],
                "summary": a["summary"],
                "participants": [p["name"] for p in a["participants"]],
                "location": a["location"]["name"] if a["location"] else "",
                "event_type": a["event_type"],
                "impact": a["impact"],
            },
            "event_b": {
                "raw_event_id": b["raw_event_id"],
                "chapter_no": b["chapter_no"],
                "title": b["title"],
                "summary": b["summary"],
                "participants": [p["name"] for p in b["participants"]],
                "location": b["location"]["name"] if b["location"] else "",
                "event_type": b["event_type"],
                "impact": b["impact"],
            },
            "title_similarity": cand["title_similarity"],
            "shared_participants": cand["shared_participants"],
        })
    return {"batch_id": batch_id, "candidates": payload_candidates}


def validate_response(response: dict[str, Any], expected_count: int, batch_id: str) -> list[str]:
    errors: list[str] = []
    if response.get("batch_id") != batch_id:
        errors.append(f"batch_id 不匹配: {response.get('batch_id')} != {batch_id}")
    decisions = response.get("decisions")
    if not isinstance(decisions, list):
        return errors + ["decisions 不是数组"]
    if len(decisions) != expected_count:
        errors.append(f"decisions 数量不匹配: {len(decisions)} != {expected_count}")
    for item in decisions:
        if not isinstance(item, dict):
            errors.append("decision 项存在非对象")
            continue
        if item.get("decision") not in {"merge", "keep_separate", "link_causal"}:
            errors.append(f"非法 decision: {item.get('decision')}")
    return errors


def run_llm_review(
    candidates: list[dict[str, Any]],
    events_by_id: dict[str, dict[str, Any]],
    prompt: str,
    output_path: Path,
    model: str,
    batch_size: int,
    max_tokens: int,
    timeout: float,
) -> list[dict[str, Any]]:
    """调用 LLM 审核候选对，返回全部 batch 记录。"""
    batches = chunk_list(candidates, batch_size)
    client = DeepSeekClient(model=model, max_retries=2, timeout=timeout)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not output_path.exists():
        output_path.write_text("", encoding="utf-8")

    print(f"候选对数: {len(candidates)}")
    print(f"批次数: {len(batches)}")

    all_records: list[dict[str, Any]] = []
    for batch_index, batch in enumerate(batches, start=1):
        batch_id = f"batch_{batch_index:03d}"
        payload = build_batch_payload(batch_id, batch, events_by_id)
        print(f"开始处理 {batch_id}，候选数={len(batch)}", flush=True)

        response = client.chat_json(
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            model=model,
            temperature=0.1,
            max_tokens=max_tokens,
        )

        errors = validate_response(response, expected_count=len(batch), batch_id=batch_id)
        record = {
            "batch_id": batch_id,
            "model": model,
            "candidate_count": len(batch),
            "candidate_event_ids": [[c["event_a_id"], c["event_b_id"]] for c in batch],
            "valid": not errors,
            "errors": errors,
            "response": response,
        }
        with output_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        all_records.append(record)
        status = "通过" if not errors else "有问题"
        print(f"完成处理 {batch_id}，校验{status}", flush=True)
        for err in errors:
            print(f"  - {err}", flush=True)

    return all_records


# ── 阶段 3：应用判定，生成 merged 事件和时间线 ──

def apply_decisions(
    events: list[dict[str, Any]],
    decision_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """应用判定结果，合并事件并收集因果关系。"""
    events_by_id = {e["raw_event_id"]: e for e in events}

    # 收集所有 merge 对
    merge_pairs: list[tuple[str, str]] = []
    causal_links: list[dict[str, Any]] = []

    for record in decision_records:
        if not record.get("valid"):
            continue
        candidate_ids = record["candidate_event_ids"]
        for decision in record["response"]["decisions"]:
            idx = decision["candidate_index"] - 1
            if idx < 0 or idx >= len(candidate_ids):
                continue
            a_id, b_id = candidate_ids[idx]

            if decision["decision"] == "merge":
                merge_pairs.append((a_id, b_id))
            else:
                cl = decision.get("causal_link", {})
                if cl and cl.get("cause_event_id") and cl.get("effect_event_id"):
                    causal_links.append({
                        "cause_event_id": cl["cause_event_id"],
                        "effect_event_id": cl["effect_event_id"],
                        "relation_type": cl.get("relation_type", "causal"),
                        "reason": decision.get("reason", ""),
                    })

    # Union-find 处理传递性合并
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            # 选章节号更小的作为根
            ea, eb = events_by_id.get(ra), events_by_id.get(rb)
            if ea and eb and ea["chapter_no"] > eb["chapter_no"]:
                ra, rb = rb, ra
            parent[rb] = ra

    for a_id, b_id in merge_pairs:
        parent.setdefault(a_id, a_id)
        parent.setdefault(b_id, b_id)
        union(a_id, b_id)

    # 分组
    merge_groups: dict[str, list[str]] = defaultdict(list)
    merged_event_ids: set[str] = set()
    for eid in parent:
        root = find(eid)
        merge_groups[root].append(eid)
        merged_event_ids.add(eid)

    # 构建最终事件列表
    final_events: list[dict[str, Any]] = []
    processed: set[str] = set()

    # 先处理合并组
    for root, members in sorted(merge_groups.items()):
        if len(members) < 2:
            continue
        processed.update(members)

        member_events = [events_by_id[eid] for eid in sorted(members, key=lambda x: events_by_id[x]["chapter_no"])]
        primary = member_events[0]

        # 合并参与者
        all_participants: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        for ev in member_events:
            for p in ev["participants"]:
                if p["name"] not in seen_names:
                    seen_names.add(p["name"])
                    all_participants.append(p)

        # 合并 evidence
        all_evidence: list[str] = []
        for ev in member_events:
            all_evidence.extend(ev.get("evidence", []))
        seen_ev: set[str] = set()
        unique_evidence = []
        for e in all_evidence:
            if e not in seen_ev:
                seen_ev.add(e)
                unique_evidence.append(e)

        # 找 LLM 给的 canonical_title 和 merged_summary
        canonical_title = primary["title"]
        merged_summary = primary["summary"]
        for record in decision_records:
            if not record.get("valid"):
                continue
            candidate_ids = record["candidate_event_ids"]
            for decision in record["response"]["decisions"]:
                if decision["decision"] != "merge":
                    continue
                idx = decision["candidate_index"] - 1
                if idx < 0 or idx >= len(candidate_ids):
                    continue
                a_id, b_id = candidate_ids[idx]
                if a_id in members or b_id in members:
                    if decision.get("canonical_title"):
                        canonical_title = decision["canonical_title"]
                    if decision.get("merged_summary"):
                        merged_summary = decision["merged_summary"]

        merged_event = {
            "event_id": f"merged_{root}",
            "raw_event_ids": sorted(members),
            "chapter_nos": sorted({events_by_id[eid]["chapter_no"] for eid in members}),
            "title": canonical_title,
            "summary": merged_summary,
            "participants": all_participants,
            "location": primary["location"],
            "event_type": primary["event_type"],
            "impact": primary["impact"],
            "evidence": unique_evidence[:12],
            "merge_method": "llm_decision",
        }
        final_events.append(merged_event)

    # 未参与合并的事件直接保留
    for ev in events:
        if ev["raw_event_id"] in processed:
            continue
        final_events.append({
            "event_id": ev["raw_event_id"],
            "raw_event_ids": [ev["raw_event_id"]],
            "chapter_nos": [ev["chapter_no"]],
            "title": ev["title"],
            "summary": ev["summary"],
            "participants": ev["participants"],
            "location": ev["location"],
            "event_type": ev["event_type"],
            "impact": ev["impact"],
            "evidence": ev.get("evidence", []),
            "merge_method": "none",
        })

    # 按章节号排序
    final_events.sort(key=lambda e: (min(e["chapter_nos"]), e["title"]))

    return final_events, causal_links


def build_timelines(
    events: list[dict[str, Any]],
    causal_links: list[dict[str, Any]],
    entities: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """构建各类时间线。"""
    entity_by_id = {e["entity_id"]: e for e in entities}

    # 主时间线：全部事件按章节序
    main_timeline = [{
        "event_id": ev["event_id"],
        "chapter_nos": ev["chapter_nos"],
        "title": ev["title"],
        "summary": ev["summary"],
        "event_type": ev["event_type"],
    } for ev in events]

    # 角色时间线
    char_events: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ev in events:
        for p in ev["participants"]:
            eid = p.get("entity_id")
            if eid and entity_by_id.get(eid, {}).get("type") == "character":
                char_events[eid].append({
                    "event_id": ev["event_id"],
                    "chapter_nos": ev["chapter_nos"],
                    "title": ev["title"],
                    "role": p["name"],
                })

    character_timelines = []
    for char_id, evts in sorted(char_events.items(), key=lambda x: -len(x[1])):
        entity = entity_by_id.get(char_id, {})
        character_timelines.append({
            "entity_id": char_id,
            "name": entity.get("name", char_id),
            "event_count": len(evts),
            "events": evts,
        })

    return {
        "main_timeline": main_timeline,
        "character_timelines": character_timelines,
        "causal_links": causal_links,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="第 11 步：事件合并与时间线整理")
    parser.add_argument("--events-raw", type=Path, default=DEFAULT_EVENTS_RAW_PATH)
    parser.add_argument("--entities-merged", type=Path, default=DEFAULT_ENTITIES_MERGED_PATH)
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT_PATH)
    parser.add_argument("--candidates-output", type=Path, default=DEFAULT_CANDIDATES_PATH)
    parser.add_argument("--decisions-output", type=Path, default=DEFAULT_DECISIONS_PATH)
    parser.add_argument("--output-merged", type=Path, default=DEFAULT_OUTPUT_MERGED_PATH)
    parser.add_argument("--timelines-dir", type=Path, default=DEFAULT_TIMELINES_DIR)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=12000)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--skip-llm", action="store_true", help="跳过 LLM 调用，仅用已有判定结果")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    events = load_jsonl(args.events_raw)
    entities = load_jsonl(args.entities_merged)
    events_by_id = {e["raw_event_id"]: e for e in events}
    print(f"原始事件数: {len(events)}")

    # 阶段 1：候选筛选
    candidates = find_candidates(events)
    write_json(args.candidates_output, candidates)
    print(f"候选重复事件对: {len(candidates)}")

    # 阶段 2：LLM 判定
    if args.skip_llm and args.decisions_output.exists():
        print("跳过 LLM 调用，使用已有判定结果")
        decision_records = load_jsonl(args.decisions_output)
    else:
        prompt = args.prompt.read_text(encoding="utf-8")
        # 清空旧输出
        args.decisions_output.write_text("", encoding="utf-8")
        decision_records = run_llm_review(
            candidates, events_by_id, prompt,
            args.decisions_output, args.model,
            args.batch_size, args.max_tokens, args.timeout,
        )

    # 阶段 3：应用判定
    final_events, causal_links = apply_decisions(events, decision_records)
    write_jsonl(args.output_merged, final_events)
    print(f"最终事件数: {len(final_events)}")

    # 构建时间线
    timelines = build_timelines(final_events, causal_links, entities)
    args.timelines_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.timelines_dir / "main_timeline.jsonl", timelines["main_timeline"])
    write_jsonl(args.timelines_dir / "character_timelines.jsonl", timelines["character_timelines"])
    write_json(args.timelines_dir / "causal_links.json", timelines["causal_links"])

    merge_count = sum(1 for e in final_events if e["merge_method"] == "llm_decision")
    causal_count = len(causal_links)
    char_count = len(timelines["character_timelines"])
    print(f"合并事件: {merge_count}")
    print(f"因果关系: {causal_count}")
    print(f"角色时间线: {char_count}")
    print(f"\n输出:")
    print(f"  merged: {args.output_merged}")
    print(f"  timelines: {args.timelines_dir}/")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
