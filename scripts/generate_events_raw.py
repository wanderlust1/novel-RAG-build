#!/usr/bin/env python3
"""第 10 步：原始事件候选生成。

从章节抽取结果中平铺 events，将参与者、地点映射到标准实体 ID。
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

DEFAULT_EXTRACTS_DIR = DATA_DIR / "sample_outputs"
DEFAULT_ENTITIES_MERGED_PATH = DATA_DIR / "entities_merged.jsonl"
DEFAULT_ALIAS_MAP_PATH = DATA_DIR / "entity_alias_map.json"
DEFAULT_OUTPUT_PATH = DATA_DIR / "events_raw.jsonl"
DEFAULT_STATS_PATH = DATA_DIR / "events_raw_stats.json"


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


def build_name_to_entity_id(
    entities: list[dict[str, Any]],
    alias_map: dict[str, Any],
) -> dict[str, list[str]]:
    """构建 名称/别名 -> entity_id 列表 的查找表。"""
    lookup: dict[str, list[str]] = {}
    # 从 alias_to_entity_ids 构建
    for alias, eids in alias_map.get("alias_to_entity_ids", {}).items():
        lookup[alias] = eids
    # 确保 canonical name 也在里面
    for e in entities:
        name = e["name"]
        if name not in lookup:
            lookup[name] = [e["entity_id"]]
    return lookup


def resolve_entity(
    name: str,
    expected_type: str | None,
    lookup: dict[str, list[str]],
    entity_by_id: dict[str, dict[str, Any]],
) -> str | None:
    """尝试将一个名称解析到标准实体 ID。返回 entity_id 或 None。"""
    candidates = lookup.get(name, [])
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    # 多个候选时，按 expected_type 过滤
    if expected_type:
        typed = [c for c in candidates if entity_by_id.get(c, {}).get("type") == expected_type]
        if len(typed) == 1:
            return typed[0]
        if typed:
            return typed[0]
    return candidates[0]


def process_chapter(
    chapter_data: dict[str, Any],
    lookup: dict[str, list[str]],
    entity_by_id: dict[str, dict[str, Any]],
    global_counter: list[int],
) -> list[dict[str, Any]]:
    """处理单个章节的 events 字段，返回 raw event 列表。"""
    chapter_id = chapter_data.get("chapter_id", "")
    chapter_no = chapter_data.get("chapter_no", 0)
    events = chapter_data.get("events", [])
    results: list[dict[str, Any]] = []

    for event in events:
        global_counter[0] += 1
        raw_event_id = f"event_{chapter_id}_{global_counter[0]:04d}"

        # 解析参与者
        participants_raw = event.get("participants", [])
        participants_resolved: list[dict[str, Any]] = []
        for p_name in participants_raw:
            if not isinstance(p_name, str) or not p_name.strip():
                continue
            p_name = p_name.strip()
            eid = resolve_entity(p_name, "character", lookup, entity_by_id)
            participants_resolved.append({
                "name": p_name,
                "entity_id": eid,
            })

        # 解析地点
        location_raw = event.get("location", "")
        location_resolved = None
        if isinstance(location_raw, str) and location_raw.strip():
            location_raw = location_raw.strip()
            loc_id = resolve_entity(location_raw, "location", lookup, entity_by_id)
            location_resolved = {
                "name": location_raw,
                "entity_id": loc_id,
            }

        raw_event = {
            "raw_event_id": raw_event_id,
            "chapter_id": chapter_id,
            "chapter_no": chapter_no,
            "title": event.get("title", ""),
            "participants": participants_resolved,
            "location": location_resolved,
            "summary": event.get("summary", ""),
            "event_type": event.get("event_type", ""),
            "impact": event.get("impact", ""),
            "evidence": event.get("evidence", []),
        }
        results.append(raw_event)

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="第 10 步：原始事件候选生成")
    parser.add_argument("--extracts-dir", type=Path, default=DEFAULT_EXTRACTS_DIR)
    parser.add_argument("--entities-merged", type=Path, default=DEFAULT_ENTITIES_MERGED_PATH)
    parser.add_argument("--alias-map", type=Path, default=DEFAULT_ALIAS_MAP_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--stats-output", type=Path, default=DEFAULT_STATS_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # 加载实体数据
    entities = load_jsonl(args.entities_merged)
    alias_map = load_json(args.alias_map)
    entity_by_id = {e["entity_id"]: e for e in entities}
    lookup = build_name_to_entity_id(entities, alias_map)
    print(f"加载实体: {len(entities)} 个")
    print(f"别名索引: {len(lookup)} 条")

    # 扫描章节抽取文件
    extract_files = sorted([
        f for f in os.listdir(args.extracts_dir)
        if f.startswith("ch_") and f.endswith(".json")
    ])
    print(f"章节文件: {len(extract_files)} 个")

    global_counter = [0]
    all_events: list[dict[str, Any]] = []
    type_counter: Counter = Counter()
    resolved_participants = 0
    unresolved_participants = 0
    resolved_locations = 0
    unresolved_locations = 0

    for fname in extract_files:
        fpath = args.extracts_dir / fname
        chapter_data = json.loads(fpath.read_text(encoding="utf-8"))
        events = process_chapter(chapter_data, lookup, entity_by_id, global_counter)
        all_events.extend(events)

        for ev in events:
            type_counter[ev["event_type"]] += 1
            for p in ev["participants"]:
                if p["entity_id"]:
                    resolved_participants += 1
                else:
                    unresolved_participants += 1
            loc = ev["location"]
            if loc:
                if loc["entity_id"]:
                    resolved_locations += 1
                else:
                    unresolved_locations += 1

    write_jsonl(args.output, all_events)

    stats = {
        "total_events": len(all_events),
        "chapters_processed": len(extract_files),
        "event_type_distribution": dict(type_counter.most_common()),
        "participants": {
            "resolved": resolved_participants,
            "unresolved": unresolved_participants,
            "resolve_rate": f"{resolved_participants / max(resolved_participants + unresolved_participants, 1) * 100:.1f}%",
        },
        "locations": {
            "resolved": resolved_locations,
            "unresolved": unresolved_locations,
            "resolve_rate": f"{resolved_locations / max(resolved_locations + unresolved_locations, 1) * 100:.1f}%",
        },
    }
    write_json(args.stats_output, stats)

    print(f"\n总事件数: {len(all_events)}")
    print(f"事件类型分布:")
    for etype, cnt in type_counter.most_common():
        print(f"  - {etype}: {cnt}")
    print(f"参与者解析: {resolved_participants} 已解析 / {unresolved_participants} 未解析 ({stats['participants']['resolve_rate']})")
    print(f"地点解析: {resolved_locations} 已解析 / {unresolved_locations} 未解析 ({stats['locations']['resolve_rate']})")
    print(f"\n输出: {args.output}")
    print(f"统计: {args.stats_output}")

    if unresolved_participants > 0:
        unresolved_names: Counter = Counter()
        for ev in all_events:
            for p in ev["participants"]:
                if not p["entity_id"]:
                    unresolved_names[p["name"]] += 1
        print(f"\n未解析参与者 TOP 20:")
        for name, cnt in unresolved_names.most_common(20):
            print(f"  {name}: {cnt}")

    if unresolved_locations > 0:
        unresolved_loc_names: Counter = Counter()
        for ev in all_events:
            loc = ev["location"]
            if loc and not loc["entity_id"]:
                unresolved_loc_names[loc["name"]] += 1
        print(f"\n未解析地点 TOP 20:")
        for name, cnt in unresolved_loc_names.most_common(20):
            print(f"  {name}: {cnt}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
