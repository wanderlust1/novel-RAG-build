#!/usr/bin/env python3
"""第 12 步：章节摘要表生成。

从每章抽取结果中提取 summary、one_sentence、主要事件、人物、地点、伏笔等字段。
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

DEFAULT_EXTRACTS_DIR = DATA_DIR / "sample_outputs"
DEFAULT_OUTPUT_PATH = DATA_DIR / "chapter_summaries.jsonl"
DEFAULT_STATS_PATH = DATA_DIR / "chapter_summaries_stats.json"


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def extract_summary(chapter_data: dict[str, Any]) -> dict[str, Any]:
    events = chapter_data.get("events", [])
    major_events = [
        {"title": e.get("title", ""), "event_type": e.get("event_type", "")}
        for e in events
    ]

    characters = chapter_data.get("characters", [])
    char_names = []
    for c in characters:
        if isinstance(c, dict):
            char_names.append(c.get("name", ""))
        elif isinstance(c, str):
            char_names.append(c)

    locations = chapter_data.get("locations", [])
    loc_names = []
    for loc in locations:
        if isinstance(loc, dict):
            loc_names.append(loc.get("name", ""))
        elif isinstance(loc, str):
            loc_names.append(loc)

    foreshadowing = chapter_data.get("foreshadowing", [])
    foreshadowing_titles = []
    for f in foreshadowing:
        if isinstance(f, dict):
            foreshadowing_titles.append(f.get("title", ""))
        elif isinstance(f, str):
            foreshadowing_titles.append(f)

    conflicts = chapter_data.get("conflicts", [])
    conflict_summaries = []
    for c in conflicts:
        if isinstance(c, dict):
            conflict_summaries.append(c.get("title", c.get("summary", "")))
        elif isinstance(c, str):
            conflict_summaries.append(c)

    state_changes = chapter_data.get("state_changes", [])
    state_summaries = []
    for s in state_changes:
        if isinstance(s, dict):
            desc = s.get("description", s.get("summary", ""))
            if desc:
                state_summaries.append(desc)
        elif isinstance(s, str):
            state_summaries.append(s)

    return {
        "chapter_id": chapter_data.get("chapter_id", ""),
        "chapter_no": chapter_data.get("chapter_no", 0),
        "title": chapter_data.get("title", ""),
        "summary": chapter_data.get("summary", ""),
        "one_sentence": chapter_data.get("one_sentence", ""),
        "major_events": major_events,
        "characters": char_names,
        "locations": loc_names,
        "foreshadowing": foreshadowing_titles,
        "conflicts": conflict_summaries,
        "state_changes": state_summaries,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="第 12 步：章节摘要表生成")
    parser.add_argument("--extracts-dir", type=Path, default=DEFAULT_EXTRACTS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--stats-output", type=Path, default=DEFAULT_STATS_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    extract_files = sorted([
        f for f in os.listdir(args.extracts_dir)
        if f.startswith("ch_") and f.endswith(".json")
    ])
    print(f"章节文件: {len(extract_files)} 个")

    summaries: list[dict[str, Any]] = []
    total_events = 0
    total_characters = 0
    total_foreshadowing = 0

    for fname in extract_files:
        fpath = args.extracts_dir / fname
        chapter_data = json.loads(fpath.read_text(encoding="utf-8"))
        summary = extract_summary(chapter_data)
        summaries.append(summary)
        total_events += len(summary["major_events"])
        total_characters += len(summary["characters"])
        total_foreshadowing += len(summary["foreshadowing"])

    summaries.sort(key=lambda s: s["chapter_no"])
    write_jsonl(args.output, summaries)

    stats = {
        "total_chapters": len(summaries),
        "total_events": total_events,
        "total_characters_mentions": total_characters,
        "total_foreshadowing": total_foreshadowing,
        "avg_events_per_chapter": round(total_events / max(len(summaries), 1), 1),
        "avg_characters_per_chapter": round(total_characters / max(len(summaries), 1), 1),
    }
    write_json(args.stats_output, stats)

    print(f"章节摘要数: {len(summaries)}")
    print(f"总事件提及: {total_events}")
    print(f"总人物提及: {total_characters}")
    print(f"总伏笔数: {total_foreshadowing}")
    print(f"平均事件/章: {stats['avg_events_per_chapter']}")
    print(f"平均人物/章: {stats['avg_characters_per_chapter']}")
    print(f"\n输出: {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
