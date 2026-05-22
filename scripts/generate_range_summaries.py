#!/usr/bin/env python3
"""第 13 步：阶段摘要生成。

生成：每 5 章摘要、每 10 章摘要、全书主线摘要、主要人物成长线摘要。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from deepseek_client import DeepSeekClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

DEFAULT_CHAPTER_SUMMARIES_PATH = DATA_DIR / "chapter_summaries.jsonl"
DEFAULT_CHARACTER_TIMELINES_PATH = DATA_DIR / "timelines" / "character_timelines.jsonl"
DEFAULT_PROMPT_PATH = DATA_DIR / "prompts" / "range_summary_v1.md"
DEFAULT_OUTPUT_PATH = DATA_DIR / "range_summaries.jsonl"
DEFAULT_CHARACTER_ARC_PATH = DATA_DIR / "character_arc_summaries.jsonl"
DEFAULT_MODEL = "deepseek-v4-pro"

TOP_CHARACTER_COUNT = 8


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def group_chapters(summaries: list[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    summaries = sorted(summaries, key=lambda s: s["chapter_no"])
    groups: list[list[dict[str, Any]]] = []
    for i in range(0, len(summaries), size):
        groups.append(summaries[i:i + size])
    return groups


def slim_summary(s: dict[str, Any]) -> dict[str, Any]:
    """精简章节摘要，减少 token 消耗。"""
    return {
        "chapter_no": s["chapter_no"],
        "title": s["title"],
        "summary": s["summary"],
        "one_sentence": s["one_sentence"],
        "major_events": s["major_events"],
    }


def generate_range_summary(
    client: DeepSeekClient,
    prompt: str,
    model: str,
    group: list[dict[str, Any]],
    range_label: str,
    max_tokens: int,
) -> dict[str, Any]:
    ch_start = group[0]["chapter_no"]
    ch_end = group[-1]["chapter_no"]
    range_str = f"ch{ch_start}-ch{ch_end}"

    payload = {
        "task_type": "range_summary",
        "range": range_str,
        "chapter_summaries": [slim_summary(s) for s in group],
    }

    result = client.chat_json(
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        model=model,
        temperature=0.3,
        max_tokens=max_tokens,
    )

    result["range_type"] = range_label
    result["chapter_start"] = ch_start
    result["chapter_end"] = ch_end
    if "range" not in result:
        result["range"] = range_str
    return result


def generate_full_book_summary(
    client: DeepSeekClient,
    prompt: str,
    model: str,
    range_summaries_10: list[dict[str, Any]],
    max_tokens: int,
) -> dict[str, Any]:
    condensed = []
    for rs in range_summaries_10:
        condensed.append({
            "range": rs.get("range", ""),
            "summary": rs.get("summary", ""),
            "key_events": rs.get("key_events", []),
            "turning_points": rs.get("turning_points", []),
        })

    payload = {
        "task_type": "full_book_summary",
        "range": "full",
        "chapter_summaries": condensed,
    }

    result = client.chat_json(
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        model=model,
        temperature=0.3,
        max_tokens=max_tokens,
    )

    result["range_type"] = "full_book"
    result["range"] = "full"
    return result


def generate_character_arc(
    client: DeepSeekClient,
    prompt: str,
    model: str,
    char_name: str,
    char_events: list[dict[str, Any]],
    all_summaries: list[dict[str, Any]],
    max_tokens: int,
) -> dict[str, Any]:
    # 收集该角色出现的章节摘要
    event_chapters = set()
    for ev in char_events:
        for cno in ev.get("chapter_nos", []):
            event_chapters.add(cno)

    relevant_summaries = [
        slim_summary(s) for s in all_summaries
        if s["chapter_no"] in event_chapters
    ]
    # 如果章节太多，只保留关键信息
    if len(relevant_summaries) > 20:
        relevant_summaries = [
            {"chapter_no": s["chapter_no"], "title": s["title"], "one_sentence": s["one_sentence"]}
            for s in relevant_summaries
        ]

    payload = {
        "task_type": "character_arc_summary",
        "range": char_name,
        "character_name": char_name,
        "character_events": char_events[:80],
        "chapter_summaries": relevant_summaries,
    }

    result = client.chat_json(
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        model=model,
        temperature=0.3,
        max_tokens=max_tokens,
    )

    if "character" not in result:
        result["character"] = char_name
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="第 13 步：阶段摘要生成")
    parser.add_argument("--chapter-summaries", type=Path, default=DEFAULT_CHAPTER_SUMMARIES_PATH)
    parser.add_argument("--character-timelines", type=Path, default=DEFAULT_CHARACTER_TIMELINES_PATH)
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--character-arc-output", type=Path, default=DEFAULT_CHARACTER_ARC_PATH)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--top-characters", type=int, default=TOP_CHARACTER_COUNT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    summaries = load_jsonl(args.chapter_summaries)
    summaries.sort(key=lambda s: s["chapter_no"])
    prompt = args.prompt.read_text(encoding="utf-8")
    client = DeepSeekClient(model=args.model, max_retries=2, timeout=args.timeout)

    print(f"章节摘要数: {len(summaries)}")

    all_range_summaries: list[dict[str, Any]] = []

    # 1. 每 5 章摘要
    groups_5 = group_chapters(summaries, 5)
    print(f"\n生成每 5 章摘要 ({len(groups_5)} 组):")
    for group in groups_5:
        label = f"ch{group[0]['chapter_no']}-ch{group[-1]['chapter_no']}"
        print(f"  处理 {label} ...", flush=True)
        result = generate_range_summary(client, prompt, args.model, group, "per_5_chapters", args.max_tokens)
        all_range_summaries.append(result)
        print(f"  完成 {label}", flush=True)

    # 2. 每 10 章摘要
    groups_10 = group_chapters(summaries, 10)
    print(f"\n生成每 10 章摘要 ({len(groups_10)} 组):")
    for group in groups_10:
        label = f"ch{group[0]['chapter_no']}-ch{group[-1]['chapter_no']}"
        print(f"  处理 {label} ...", flush=True)
        result = generate_range_summary(client, prompt, args.model, group, "per_10_chapters", args.max_tokens)
        all_range_summaries.append(result)
        print(f"  完成 {label}", flush=True)

    # 3. 全书主线摘要
    range_summaries_10 = [r for r in all_range_summaries if r["range_type"] == "per_10_chapters"]
    print("\n生成全书主线摘要 ...", flush=True)
    full_book = generate_full_book_summary(client, prompt, args.model, range_summaries_10, args.max_tokens)
    all_range_summaries.append(full_book)
    print("  完成", flush=True)

    write_jsonl(args.output, all_range_summaries)
    print(f"\n范围摘要总数: {len(all_range_summaries)}")
    print(f"输出: {args.output}")

    # 4. 主要人物成长线摘要
    char_timelines = load_jsonl(args.character_timelines)
    char_timelines.sort(key=lambda t: -t["event_count"])
    top_chars = char_timelines[:args.top_characters]

    print(f"\n生成主要人物成长线摘要 ({len(top_chars)} 人):")
    char_arcs: list[dict[str, Any]] = []
    for ct in top_chars:
        char_name = ct["name"]
        print(f"  处理 {char_name} ({ct['event_count']} 个事件) ...", flush=True)
        result = generate_character_arc(
            client, prompt, args.model,
            char_name, ct["events"], summaries, args.max_tokens,
        )
        char_arcs.append(result)
        print(f"  完成 {char_name}", flush=True)

    write_jsonl(args.character_arc_output, char_arcs)
    print(f"\n角色成长线摘要数: {len(char_arcs)}")
    print(f"输出: {args.character_arc_output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
