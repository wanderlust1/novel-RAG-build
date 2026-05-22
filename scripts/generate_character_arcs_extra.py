#!/usr/bin/env python3
"""补充生成指定排名范围的角色成长线摘要，追加到已有文件。"""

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
DEFAULT_OUTPUT_PATH = DATA_DIR / "character_arc_summaries.jsonl"
DEFAULT_MODEL = "deepseek-v4-pro"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def slim_summary(s: dict[str, Any]) -> dict[str, Any]:
    return {
        "chapter_no": s["chapter_no"],
        "title": s["title"],
        "one_sentence": s["one_sentence"],
    }


def generate_character_arc(
    client: DeepSeekClient,
    prompt: str,
    model: str,
    char_name: str,
    char_events: list[dict[str, Any]],
    all_summaries: list[dict[str, Any]],
    max_tokens: int,
) -> dict[str, Any]:
    event_chapters = set()
    for ev in char_events:
        for cno in ev.get("chapter_nos", []):
            event_chapters.add(cno)

    relevant_summaries = [slim_summary(s) for s in all_summaries if s["chapter_no"] in event_chapters]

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
    parser = argparse.ArgumentParser(description="补充生成角色成长线摘要")
    parser.add_argument("--start-rank", type=int, default=9)
    parser.add_argument("--end-rank", type=int, default=30)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=300)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    summaries = load_jsonl(DEFAULT_CHAPTER_SUMMARIES_PATH)
    summaries.sort(key=lambda s: s["chapter_no"])
    prompt = DEFAULT_PROMPT_PATH.read_text(encoding="utf-8")

    char_timelines = load_jsonl(DEFAULT_CHARACTER_TIMELINES_PATH)
    char_timelines.sort(key=lambda t: -t["event_count"])

    # 已有摘要的角色
    existing_arcs = load_jsonl(DEFAULT_OUTPUT_PATH)
    done_names = {a.get("character", "") for a in existing_arcs}

    # 选取指定排名范围
    targets = char_timelines[args.start_rank - 1 : args.end_rank]
    targets = [t for t in targets if t["name"] not in done_names]

    print(f"需要补充生成: {len(targets)} 位角色")
    client = DeepSeekClient(model=args.model, max_retries=2, timeout=args.timeout)

    for i, ct in enumerate(targets, 1):
        char_name = ct["name"]
        print(f"[{i}/{len(targets)}] {char_name} ({ct['event_count']} 事件) ...", flush=True)
        result = generate_character_arc(
            client, prompt, args.model,
            char_name, ct["events"], summaries, args.max_tokens,
        )
        with DEFAULT_OUTPUT_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(f"  完成 {char_name}", flush=True)

    total = len(load_jsonl(DEFAULT_OUTPUT_PATH))
    print(f"\n总角色摘要数: {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
