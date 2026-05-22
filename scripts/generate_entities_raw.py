#!/usr/bin/env python3
"""根据章节抽取结果生成原始实体候选 entities_raw.jsonl。"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "sample_outputs"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "entities_raw.jsonl"
DEFAULT_STATS_PATH = PROJECT_ROOT / "data" / "entities_raw_stats.json"
CHAPTER_FILE_RE = re.compile(r"^ch_\d{6}\.json$")

SOURCE_FIELDS = {
    "characters": "character",
    "locations": "location",
    "organizations": "organization",
    "items": "item",
    "skills": "skill",
}

GENERIC_CHARACTER_NAMES = {
    "他",
    "她",
    "它",
    "那人",
    "其人",
    "众人",
    "众弟子",
    "众高手",
    "一人",
    "二人",
    "三人",
    "老者",
    "老妇",
    "少女",
    "少年",
    "青年",
    "汉子",
    "和尚",
    "道士",
    "尼姑",
    "掌门",
    "师父",
    "师兄",
    "师弟",
    "师姐",
    "师妹",
    "公子",
    "婆婆",
    "老头",
    "老头子",
}


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def normalize_name(value: Any) -> str:
    text = normalize_text(value)
    return text.replace(" ", "")


def unique_keep_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        normalized = normalize_text(value)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        result.append(normalized)
    return result


def compact_description(parts: list[str]) -> str:
    cleaned = unique_keep_order([part for part in parts if normalize_text(part)])
    return "；".join(cleaned)


def should_skip_character_name(name: str) -> bool:
    if not name:
        return True
    if name in GENERIC_CHARACTER_NAMES:
        return True
    if re.fullmatch(r"[，。、“”‘’！？：；（）【】…\-\s]+", name):
        return True
    return False


def build_entity_record(chapter: dict[str, Any], source_field: str, item: dict[str, Any]) -> dict[str, Any] | None:
    entity_type = SOURCE_FIELDS[source_field]
    name = normalize_name(item.get("name"))
    if not name:
        return None
    if entity_type == "character" and should_skip_character_name(name):
        return None

    aliases = unique_keep_order(item.get("aliases", [])) if isinstance(item.get("aliases", []), list) else []
    evidence = unique_keep_order(item.get("evidence", [])) if isinstance(item.get("evidence", []), list) else []

    description_parts: list[str] = []
    extra: dict[str, Any] = {}

    if source_field == "characters":
        description_parts.extend([item.get("role_in_chapter", ""), item.get("description", "")])
        if "first_appearance_in_chapter" in item:
            extra["first_appearance_in_chapter"] = bool(item.get("first_appearance_in_chapter"))
    elif source_field == "locations":
        description_parts.extend([item.get("type", ""), item.get("description", "")])
    elif source_field == "organizations":
        description_parts.extend([item.get("type", ""), item.get("description", "")])
        members = unique_keep_order(item.get("members_mentioned", [])) if isinstance(item.get("members_mentioned", []), list) else []
        if members:
            extra["members_mentioned"] = members
    elif source_field == "items":
        description_parts.extend([item.get("type", ""), item.get("description", "")])
        owner = normalize_text(item.get("owner_or_holder", ""))
        if owner:
            extra["owner_or_holder"] = owner
    elif source_field == "skills":
        description_parts.extend([item.get("type", ""), item.get("description", "")])
        users = unique_keep_order(item.get("users", [])) if isinstance(item.get("users", []), list) else []
        if users:
            extra["users"] = users

    record = {
        "name": name,
        "type": entity_type,
        "aliases": aliases,
        "chapter_id": chapter["chapter_id"],
        "chapter_no": chapter["chapter_no"],
        "chapter_title": chapter["title"],
        "description": compact_description(description_parts),
        "evidence": evidence,
        "source_field": source_field,
        "extra": extra,
    }
    return record


def merge_entity_record(existing: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    existing["aliases"] = unique_keep_order(existing["aliases"] + incoming["aliases"])
    existing["evidence"] = unique_keep_order(existing["evidence"] + incoming["evidence"])

    existing_desc = normalize_text(existing.get("description", ""))
    incoming_desc = normalize_text(incoming.get("description", ""))
    if len(incoming_desc) > len(existing_desc):
        existing["description"] = incoming_desc
    elif incoming_desc and incoming_desc not in existing_desc:
        existing["description"] = compact_description([existing_desc, incoming_desc])

    for key, value in incoming.get("extra", {}).items():
        if isinstance(value, list):
            existing["extra"][key] = unique_keep_order(existing["extra"].get(key, []) + value)
        elif key not in existing["extra"]:
            existing["extra"][key] = value
    return existing


def chapter_sort_key(path: Path) -> int:
    match = re.search(r"(\d{6})", path.stem)
    return int(match.group(1)) if match else 0


def load_chapter_files(input_dir: Path) -> list[Path]:
    return sorted(
        [path for path in input_dir.iterdir() if path.is_file() and CHAPTER_FILE_RE.match(path.name)],
        key=chapter_sort_key,
    )


def generate_entities(input_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    chapter_files = load_chapter_files(input_dir)
    all_entities: list[dict[str, Any]] = []
    filtered_counter: Counter[str] = Counter()
    type_counter: Counter[str] = Counter()
    name_counter_by_type: dict[str, Counter[str]] = defaultdict(Counter)

    for chapter_file in chapter_files:
        chapter = json.loads(chapter_file.read_text(encoding="utf-8"))
        merged: dict[tuple[str, str], dict[str, Any]] = {}

        for source_field in SOURCE_FIELDS:
            raw_items = chapter.get(source_field, [])
            if not isinstance(raw_items, list):
                continue
            for item in raw_items:
                if not isinstance(item, dict):
                    filtered_counter["non_dict_item"] += 1
                    continue
                entity = build_entity_record(chapter, source_field, item)
                if entity is None:
                    filtered_counter[f"filtered_{source_field}"] += 1
                    continue
                dedupe_key = (entity["type"], entity["name"])
                if dedupe_key in merged:
                    merged[dedupe_key] = merge_entity_record(merged[dedupe_key], entity)
                else:
                    merged[dedupe_key] = entity

        chapter_entities = list(merged.values())
        for index, entity in enumerate(chapter_entities, start=1):
            entity["raw_entity_id"] = f"raw_{chapter['chapter_id']}_{index:03d}"
            all_entities.append(entity)
            type_counter[entity["type"]] += 1
            name_counter_by_type[entity["type"]][entity["name"]] += 1

    stats = {
        "input_dir": str(input_dir.relative_to(PROJECT_ROOT)),
        "processed_chapters": len(chapter_files),
        "processed_files": [str(path.relative_to(PROJECT_ROOT)) for path in chapter_files],
        "ignored_fields": ["realms"],
        "source_fields": list(SOURCE_FIELDS.keys()),
        "total_entities": len(all_entities),
        "type_counts": dict(type_counter),
        "filtered_counts": dict(filtered_counter),
        "top_names_by_type": {
            entity_type: [{"name": name, "count": count} for name, count in counter.most_common(20)]
            for entity_type, counter in name_counter_by_type.items()
        },
    }
    return all_entities, stats


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="根据 sample_outputs 生成 entities_raw.jsonl")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR, help="章节抽取 JSON 所在目录")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="entities_raw.jsonl 输出路径")
    parser.add_argument("--stats-output", type=Path, default=DEFAULT_STATS_PATH, help="统计信息输出路径")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    entities, stats = generate_entities(args.input_dir)
    write_jsonl(args.output, entities)
    write_json(args.stats_output, stats)

    print(f"已处理章节: {stats['processed_chapters']}")
    print(f"生成原始实体: {stats['total_entities']}")
    for entity_type, count in stats["type_counts"].items():
        print(f"  - {entity_type}: {count}")
    print(f"输出文件: {args.output}")
    print(f"统计文件: {args.stats_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
