#!/usr/bin/env python3
"""生成第 9 步实体合并的规则预览和候选桶。"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "entities_raw.jsonl"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "entities_merged_rule_preview.jsonl"
DEFAULT_ALIAS_MAP_PATH = PROJECT_ROOT / "data" / "entity_alias_map.rule_preview.json"
DEFAULT_CANDIDATES_PATH = PROJECT_ROOT / "data" / "entity_merge_candidates.json"

TYPE_PREFIX = {
    "character": "char",
    "location": "loc",
    "organization": "org",
    "item": "item",
    "skill": "skill",
}

AUTO_CANONICAL_MAP = {
    "organization": {
        "日月教": "日月神教",
        "五岳派": "五岳剑派",
    },
    "skill": {
        "紫霞功": "紫霞神功",
    },
    "item": {
        "《广陵散》琴谱": "广陵散琴谱",
        "广陵散": "广陵散琴谱",
    },
}

BLOCKED_ALIASES = {
    "他",
    "她",
    "它",
    "那人",
    "众人",
    "众弟子",
    "老者",
    "老妇",
    "少女",
    "少年",
    "和尚",
    "道士",
    "尼姑",
    "师父",
    "师兄",
    "师弟",
    "师姐",
    "师妹",
    "掌门",
    "掌门人",
    "公子",
    "婆婆",
}

DISCARD_ENTITY_NAMES = {
    "character": {"老者", "少女", "和尚", "道士", "尼姑"},
    "location": {"山洞", "后洞"},
    "item": {"长剑", "铁链"},
}

MANUAL_REVIEW_PAIRS = [
    ("character", "岳夫人", "宁中则"),
    ("character", "任先生", "任我行"),
    ("character", "任老先生", "任我行"),
    ("character", "余观主", "余沧海"),
    ("character", "圣姑", "任盈盈"),
    ("character", "盈盈", "任盈盈"),
    ("character", "任大小姐", "任盈盈"),
    ("character", "大师哥", "令狐冲"),
    ("character", "冲哥", "令狐冲"),
    ("organization", "日月教", "日月神教"),
    ("organization", "五毒教", "五仙教"),
    ("organization", "五岳派", "五岳剑派"),
    ("location", "梅庄", "孤山梅庄"),
    ("location", "后洞", "思过崖后洞"),
    ("skill", "紫霞功", "紫霞神功"),
]


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return re.sub(r"\s+", " ", text)


def normalize_name(value: Any) -> str:
    text = normalize_text(value)
    text = text.replace("《", "").replace("》", "")
    text = text.replace("“", "").replace("”", "")
    return text


def unique_keep_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        text = normalize_text(value)
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def slug_name(name: str) -> str:
    slug = re.sub(r"[^\w\u4e00-\u9fff]+", "_", name).strip("_")
    return slug or "unknown"


def choose_canonical_name(entity_type: str, names: list[str], aliases: list[str]) -> tuple[str, list[str]]:
    normalized_names = [normalize_name(name) for name in names if normalize_name(name)]
    canonical_candidates = [name for name in normalized_names]
    mapped_candidates = [
        AUTO_CANONICAL_MAP.get(entity_type, {}).get(name, name) for name in canonical_candidates
    ]
    canonical = sorted(mapped_candidates, key=lambda x: (len(x), x), reverse=True)[0]
    alias_pool = unique_keep_order(normalized_names + [normalize_name(alias) for alias in aliases])
    alias_pool = [alias for alias in alias_pool if alias and alias != canonical and alias not in BLOCKED_ALIASES]
    return canonical, alias_pool


def merge_descriptions(descriptions: list[str], limit: int = 4) -> str:
    cleaned = unique_keep_order([normalize_text(desc) for desc in descriptions if normalize_text(desc)])
    cleaned = sorted(cleaned, key=len, reverse=True)[:limit]
    return " | ".join(cleaned)


def load_entities(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_rule_group_key(entity: dict[str, Any]) -> tuple[str, str]:
    entity_type = entity["type"]
    raw_name = normalize_name(entity["name"])
    canonical_name = AUTO_CANONICAL_MAP.get(entity_type, {}).get(raw_name, raw_name)
    return entity_type, canonical_name


def build_merged_entities(raw_entities: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for entity in raw_entities:
        grouped[build_rule_group_key(entity)].append(entity)

    merged_entities: list[dict[str, Any]] = []
    raw_to_entity_id: dict[str, str] = {}

    for index, ((entity_type, canonical_hint), members) in enumerate(sorted(grouped.items()), start=1):
        names = [member["name"] for member in members]
        aliases = []
        for member in members:
            aliases.extend(member.get("aliases", []))
            if normalize_name(member["name"]) != canonical_hint:
                aliases.append(member["name"])

        canonical_name, aliases = choose_canonical_name(entity_type, names, aliases)

        merged = {
            "entity_id": f"{TYPE_PREFIX[entity_type]}_{index:04d}",
            "name": canonical_name,
            "type": entity_type,
            "aliases": aliases,
            "description": merge_descriptions([member.get("description", "") for member in members]),
            "source_raw_entity_ids": [member["raw_entity_id"] for member in members],
            "chapter_nos": sorted({member["chapter_no"] for member in members}),
            "mention_count": len(members),
            "evidence": unique_keep_order(
                [evidence for member in members for evidence in member.get("evidence", [])]
            )[:12],
            "merge_methods": unique_keep_order(
                [
                    "exact_name" if normalize_name(member["name"]) == canonical_name else "canonical_map"
                    for member in members
                ]
            ),
            "extra": {
                "source_fields": sorted({member.get("source_field", "") for member in members if member.get("source_field")}),
                "chapter_titles_sample": unique_keep_order(
                    [member.get("chapter_title", "") for member in members]
                )[:8],
                "discard_recommended": canonical_name in DISCARD_ENTITY_NAMES.get(entity_type, set()),
            },
        }

        merged_entities.append(merged)
        for member in members:
            raw_to_entity_id[member["raw_entity_id"]] = merged["entity_id"]

    return merged_entities, raw_to_entity_id


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def add_candidate(
    container: dict[tuple[str, str], dict[str, Any]],
    left: dict[str, Any],
    right: dict[str, Any],
    reason: str,
    confidence: str,
) -> None:
    key = tuple(sorted([left["entity_id"], right["entity_id"]]))
    if key in container:
        container[key]["reasons"] = unique_keep_order(container[key]["reasons"] + [reason])
        return
    container[key] = {
        "type": left["type"],
        "entity_ids": [left["entity_id"], right["entity_id"]],
        "names": [left["name"], right["name"]],
        "mention_counts": [left["mention_count"], right["mention_count"]],
        "confidence": confidence,
        "reasons": [reason],
    }


def build_candidates(merged_entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_name: dict[tuple[str, str], dict[str, Any]] = {}
    alias_to_entity_ids: dict[tuple[str, str], set[str]] = defaultdict(set)
    for entity in merged_entities:
        by_type[entity["type"]].append(entity)
        by_name[(entity["type"], entity["name"])] = entity
        alias_to_entity_ids[(entity["type"], entity["name"])].add(entity["entity_id"])
        for alias in entity["aliases"]:
            alias_to_entity_ids[(entity["type"], alias)].add(entity["entity_id"])

    candidates: dict[tuple[str, str], dict[str, Any]] = {}

    for entity_type, entities in by_type.items():
        for i, left in enumerate(entities):
            left_aliases = set(left["aliases"])
            for right in entities[i + 1 :]:
                right_aliases = set(right["aliases"])

                if left["name"] in right_aliases or right["name"] in left_aliases:
                    if left["name"] not in BLOCKED_ALIASES and right["name"] not in BLOCKED_ALIASES:
                        confidence = "high"
                        reasons = ["name_in_other_aliases"]
                        if len(alias_to_entity_ids[(entity_type, left["name"])]) > 1 or len(
                            alias_to_entity_ids[(entity_type, right["name"])]
                        ) > 1:
                            confidence = "manual"
                            reasons.append("ambiguous_alias_link")
                        add_candidate(candidates, left, right, " | ".join(reasons), confidence)
                        continue

                shared_aliases = sorted(
                    alias for alias in (left_aliases & right_aliases) if alias and alias not in BLOCKED_ALIASES
                )
                if shared_aliases:
                    confidence = "medium"
                    reasons = [f"shared_aliases:{', '.join(shared_aliases[:5])}"]
                    if any(len(alias_to_entity_ids[(entity_type, alias)]) > 1 for alias in shared_aliases):
                        confidence = "manual"
                        reasons.append("ambiguous_shared_alias")
                    add_candidate(
                        candidates,
                        left,
                        right,
                        " | ".join(reasons),
                        confidence,
                    )
                    continue

                if entity_type in {"organization", "skill", "item", "location"}:
                    if similarity(left["name"], right["name"]) >= 0.72:
                        add_candidate(candidates, left, right, "name_similarity", "medium")

    for entity_type, left_name, right_name in MANUAL_REVIEW_PAIRS:
        left = by_name.get((entity_type, left_name))
        right = by_name.get((entity_type, right_name))
        if left and right:
            add_candidate(candidates, left, right, "manual_review_pair", "manual")

    return sorted(
        candidates.values(),
        key=lambda item: (
            {"manual": 0, "high": 1, "medium": 2}.get(item["confidence"], 9),
            item["type"],
            item["names"][0],
            item["names"][1],
        ),
    )


def build_alias_map(
    merged_entities: list[dict[str, Any]],
    raw_to_entity_id: dict[str, str],
) -> dict[str, Any]:
    alias_to_entity_ids: dict[str, list[str]] = defaultdict(list)
    for entity in merged_entities:
        for alias in entity["aliases"]:
            alias_to_entity_ids[alias].append(entity["entity_id"])
        alias_to_entity_ids[entity["name"]].append(entity["entity_id"])

    rejected_aliases = {
        alias: "blocked_generic_alias"
        for alias in sorted(BLOCKED_ALIASES)
    }

    return {
        "raw_entity_to_merged_entity": raw_to_entity_id,
        "alias_to_entity_ids": {
            alias: sorted(set(entity_ids)) for alias, entity_ids in sorted(alias_to_entity_ids.items())
        },
        "rejected_aliases": rejected_aliases,
    }


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: dict[str, Any] | list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成实体规则归并预览和候选桶")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--alias-map-output", type=Path, default=DEFAULT_ALIAS_MAP_PATH)
    parser.add_argument("--candidates-output", type=Path, default=DEFAULT_CANDIDATES_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    raw_entities = load_entities(args.input)
    merged_entities, raw_to_entity_id = build_merged_entities(raw_entities)
    alias_map = build_alias_map(merged_entities, raw_to_entity_id)
    candidates = build_candidates(merged_entities)

    write_jsonl(args.output, merged_entities)
    write_json(args.alias_map_output, alias_map)
    write_json(args.candidates_output, candidates)

    type_counter = Counter(entity["type"] for entity in merged_entities)
    discard_counter = Counter(
        entity["type"] for entity in merged_entities if entity["extra"].get("discard_recommended")
    )

    print(f"原始实体数: {len(raw_entities)}")
    print(f"规则归并后实体数: {len(merged_entities)}")
    for entity_type, count in sorted(type_counter.items()):
        print(f"  - {entity_type}: {count}")
    print(f"候选桶数量: {len(candidates)}")
    if discard_counter:
        print("建议人工处理的泛化实体:")
        for entity_type, count in sorted(discard_counter.items()):
            print(f"  - {entity_type}: {count}")
    print(f"规则预览输出: {args.output}")
    print(f"别名映射输出: {args.alias_map_output}")
    print(f"候选桶输出: {args.candidates_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
