#!/usr/bin/env python3
"""将大模型判定结果应用到规则预归并结果中，生成正式的实体合并产物。"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

DEFAULT_PREVIEW_PATH = DATA_DIR / "entities_merged_rule_preview.jsonl"
DEFAULT_ALIAS_MAP_PREVIEW_PATH = DATA_DIR / "entity_alias_map.rule_preview.json"
DEFAULT_DECISIONS_PATHS = [
    DATA_DIR / "entity_merge_decisions.deepseek.jsonl",
]
DEFAULT_CANDIDATES_PATH = DATA_DIR / "entity_merge_candidates.json"

DEFAULT_OUTPUT_MERGED_PATH = DATA_DIR / "entities_merged.jsonl"
DEFAULT_OUTPUT_ALIAS_MAP_PATH = DATA_DIR / "entity_alias_map.json"
DEFAULT_OUTPUT_REPORT_PATH = DATA_DIR / "entity_merge_apply_report.json"

TYPE_PREFIX = {
    "character": "char",
    "location": "loc",
    "organization": "org",
    "item": "item",
    "skill": "skill",
}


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


def unique_keep_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for v in values:
        v = v.strip()
        if not v or v in seen:
            continue
        seen.add(v)
        result.append(v)
    return result


def load_all_decisions(paths: list[Path]) -> list[dict[str, Any]]:
    """从所有 decision 文件加载有效 batch，提取 (entity_id_pair -> decision) 映射。"""
    batches: list[dict[str, Any]] = []
    for p in paths:
        if not p.exists():
            print(f"[warn] decision 文件不存在，跳过: {p}")
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            batch = json.loads(line)
            if not batch.get("valid", False):
                continue
            batches.append(batch)
    return batches


def extract_merge_pairs(batches: list[dict[str, Any]]) -> tuple[
    dict[tuple[str, str], dict[str, Any]],
    list[dict[str, Any]],
]:
    """返回 merge_map: (sorted pair) -> decision_info, 以及全部 decision 记录。"""
    merge_map: dict[tuple[str, str], dict[str, Any]] = {}
    all_decisions: list[dict[str, Any]] = []

    for batch in batches:
        candidate_ids = batch["candidate_entity_ids"]
        for decision in batch["response"]["decisions"]:
            idx = decision["candidate_index"] - 1  # 1-based -> 0-based
            if idx < 0 or idx >= len(candidate_ids):
                continue
            pair = candidate_ids[idx]
            left_id, right_id = pair[0], pair[1]
            key = tuple(sorted([left_id, right_id]))

            record = {
                "left_id": left_id,
                "right_id": right_id,
                "decision": decision["decision"],
                "canonical_name": decision.get("canonical_name", ""),
                "accepted_aliases": decision.get("accepted_aliases", []),
                "rejected_aliases": decision.get("rejected_aliases", []),
                "reason": decision.get("reason", ""),
            }
            all_decisions.append(record)

            if decision["decision"] == "merge":
                merge_map[key] = record

    return merge_map, all_decisions


def build_union_find(merge_map: dict[tuple[str, str], dict[str, Any]]) -> dict[str, str]:
    """用 union-find 处理传递性合并。返回 entity_id -> root_id 映射。"""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for (left_id, right_id) in merge_map:
        parent.setdefault(left_id, left_id)
        parent.setdefault(right_id, right_id)
        union(left_id, right_id)

    all_ids = set(parent.keys())
    return {eid: find(eid) for eid in all_ids}


def collect_rejected_aliases(
    all_decisions: list[dict[str, Any]],
) -> dict[str, set[str]]:
    """收集 keep_separate 判定中需要从实体移除的别名。key=entity_id, value=要移除的别名集合。"""
    rejected: dict[str, set[str]] = defaultdict(set)
    for d in all_decisions:
        if d["decision"] == "keep_separate" and d["rejected_aliases"]:
            rejected[d["left_id"]].update(d["rejected_aliases"])
            rejected[d["right_id"]].update(d["rejected_aliases"])
    return rejected


def apply_decisions(
    preview_entities: list[dict[str, Any]],
    merge_map: dict[tuple[str, str], dict[str, Any]],
    all_decisions: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """应用合并和分离判定，生成最终 merged 实体列表。"""

    entity_by_id: dict[str, dict[str, Any]] = {e["entity_id"]: e for e in preview_entities}
    uf_map = build_union_find(merge_map)
    rejected_alias_map = collect_rejected_aliases(all_decisions)

    # 按 root 分组需要合并的实体
    merge_groups: dict[str, list[str]] = defaultdict(list)
    merged_ids: set[str] = set()
    for eid, root in uf_map.items():
        merge_groups[root].append(eid)
        merged_ids.add(eid)

    # 为每个 merge 组收集 canonical_name（从判定结果中取）
    group_canonical: dict[str, str] = {}
    for (left_id, right_id), decision in merge_map.items():
        root = uf_map.get(left_id, left_id)
        canonical = decision.get("canonical_name", "")
        if canonical:
            group_canonical[root] = canonical

    # 为每个 merge 组收集 accepted_aliases
    group_accepted_aliases: dict[str, list[str]] = defaultdict(list)
    for (left_id, right_id), decision in merge_map.items():
        root = uf_map.get(left_id, left_id)
        group_accepted_aliases[root].extend(decision.get("accepted_aliases", []))

    report_merges: list[dict[str, Any]] = []
    report_alias_removals: list[dict[str, Any]] = []

    final_entities: list[dict[str, Any]] = []

    # 1. 处理合并组
    processed_ids: set[str] = set()
    for root, members in sorted(merge_groups.items()):
        if len(members) < 2:
            continue  # 不需要合并的单体在后面统一处理
        processed_ids.update(members)

        entities = [entity_by_id[eid] for eid in members if eid in entity_by_id]
        if not entities:
            continue

        canonical_name = group_canonical.get(root, entities[0]["name"])
        entity_type = entities[0]["type"]

        all_aliases: list[str] = []
        all_source_raw_ids: list[str] = []
        all_chapter_nos: list[int] = []
        all_evidence: list[str] = []
        all_descriptions: list[str] = []
        all_merge_methods: list[str] = []
        all_source_fields: list[str] = []
        all_chapter_titles: list[str] = []

        for e in entities:
            all_aliases.append(e["name"])
            all_aliases.extend(e.get("aliases", []))
            all_source_raw_ids.extend(e.get("source_raw_entity_ids", []))
            all_chapter_nos.extend(e.get("chapter_nos", []))
            all_evidence.extend(e.get("evidence", []))
            all_descriptions.append(e.get("description", ""))
            all_merge_methods.extend(e.get("merge_methods", []))
            extra = e.get("extra", {})
            all_source_fields.extend(extra.get("source_fields", []))
            all_chapter_titles.extend(extra.get("chapter_titles_sample", []))

        # 加入模型返回的 accepted_aliases
        all_aliases.extend(group_accepted_aliases.get(root, []))

        # 去重、去掉 canonical_name 本身
        aliases = unique_keep_order(all_aliases)
        aliases = [a for a in aliases if a != canonical_name]

        descriptions = [d for d in all_descriptions if d.strip()]
        segments: list[str] = []
        for desc in descriptions:
            for seg in desc.split(" | "):
                seg = seg.strip()
                if seg:
                    segments.append(seg)
        segments = unique_keep_order(segments)
        merged_desc = " | ".join(segments[:6])

        merged_entity = {
            "entity_id": root,  # 暂用 root id，后面重新编号
            "name": canonical_name,
            "type": entity_type,
            "aliases": aliases,
            "description": merged_desc,
            "source_raw_entity_ids": unique_keep_order(all_source_raw_ids),
            "chapter_nos": sorted(set(all_chapter_nos)),
            "mention_count": len(set(all_source_raw_ids)),
            "evidence": unique_keep_order(all_evidence)[:16],
            "merge_methods": unique_keep_order(all_merge_methods + ["llm_decision"]),
            "extra": {
                "source_fields": sorted(set(all_source_fields)),
                "chapter_titles_sample": unique_keep_order(all_chapter_titles)[:8],
                "discard_recommended": False,
                "merged_from": sorted(members),
            },
        }
        final_entities.append(merged_entity)

        report_merges.append({
            "merged_entity_ids": sorted(members),
            "canonical_name": canonical_name,
            "member_names": [entity_by_id[eid]["name"] for eid in members if eid in entity_by_id],
        })

    # 2. 处理未参与合并的实体
    for e in preview_entities:
        eid = e["entity_id"]
        if eid in processed_ids:
            continue

        entity = dict(e)

        # 应用 rejected_aliases
        if eid in rejected_alias_map:
            removed = rejected_alias_map[eid]
            old_aliases = entity.get("aliases", [])
            new_aliases = [a for a in old_aliases if a not in removed]
            if len(new_aliases) != len(old_aliases):
                report_alias_removals.append({
                    "entity_id": eid,
                    "name": entity["name"],
                    "removed_aliases": sorted(removed & set(old_aliases)),
                })
            entity["aliases"] = new_aliases

        final_entities.append(entity)

    # 3. 按 type 和 name 排序后重新编号
    final_entities.sort(key=lambda e: (e["type"], e["name"]))
    type_counters: dict[str, int] = defaultdict(int)
    old_to_new_id: dict[str, str] = {}
    for entity in final_entities:
        etype = entity["type"]
        type_counters[etype] += 1
        new_id = f"{TYPE_PREFIX[etype]}_{type_counters[etype]:04d}"
        old_to_new_id[entity["entity_id"]] = new_id
        entity["entity_id"] = new_id

    # 4. 构建 alias map
    raw_entity_to_merged: dict[str, str] = {}
    alias_to_entity_ids: dict[str, list[str]] = defaultdict(list)
    canonical_name_to_entity_id: dict[str, str] = {}

    for entity in final_entities:
        eid = entity["entity_id"]
        canonical_name_to_entity_id[entity["name"]] = eid
        alias_to_entity_ids[entity["name"]].append(eid)
        for alias in entity["aliases"]:
            alias_to_entity_ids[alias].append(eid)
        for raw_id in entity.get("source_raw_entity_ids", []):
            raw_entity_to_merged[raw_id] = eid

    # 收集所有 rejected_aliases
    all_rejected: dict[str, str] = {}
    for d in all_decisions:
        for ra in d.get("rejected_aliases", []):
            all_rejected[ra] = d.get("reason", "llm_decision")

    alias_map = {
        "raw_entity_to_merged_entity": dict(sorted(raw_entity_to_merged.items())),
        "alias_to_entity_ids": {
            k: sorted(set(v)) for k, v in sorted(alias_to_entity_ids.items())
        },
        "canonical_name_to_entity_id": dict(sorted(canonical_name_to_entity_id.items())),
        "rejected_aliases": dict(sorted(all_rejected.items())),
    }

    # 5. 构建 report
    type_dist = Counter(e["type"] for e in final_entities)
    report = {
        "total_preview_entities": len(preview_entities),
        "total_decisions": len(all_decisions),
        "merge_count": sum(1 for d in all_decisions if d["decision"] == "merge"),
        "keep_separate_count": sum(1 for d in all_decisions if d["decision"] == "keep_separate"),
        "final_merged_entity_count": len(final_entities),
        "type_distribution": dict(sorted(type_dist.items())),
        "applied_merges": report_merges,
        "applied_alias_removals": report_alias_removals,
        "id_remapping": old_to_new_id,
    }

    return final_entities, alias_map, report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="应用大模型判定结果，生成正式实体合并产物")
    parser.add_argument("--preview", type=Path, default=DEFAULT_PREVIEW_PATH,
                        help="规则预归并结果 JSONL")
    parser.add_argument("--decisions", type=Path, nargs="+", default=DEFAULT_DECISIONS_PATHS,
                        help="大模型判定结果 JSONL（可多个）")
    parser.add_argument("--output-merged", type=Path, default=DEFAULT_OUTPUT_MERGED_PATH)
    parser.add_argument("--output-alias-map", type=Path, default=DEFAULT_OUTPUT_ALIAS_MAP_PATH)
    parser.add_argument("--output-report", type=Path, default=DEFAULT_OUTPUT_REPORT_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    print(f"读取规则预归并结果: {args.preview}")
    preview_entities = load_jsonl(args.preview)
    print(f"  预归并实体数: {len(preview_entities)}")

    print("读取大模型判定结果:")
    batches = load_all_decisions(args.decisions)
    print(f"  有效 batch 数: {len(batches)}")

    merge_map, all_decisions = extract_merge_pairs(batches)
    print(f"  总判定数: {len(all_decisions)}")
    print(f"  merge 判定: {sum(1 for d in all_decisions if d['decision'] == 'merge')}")
    print(f"  keep_separate 判定: {sum(1 for d in all_decisions if d['decision'] == 'keep_separate')}")

    final_entities, alias_map, report = apply_decisions(preview_entities, merge_map, all_decisions)

    write_jsonl(args.output_merged, final_entities)
    write_json(args.output_alias_map, alias_map)
    write_json(args.output_report, report)

    print(f"\n最终实体数: {report['final_merged_entity_count']}")
    for etype, count in sorted(report["type_distribution"].items()):
        print(f"  - {etype}: {count}")
    print(f"\n输出:")
    print(f"  merged: {args.output_merged}")
    print(f"  alias_map: {args.output_alias_map}")
    print(f"  report: {args.output_report}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
