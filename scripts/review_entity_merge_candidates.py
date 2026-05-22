#!/usr/bin/env python3
"""使用 DeepSeek 审核实体合并候选桶。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from deepseek_client import DeepSeekClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CANDIDATES_PATH = PROJECT_ROOT / "data" / "entity_merge_candidates.json"
DEFAULT_ENTITIES_PATH = PROJECT_ROOT / "data" / "entities_merged_rule_preview.jsonl"
DEFAULT_PROMPT_PATH = PROJECT_ROOT / "data" / "prompts" / "entity_merge_review_v1.md"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "entity_merge_decisions.deepseek.jsonl"
DEFAULT_MODEL = "deepseek-v4-pro"


def load_candidates(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_entities(path: Path) -> dict[str, dict[str, Any]]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {record["entity_id"]: record for record in records}


def build_candidate_payload(
    batch_id: str,
    batch_candidates: list[dict[str, Any]],
    entities_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    payload_candidates = []
    for idx, candidate in enumerate(batch_candidates, start=1):
        left_id, right_id = candidate["entity_ids"]
        payload_candidates.append(
            {
                "candidate_index": idx,
                "type": candidate["type"],
                "left": entities_by_id[left_id],
                "right": entities_by_id[right_id],
                "candidate_meta": candidate,
            }
        )
    return {
        "batch_id": batch_id,
        "candidates": payload_candidates,
    }


def chunk_list(items: list[dict[str, Any]], batch_size: int) -> list[list[dict[str, Any]]]:
    return [items[index : index + batch_size] for index in range(0, len(items), batch_size)]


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
        if item.get("decision") not in {"merge", "keep_separate", "review"}:
            errors.append(f"非法 decision: {item.get('decision')}")
        if item.get("confidence") not in {"high", "medium", "low"}:
            errors.append(f"非法 confidence: {item.get('confidence')}")
    return errors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用 DeepSeek 审核实体合并候选桶")
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES_PATH)
    parser.add_argument("--entities", type=Path, default=DEFAULT_ENTITIES_PATH)
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="0 表示不限制")
    parser.add_argument("--max-tokens", type=int, default=12000)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument(
        "--confidences",
        nargs="+",
        default=["manual", "high"],
        help="仅处理这些置信度的候选，例如 manual high",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    prompt = args.prompt.read_text(encoding="utf-8")
    entities_by_id = load_entities(args.entities)
    candidates = load_candidates(args.candidates)
    filtered = [candidate for candidate in candidates if candidate.get("confidence") in set(args.confidences)]
    if args.offset:
        filtered = filtered[args.offset :]
    if args.limit:
        filtered = filtered[: args.limit]

    batches = chunk_list(filtered, args.batch_size)
    client = DeepSeekClient(
        model=args.model,
        max_retries=args.max_retries,
        timeout=args.timeout,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not args.output.exists():
        args.output.write_text("", encoding="utf-8")

    print(f"候选总数: {len(candidates)}")
    print(f"本次处理候选: {len(filtered)}")
    print(f"批次数: {len(batches)}")

    for batch_index, batch in enumerate(batches, start=1):
        batch_id = f"batch_{batch_index:03d}"
        payload = build_candidate_payload(batch_id, batch, entities_by_id)
        print(f"开始处理 {batch_id}，候选数={len(batch)}", flush=True)
        response = client.chat_json(
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            model=args.model,
            temperature=0.1,
            max_tokens=args.max_tokens,
        )
        errors = validate_response(response, expected_count=len(batch), batch_id=batch_id)
        output_record = {
            "batch_id": batch_id,
            "model": args.model,
            "candidate_count": len(batch),
            "candidate_entity_ids": [candidate["entity_ids"] for candidate in batch],
            "valid": not errors,
            "errors": errors,
            "response": response,
        }
        with args.output.open("a", encoding="utf-8") as file:
            file.write(json.dumps(output_record, ensure_ascii=False) + "\n")
        status = "通过" if not errors else "有问题"
        print(f"完成处理 {batch_id}，校验{status}", flush=True)
        for error in errors:
            print(f"  - {error}", flush=True)

    print(f"输出文件: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
