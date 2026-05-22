#!/usr/bin/env python3
"""按章节抽样调用不同 LLM，生成结构化抽取样本。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from deepseek_client import DeepSeekClient
from glm_client import GLMClient
from llm_json import parse_json_output


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHAPTERS_JSONL = PROJECT_ROOT / "data" / "txt" / "chapters.jsonl"
DEFAULT_PROMPT = PROJECT_ROOT / "data" / "prompts" / "prompt_version_v1.md"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "sample_outputs"
DEFAULT_PROVIDER = "glm"
DEFAULT_MODEL_BY_PROVIDER = {
    "glm": "glm-5.1",
    "deepseek": "deepseek-v4-flash",
}
REQUIRED_FIELDS = {
    "chapter_id",
    "chapter_no",
    "title",
    "summary",
    "one_sentence",
    "characters",
    "locations",
    "organizations",
    "items",
    "skills",
    "realms",
    "events",
    "relationship_changes",
    "foreshadowing",
    "conflicts",
    "state_changes",
    "evidence",
}


def load_chapters(path: Path) -> dict[int, dict[str, Any]]:
    chapters: dict[int, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            if not line.strip():
                continue
            chapter = json.loads(line)
            chapters[int(chapter["chapter_no"])] = chapter
    return chapters


def build_user_payload(chapter: dict[str, Any]) -> str:
    payload = {
        "chapter_id": chapter["chapter_id"],
        "chapter_no": chapter["chapter_no"],
        "title": chapter["title"],
        "text": chapter["text"],
    }
    return json.dumps(payload, ensure_ascii=False)


def validate_extract(result: dict[str, Any], chapter: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    missing_fields = sorted(REQUIRED_FIELDS - set(result))
    if missing_fields:
        errors.append(f"缺少字段: {', '.join(missing_fields)}")
    if result.get("chapter_id") != chapter["chapter_id"]:
        errors.append(f"chapter_id 不匹配: {result.get('chapter_id')} != {chapter['chapter_id']}")
    if result.get("chapter_no") != chapter["chapter_no"]:
        errors.append(f"chapter_no 不匹配: {result.get('chapter_no')} != {chapter['chapter_no']}")
    if result.get("title") != chapter["title"]:
        errors.append(f"title 不匹配: {result.get('title')} != {chapter['title']}")
    return errors


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def manifest_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(resolved)


def build_client(
    provider: str,
    model: str,
    timeout: float,
    max_retries: int,
):
    if provider == "glm":
        return GLMClient(model=model, max_retries=max_retries, retry_delay=2, timeout=timeout)
    if provider == "deepseek":
        return DeepSeekClient(model=model, max_retries=max_retries, retry_delay=2, timeout=timeout)
    raise ValueError(f"不支持的 provider: {provider}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="抽样章节并调用不同 LLM 生成结构化抽取样本")
    parser.add_argument("--chapters-jsonl", type=Path, default=DEFAULT_CHAPTERS_JSONL)
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--chapter-nos", nargs="+", type=int, default=[1, 2, 20, 38])
    parser.add_argument("--provider", choices=sorted(DEFAULT_MODEL_BY_PROVIDER), default=DEFAULT_PROVIDER)
    parser.add_argument("--model")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--max-retries", type=int, default=1)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir = args.output_dir.resolve()
    chapters = load_chapters(args.chapters_jsonl)
    prompt = args.prompt.read_text(encoding="utf-8")
    model = args.model or DEFAULT_MODEL_BY_PROVIDER[args.provider]
    client = build_client(
        provider=args.provider,
        model=model,
        timeout=args.timeout,
        max_retries=args.max_retries,
    )

    manifest: list[dict[str, Any]] = []
    for chapter_no in args.chapter_nos:
        if chapter_no not in chapters:
            raise ValueError(f"chapters.jsonl 中不存在第 {chapter_no} 章")

        chapter = chapters[chapter_no]
        chapter_id = chapter["chapter_id"]
        print(
            f"开始抽取: {chapter_id} {chapter['title']} ({len(chapter['text'])} 字)"
            f" provider={args.provider} model={model}",
            flush=True,
        )
        raw_path = args.output_dir / f"{chapter_id}.raw.txt"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        output_path = args.output_dir / f"{chapter_id}.json"
        try:
            raw_text = client.chat(
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": build_user_payload(chapter)},
                ],
                model=args.model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                response_format={"type": "json_object"},
            )
            raw_path.write_text(raw_text, encoding="utf-8")
        except Exception as exc:
            errors = [f"模型调用失败: {exc}"]
            manifest.append(
                {
                    "chapter_id": chapter_id,
                    "chapter_no": chapter_no,
                    "title": chapter["title"],
                    "provider": args.provider,
                    "model": model,
                    "output": manifest_path(output_path),
                    "raw_output": manifest_path(raw_path),
                    "valid": False,
                    "errors": errors,
                }
            )
            print(f"完成抽取: {chapter_id}，校验有问题", flush=True)
            for error in errors:
                print(f"  - {error}", file=sys.stderr)
            continue

        try:
            result = parse_json_output(raw_text)
            errors = validate_extract(result, chapter)
            write_json(output_path, result)
        except Exception as exc:
            errors = [f"JSON 解析失败: {exc}"]

        manifest.append(
            {
                "chapter_id": chapter_id,
                "chapter_no": chapter_no,
                "title": chapter["title"],
                "provider": args.provider,
                "model": model,
                "output": manifest_path(output_path),
                "raw_output": manifest_path(raw_path),
                "valid": not errors,
                "errors": errors,
            }
        )
        status = "通过" if not errors else "有问题"
        print(f"完成抽取: {chapter_id}，校验{status}", flush=True)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)

    write_json(args.output_dir / "sample_manifest.json", manifest)
    failed = [item for item in manifest if not item["valid"]]
    print(f"抽样完成: {len(manifest)} 条，校验失败 {len(failed)} 条", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
