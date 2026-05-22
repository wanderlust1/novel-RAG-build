#!/usr/bin/env python3
"""LLM 输出 JSON 解析工具。"""

from __future__ import annotations

import json
import re


def parse_json_output(text: str) -> dict:
    """从模型输出中解析 JSON，兼容 markdown code block 包裹的情况。"""
    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass

    raise ValueError(f"无法从模型输出中解析 JSON，输出前200字: {text[:200]}")
