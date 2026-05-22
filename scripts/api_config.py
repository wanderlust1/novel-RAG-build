#!/usr/bin/env python3
"""本地 API 配置读取工具。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "api_keys.json"
CONFIG_PATH_ENV = "NOVEL_RAG_CONFIG"


def get_config_path() -> Path:
    config_path = os.environ.get(CONFIG_PATH_ENV, "").strip()
    if config_path:
        return Path(config_path).expanduser().resolve()
    return DEFAULT_CONFIG_PATH


def load_local_config() -> dict[str, Any]:
    path = get_config_path()
    if not path.exists():
        return {}

    content = path.read_text(encoding="utf-8").strip()
    if not content:
        return {}

    data = json.loads(content)
    if not isinstance(data, dict):
        raise ValueError(f"配置文件格式错误，顶层必须是对象: {path}")
    return data


def get_config_value(config_key: str, env_var: str) -> str:
    env_value = os.environ.get(env_var, "").strip()
    if env_value:
        return env_value

    config = load_local_config()
    value = str(config.get(config_key, "")).strip()
    return value


def get_zhipuai_api_key() -> str:
    return get_config_value("zhipuai_api_key", "ZHIPUAI_API_KEY")


def get_deepseek_api_key() -> str:
    return get_config_value("deepseek_api_key", "DEEPSEEK_API_KEY")
