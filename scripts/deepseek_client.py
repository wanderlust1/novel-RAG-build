#!/usr/bin/env python3
"""
DeepSeek API 可复用调用封装

支持：
- OpenAI Chat Completions 兼容调用
- 重试（指数退避）
- JSON 输出解析
- 超时控制
- DeepSeek 旧模型别名兼容
"""

from __future__ import annotations

import json
import time
from typing import Optional

import httpx

from api_config import get_deepseek_api_key
from llm_json import parse_json_output


API_BASE_URL = "https://api.deepseek.com"
CHAT_COMPLETIONS_PATH = "/chat/completions"
MODEL_MAP = {
    "deepseek-v4-flash": "deepseek-v4-flash",
    "deepseek-v4-pro": "deepseek-v4-pro",
    # 兼容旧模型名
    "deepseek-chat": "deepseek-v4-flash",
    "deepseek-reasoner": "deepseek-v4-flash",
}
LEGACY_THINKING_MAP = {
    "deepseek-v4-flash": {"type": "disabled"},
    "deepseek-v4-pro": {"type": "disabled"},
    "deepseek-chat": {"type": "disabled"},
    "deepseek-reasoner": {"type": "enabled"},
}
DEFAULT_MODEL = "deepseek-v4-flash"
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_DELAY = 2  # 秒
DEFAULT_TIMEOUT = 120  # 秒
DEFAULT_LOG_ENABLED = True


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _message_chars(messages: list[dict]) -> int:
    total = 0
    for message in messages:
        content = message.get("content", "")
        if isinstance(content, str):
            total += len(content)
        else:
            total += len(json.dumps(content, ensure_ascii=False))
    return total


def _short_error(error: Exception, limit: int = 500) -> str:
    text = str(error).replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "..."


class DeepSeekClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_MODEL,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_delay: float = DEFAULT_RETRY_DELAY,
        timeout: float = DEFAULT_TIMEOUT,
        log_enabled: bool = DEFAULT_LOG_ENABLED,
        base_url: str = API_BASE_URL,
    ):
        key = (api_key or get_deepseek_api_key()).strip()
        if not key:
            raise ValueError(
                "未提供 API key，请传入 api_key 参数，或设置 DEEPSEEK_API_KEY 环境变量，"
                "或在 config/api_keys.json 中配置 deepseek_api_key"
            )
        self.api_key = key
        self.model = model
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.timeout = timeout
        self.log_enabled = log_enabled
        self.base_url = base_url.rstrip("/")
        self.http_client = httpx.Client(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            timeout=self.timeout,
        )

    def _log(self, message: str) -> None:
        if self.log_enabled:
            print(f"[{_now()}] [DeepSeek] {message}", flush=True)

    def _resolve_model(self, model: Optional[str]) -> tuple[str, Optional[dict]]:
        raw_model = model or self.model
        api_model = MODEL_MAP.get(raw_model, raw_model)
        thinking = LEGACY_THINKING_MAP.get(raw_model)
        return api_model, thinking

    def chat(
        self,
        messages: list[dict],
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 4096,
        response_format: Optional[dict] = None,
    ) -> str:
        """调用 DeepSeek chat completion，返回助手回复文本。"""
        model, thinking = self._resolve_model(model)
        last_err = None
        message_count = len(messages)
        input_chars = _message_chars(messages)
        response_format_type = response_format.get("type") if response_format else "text"
        for attempt in range(self.max_retries):
            started_at = time.monotonic()
            try:
                payload = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                if response_format:
                    payload["response_format"] = response_format
                if thinking:
                    payload["thinking"] = thinking

                self._log(
                    "请求开始 "
                    f"model={model} "
                    f"attempt={attempt + 1}/{self.max_retries} "
                    f"messages={message_count} "
                    f"input_chars={input_chars} "
                    f"max_tokens={max_tokens} "
                    f"temperature={temperature} "
                    f"response_format={response_format_type} "
                    f"timeout={self.timeout}s"
                )

                response = self.http_client.post(CHAT_COMPLETIONS_PATH, json=payload)
                response.raise_for_status()
                data = response.json()
                choice = data["choices"][0]
                message = choice["message"]
                content = message.get("content") or ""
                elapsed = time.monotonic() - started_at
                usage = data.get("usage") or {}
                finish_reason = choice.get("finish_reason")
                usage_text = ""
                if usage:
                    usage_text = (
                        f" prompt_tokens={usage.get('prompt_tokens', '')}"
                        f" completion_tokens={usage.get('completion_tokens', '')}"
                        f" total_tokens={usage.get('total_tokens', '')}"
                    )
                self._log(
                    "请求成功 "
                    f"model={model} "
                    f"attempt={attempt + 1}/{self.max_retries} "
                    f"elapsed={elapsed:.2f}s "
                    f"response_chars={len(content)} "
                    f"finish_reason={finish_reason}"
                    f"{usage_text}"
                )
                return content
            except Exception as e:
                last_err = e
                elapsed = time.monotonic() - started_at
                self._log(
                    "请求失败 "
                    f"model={model} "
                    f"attempt={attempt + 1}/{self.max_retries} "
                    f"elapsed={elapsed:.2f}s "
                    f"error={type(e).__name__}: {_short_error(e)}"
                )
                if attempt < self.max_retries - 1:
                    delay = self.retry_delay * (2 ** attempt)
                    self._log(f"准备重试 delay={delay}s next_attempt={attempt + 2}/{self.max_retries}")
                    time.sleep(delay)
        raise RuntimeError(f"调用 DeepSeek 失败（重试 {self.max_retries} 次）: {last_err}")

    def chat_json(
        self,
        messages: list[dict],
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> dict:
        """调用 DeepSeek 并解析 JSON 输出。"""
        text = self.chat(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
        return parse_json_output(text)
