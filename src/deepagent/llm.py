from __future__ import annotations

import json
import os
import ssl
import time
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .tools import Tool


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    model: str = "gpt-4o-mini"
    base_url: str = "https://api.openai.com/v1"
    temperature: float = 0.2
    timeout_seconds: int = 60
    max_retries: int = 3
    retry_base_delay_seconds: float = 2.0

    @classmethod
    def from_env(cls) -> "LLMConfig":
        api_key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Missing LLM_API_KEY or OPENAI_API_KEY environment variable.")

        return cls(
            api_key=api_key,
            model=os.environ.get("LLM_MODEL", cls.model),
            base_url=os.environ.get("LLM_BASE_URL", cls.base_url).rstrip("/"),
            temperature=float(os.environ.get("LLM_TEMPERATURE", cls.temperature)),
            timeout_seconds=int(os.environ.get("LLM_TIMEOUT_SECONDS", cls.timeout_seconds)),
            max_retries=int(os.environ.get("LLM_MAX_RETRIES", cls.max_retries)),
            retry_base_delay_seconds=float(
                os.environ.get("LLM_RETRY_BASE_DELAY_SECONDS", cls.retry_base_delay_seconds)
            ),
        )


class LLMClient:
    """Small OpenAI-compatible Chat Completions client using only the standard library."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    def chat(self, messages: list[dict[str, Any]], tools: list[Tool]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
        }

        if tools:
            payload["tools"] = [tool.to_openai_tool() for tool in tools]
            payload["tool_choice"] = "auto"

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = Request(
            url=f"{self.config.base_url}/chat/completions",
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json; charset=utf-8",
                "Accept": "application/json",
            },
        )

        last_error: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                with urlopen(request, timeout=self.config.timeout_seconds) as response:
                    charset = response.headers.get_content_charset() or "utf-8"
                    return json.loads(response.read().decode(charset))
            except HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                last_error = RuntimeError(f"LLM API returned HTTP {exc.code}: {detail}")
                if exc.code not in {408, 409, 425, 429, 500, 502, 503, 504} or attempt >= self.config.max_retries:
                    raise last_error from exc
                self._sleep_before_retry(attempt, exc)
            except URLError as exc:
                last_error = RuntimeError(f"Failed to connect to LLM API: {exc.reason}")
                if attempt >= self.config.max_retries:
                    raise last_error from exc
                self._sleep_before_retry(attempt, exc)
            except (ssl.SSLError, TimeoutError, ConnectionError, OSError) as exc:
                last_error = RuntimeError(f"Transient LLM connection error: {exc}")
                if attempt >= self.config.max_retries:
                    raise last_error from exc
                self._sleep_before_retry(attempt, exc)

        raise last_error or RuntimeError("LLM API request failed.")

    def _sleep_before_retry(self, attempt: int, exc: Exception) -> None:
        retry_after = None
        if isinstance(exc, HTTPError):
            retry_after = exc.headers.get("Retry-After")
        if retry_after and retry_after.isdigit():
            delay = float(retry_after)
        else:
            delay = self.config.retry_base_delay_seconds * (2**attempt)
        time.sleep(delay)
