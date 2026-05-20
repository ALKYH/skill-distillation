from __future__ import annotations

import time
from typing import Protocol

from deepagent.llm import LLMClient


class TextGenerator(Protocol):
    def complete(self, system: str, prompt: str) -> str:
        """Return generated text for a prompt."""


class ChatCompletionTextGenerator:
    """Small adapter from the existing DeepAgent LLM client to plain text completion."""

    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def complete(self, system: str, prompt: str) -> str:
        started_at = time.monotonic()
        print(
            f"[llm] chat request started prompt_chars={len(prompt)} system_chars={len(system)}",
            flush=True,
        )
        response = self.client.chat(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            tools=[],
        )
        content = (response["choices"][0]["message"].get("content") or "").strip()
        elapsed = time.monotonic() - started_at
        print(f"[llm] chat request finished elapsed={elapsed:.1f}s output_chars={len(content)}", flush=True)
        return content


class SafeTextGenerator:
    """Wrap a text generator and return an empty string on failure so callers can fallback."""

    def __init__(self, inner: TextGenerator) -> None:
        self.inner = inner
        self.last_error: str | None = None

    def complete(self, system: str, prompt: str) -> str:
        try:
            self.last_error = None
            return self.inner.complete(system, prompt)
        except Exception as exc:  # noqa: BLE001 - fallback is intentional for long-running training.
            self.last_error = str(exc)
            print(f"[llm] chat request failed; falling back if possible: {self.last_error}", flush=True)
            return ""
