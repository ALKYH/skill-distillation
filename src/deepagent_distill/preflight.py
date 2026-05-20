from __future__ import annotations

from deepagent.llm import LLMClient, LLMConfig

from .env import load_dotenv


def main() -> int:
    load_dotenv()
    client = LLMClient(LLMConfig.from_env())
    response = client.chat(
        messages=[
            {"role": "system", "content": "Reply with OK only."},
            {"role": "user", "content": "API preflight"},
        ],
        tools=[],
    )
    content = response["choices"][0]["message"].get("content") or ""
    print(content.strip() or "OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
