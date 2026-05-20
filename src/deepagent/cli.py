from __future__ import annotations

import argparse
import json
import sys

from .agent import DeepAgent
from .llm import LLMClient, LLMConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the minimal DeepAgent.")
    parser.add_argument("task", nargs="*", help="Task for the agent. Chinese text is supported.")
    parser.add_argument("--max-steps", type=int, default=8, help="Maximum agent loop steps.")
    parser.add_argument("--show-trace", action="store_true", help="Print internal messages as JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    task = " ".join(args.task).strip()

    if not task:
        parser.error("Please provide a task, for example: deepagent \"用中文介绍这个项目\"")

    try:
        config = LLMConfig.from_env()
        agent = DeepAgent(llm=LLMClient(config), max_steps=args.max_steps)
        result = agent.run(task)
    except Exception as exc:  # noqa: BLE001 - CLI should print readable failures.
        print(f"DeepAgent failed: {exc}", file=sys.stderr)
        return 1

    print(result.answer)

    if args.show_trace:
        print("\n--- trace ---")
        print(json.dumps(result.messages, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
