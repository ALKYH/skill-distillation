from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .llm import LLMClient
from .tools import Tool, default_tools


DEFAULT_SYSTEM_PROMPT = """你是 DeepAgent，一个可以通过工具逐步完成任务的智能体。

工作规则：
1. 先理解用户目标，再选择是否调用工具。
2. 需要读取、列出或写入文件时必须调用工具，不要凭空假设文件内容。
3. 所有中文内容必须保持 UTF-8。
4. 当任务完成时，调用 final_answer 给出最终答案。
"""


@dataclass
class AgentResult:
    answer: str
    messages: list[dict[str, Any]]
    steps: int


class DeepAgent:
    """A tiny tool-using agent loop for OpenAI-compatible chat completion APIs."""

    def __init__(
        self,
        llm: LLMClient,
        tools: list[Tool] | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_steps: int = 8,
    ) -> None:
        self.llm = llm
        self.tools = {tool.name: tool for tool in (tools or default_tools())}
        self.system_prompt = system_prompt
        self.max_steps = max_steps

    def run(self, task: str) -> AgentResult:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task},
        ]

        final_answer: str | None = None

        completed_steps = 0

        for step in range(1, self.max_steps + 1):
            completed_steps = step
            response = self.llm.chat(messages=messages, tools=list(self.tools.values()))
            message = response["choices"][0]["message"]
            messages.append(message)

            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                content = message.get("content") or ""
                final_answer = content.strip()
                break

            for tool_call in tool_calls:
                tool_name = tool_call.get("function", {}).get("name", "")
                raw_arguments = tool_call.get("function", {}).get("arguments") or "{}"
                tool_result = self._call_tool(tool_name, raw_arguments)

                if tool_name == "final_answer":
                    final_answer = tool_result

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call["id"],
                        "name": tool_name,
                        "content": tool_result,
                    }
                )

            if final_answer is not None:
                break
        else:
            final_answer = "Agent reached the maximum step limit before producing a final answer."

        return AgentResult(answer=final_answer, messages=messages, steps=completed_steps)

    def _call_tool(self, tool_name: str, raw_arguments: str) -> str:
        tool = self.tools.get(tool_name)
        if tool is None:
            return json.dumps(
                {"ok": False, "error": f"Unknown tool: {tool_name}"},
                ensure_ascii=False,
            )

        try:
            arguments = json.loads(raw_arguments)
        except json.JSONDecodeError as exc:
            return json.dumps(
                {"ok": False, "error": f"Invalid JSON arguments: {exc}"},
                ensure_ascii=False,
            )

        try:
            result = tool.handler(**arguments)
            if isinstance(result, str):
                return result
            return json.dumps(result, ensure_ascii=False)
        except Exception as exc:  # noqa: BLE001 - tool errors should be returned to the agent.
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)
