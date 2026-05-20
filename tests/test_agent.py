from __future__ import annotations

from typing import Any

from deepagent.agent import DeepAgent


class FakeLLM:
    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages: list[dict[str, Any]], tools: list[Any]) -> dict[str, Any]:
        self.calls += 1
        if self.calls == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "write_text_file",
                                        "arguments": '{"path":"中文.txt","content":"你好，DeepAgent"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            }

        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {
                                    "name": "final_answer",
                                    "arguments": '{"answer":"已写入中文文件。"}',
                                },
                            }
                        ],
                    }
                }
            ]
        }


def test_agent_runs_with_tool_calls(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    agent = DeepAgent(llm=FakeLLM(), max_steps=3)  # type: ignore[arg-type]
    result = agent.run("写入中文文件")

    assert result.answer == "已写入中文文件。"
    assert (tmp_path / "中文.txt").read_text(encoding="utf-8") == "你好，DeepAgent"
