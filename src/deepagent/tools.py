from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


ToolHandler = Callable[..., Any]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def default_tools(root: Path | None = None) -> list[Tool]:
    workspace = (root or Path.cwd()).resolve()

    def safe_path(path: str) -> Path:
        target = (workspace / path).resolve()
        if target != workspace and workspace not in target.parents:
            raise ValueError(f"Path escapes workspace: {path}")
        return target

    def think(note: str) -> dict[str, Any]:
        return {"ok": True, "note": note}

    def final_answer(answer: str) -> str:
        return answer

    def list_files(path: str = ".") -> dict[str, Any]:
        target = safe_path(path)
        if not target.exists():
            return {"ok": False, "error": f"Path not found: {path}"}
        if not target.is_dir():
            return {"ok": False, "error": f"Not a directory: {path}"}
        return {
            "ok": True,
            "files": [
                {
                    "name": item.name,
                    "path": str(item.relative_to(workspace)),
                    "type": "directory" if item.is_dir() else "file",
                }
                for item in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            ],
        }

    def read_text_file(path: str) -> dict[str, Any]:
        target = safe_path(path)
        if not target.exists():
            return {"ok": False, "error": f"File not found: {path}"}
        if not target.is_file():
            return {"ok": False, "error": f"Not a file: {path}"}
        return {"ok": True, "path": path, "content": target.read_text(encoding="utf-8")}

    def write_text_file(path: str, content: str) -> dict[str, Any]:
        target = safe_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")
        return {"ok": True, "path": path, "bytes": len(content.encode("utf-8"))}

    return [
        Tool(
            name="think",
            description="Record a short internal thought or plan before acting.",
            parameters={
                "type": "object",
                "properties": {"note": {"type": "string", "description": "Short thought or plan."}},
                "required": ["note"],
                "additionalProperties": False,
            },
            handler=think,
        ),
        Tool(
            name="final_answer",
            description="Return the final answer to the user when the task is complete.",
            parameters={
                "type": "object",
                "properties": {"answer": {"type": "string", "description": "Final user-facing answer."}},
                "required": ["answer"],
                "additionalProperties": False,
            },
            handler=final_answer,
        ),
        Tool(
            name="list_files",
            description="List files and directories under a workspace path.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Directory path.", "default": "."}},
                "additionalProperties": False,
            },
            handler=list_files,
        ),
        Tool(
            name="read_text_file",
            description="Read a UTF-8 text file from the workspace.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string", "description": "File path to read."}},
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=read_text_file,
        ),
        Tool(
            name="write_text_file",
            description="Write a UTF-8 text file in the workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to write."},
                    "content": {"type": "string", "description": "UTF-8 text content."},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
            handler=write_text_file,
        ),
    ]
