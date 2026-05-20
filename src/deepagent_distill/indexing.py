from __future__ import annotations

import re
from pathlib import Path

from .core import DistillAgent, RunContext
from .cache import content_hash
from .models import SkillRecord


SECTION_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
RESOURCE_RE = re.compile(r"`([^`]+\.(?:py|md|json|yaml|yml|toml|txt|docx|pdf|pptx|xlsx|sh|ps1))`")
FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*", re.DOTALL)
CODE_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_-]*)\n(.*?)```", re.DOTALL)
TABLE_BLOCK_RE = re.compile(r"(?m)(^\|.+\|\s*\n^\|[-:\s|]+\|\s*(?:\n^\|.*\|\s*)+)")


class SkillIndexer(DistillAgent):
    """Rule-first skill indexer. LLM summaries can be added behind this interface later."""

    name = "SkillIndexer"

    def discover(self, skills_path: Path, max_samples: int | None = None) -> list[Path]:
        root = skills_path.resolve()
        if root.is_file():
            paths = [root]
        else:
            paths = sorted(root.rglob("SKILL.md"))
            if not paths:
                paths = sorted(root.rglob("*.md"))

        if max_samples is not None:
            return paths[:max_samples]
        return paths

    def index_path(self, path: Path) -> SkillRecord:
        content = path.read_text(encoding="utf-8")
        sections = [match.group(2).strip() for match in SECTION_RE.finditer(content)]
        title = sections[0] if sections else path.parent.name or path.stem
        description = self._description(content, title)
        capabilities = self._collect_capabilities(content)
        triggers = self._collect_lines(content, ("trigger", "use when", "when to use", "触发", "适用"))
        constraints = self._collect_lines(content, ("must", "never", "constraint", "必须", "不要", "约束", "utf-8"))
        resources = sorted(set(RESOURCE_RE.findall(content)))
        metadata_block = self._metadata_block(content)
        table_blocks = self._table_blocks(content)
        code_blocks = self._code_blocks(content)
        fewshot_blocks = self._fewshot_blocks(content, code_blocks)
        companion_files = self._companion_files(path)
        companion_file_types = self._companion_file_types(companion_files)
        format_features = self._format_features(content, metadata_block, table_blocks, code_blocks, fewshot_blocks)
        summary = self._summary(
            title,
            description,
            sections,
            capabilities,
            constraints,
            resources,
            metadata_block,
            table_blocks,
            code_blocks,
            fewshot_blocks,
            companion_files,
        )

        return SkillRecord(
            skill_id=self._skill_id(path),
            path=str(path),
            title=title,
            description=description,
            content=content,
            content_hash=content_hash(content),
            sections=sections,
            capabilities=capabilities[:12],
            triggers=triggers[:12],
            constraints=constraints[:12],
            resources=resources[:20],
            metadata_block=metadata_block,
            table_blocks=table_blocks[:4],
            code_blocks=code_blocks[:6],
            fewshot_blocks=fewshot_blocks[:6],
            companion_files=companion_files[:80],
            companion_file_types=companion_file_types[:20],
            format_features=format_features,
            summary=summary,
        )

    def index(
        self,
        skills_path: Path,
        max_samples: int | None = None,
        context: RunContext | None = None,
    ) -> list[SkillRecord]:
        paths = self.discover(skills_path, max_samples=max_samples)
        records = [self.index_path(path) for path in paths]
        self.emit(context, "index", f"Indexed {len(records)} skill files.", paths=[str(path) for path in paths])
        return records

    def _description(self, content: str, title: str) -> str:
        normalized_title = title.strip("# ").strip()
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", content) if part.strip()]
        for paragraph in paragraphs:
            plain = re.sub(r"^#{1,6}\s+", "", paragraph).strip()
            if plain and plain != normalized_title:
                return " ".join(plain.split())[:500]
        return normalized_title

    def _collect_lines(self, content: str, keywords: tuple[str, ...]) -> list[str]:
        found: list[str] = []
        for line in content.splitlines():
            clean = line.strip(" -*\t")
            if not clean or self._is_structural_or_data_line(clean):
                continue
            lowered = clean.lower()
            if any(keyword.lower() in lowered for keyword in keywords):
                found.append(clean[:240])
        return found

    def _collect_capabilities(self, content: str) -> list[str]:
        found: list[str] = []
        capture_next = False
        for line in content.splitlines():
            clean = line.strip(" -*\t")
            if not clean:
                continue
            if re.match(r"^#{1,6}\s*(功能概述|功能描述|核心功能|overview|capabilities?)\s*$", clean, re.IGNORECASE):
                capture_next = True
                continue
            if self._is_structural_or_data_line(clean):
                continue
            lowered = clean.lower()
            looks_capability = any(token in lowered for token in ("用于", "能够", "支持", "use when", "used to", "capability"))
            if capture_next or looks_capability:
                found.append(clean[:240])
                capture_next = False
            if len(found) >= 12:
                break
        return found

    def _is_structural_or_data_line(self, clean: str) -> bool:
        lowered = clean.lower()
        if clean.startswith("#"):
            return True
        if clean.startswith("|") and clean.endswith("|"):
            return True
        if lowered.startswith(("python ", "pip ", "curl ", "bash ", "node ", "npm ", "uv ", "run_")):
            return True
        if re.match(r"^[\w.-]+\s*:", clean) and len(clean.split()) <= 8:
            return True
        if re.search(r"[a-zA-Z]:\\|/[\w./-]+|\\[\w.\\-]+", clean):
            return True
        if clean.startswith("```") or clean in {"---", "..."}:
            return True
        return False

    def _summary(
        self,
        title: str,
        description: str,
        sections: list[str],
        capabilities: list[str],
        constraints: list[str],
        resources: list[str],
        metadata_block: str,
        table_blocks: list[str],
        code_blocks: list[str],
        fewshot_blocks: list[str],
        companion_files: list[str],
    ) -> str:
        parts = [
            f"Title: {title}",
            f"Description: {description}",
            f"Sections: {', '.join(sections[:8]) if sections else 'none'}",
        ]
        if capabilities:
            parts.append(f"Capabilities: {'; '.join(capabilities[:5])}")
        if constraints:
            parts.append(f"Constraints: {'; '.join(constraints[:5])}")
        if resources:
            parts.append(f"Resources: {', '.join(resources[:8])}")
        if metadata_block:
            parts.append("Has metadata/front matter: yes")
        if table_blocks:
            parts.append(f"Tables: {len(table_blocks)}")
        if code_blocks:
            parts.append(f"Code blocks: {len(code_blocks)}")
        if fewshot_blocks:
            parts.append(f"Example-like blocks: {len(fewshot_blocks)}")
        if companion_files:
            parts.append(f"Companion files: {len(companion_files)}")
        return "\n".join(parts)

    def _metadata_block(self, content: str) -> str:
        match = FRONT_MATTER_RE.search(content)
        return match.group(0).strip()[:2000] if match else ""

    def _table_blocks(self, content: str) -> list[str]:
        return [match.group(1).strip()[:2000] for match in TABLE_BLOCK_RE.finditer(content)]

    def _code_blocks(self, content: str) -> list[str]:
        blocks: list[str] = []
        for language, body in CODE_BLOCK_RE.findall(content):
            blocks.append(f"```{language}\n{body.strip()[:1800]}\n```")
        return blocks

    def _fewshot_blocks(self, content: str, code_blocks: list[str]) -> list[str]:
        blocks: list[str] = []
        lines = content.splitlines()
        for index, line in enumerate(lines):
            lowered = line.lower()
            if any(marker in lowered for marker in ("example", "示例", "few-shot", "fewshot", "input", "output", "输入", "输出")):
                snippet = "\n".join(lines[index : index + 12]).strip()
                if snippet:
                    blocks.append(snippet[:1800])
        blocks.extend(block for block in code_blocks if "input" in block.lower() or "output" in block.lower())
        return blocks[:8]

    def _format_features(
        self,
        content: str,
        metadata_block: str,
        table_blocks: list[str],
        code_blocks: list[str],
        fewshot_blocks: list[str],
    ) -> dict[str, int]:
        return {
            "heading_count": len(SECTION_RE.findall(content)),
            "table_count": len(table_blocks),
            "code_block_count": len(code_blocks),
            "fewshot_count": len(fewshot_blocks),
            "metadata_block_count": 1 if metadata_block else 0,
            "list_item_count": len(re.findall(r"(?m)^\s*(?:[-*]|\d+\.)\s+", content)),
        }

    def _companion_files(self, skill_path: Path) -> list[str]:
        root = skill_path.parent
        files: list[str] = []
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path == skill_path:
                continue
            try:
                relative = path.relative_to(root).as_posix()
            except ValueError:
                continue
            files.append(relative)
        return files

    def _companion_file_types(self, companion_files: list[str]) -> list[str]:
        types: set[str] = set()
        for file in companion_files:
            suffix = Path(file).suffix.lower()
            if suffix:
                types.add(suffix)
            else:
                types.add("<no_ext>")
        return sorted(types)

    def _skill_id(self, path: Path) -> str:
        if path.name.lower() == "skill.md":
            return path.parent.name
        return path.stem
