from __future__ import annotations

import json

from .core import DistillAgent, RunContext
from .llm_bridge import TextGenerator
from .models import RequirementRecord, SkillFamilyProfile, SkillRecord


class RequirementSynthesizer(DistillAgent):
    """Create user-like requirements from indexed skills."""

    name = "RequirementSynthesizer"

    def __init__(self, llm: TextGenerator | None = None) -> None:
        self.llm = llm

    def synthesize(
        self,
        skills: list[SkillRecord],
        per_skill: int = 1,
        context: RunContext | None = None,
        profile: SkillFamilyProfile | None = None,
    ) -> list[RequirementRecord]:
        records: list[RequirementRecord] = []
        for skill in skills:
            variants = self._llm_variants(skill, per_skill, context) if self.llm else self._variants(skill, profile)
            variants = variants[:per_skill]
            for index, request in enumerate(variants, start=1):
                records.append(
                    RequirementRecord(
                        skill_id=skill.skill_id,
                        requirement_id=f"{skill.skill_id}-{index}",
                        request=request,
                        language="zh",
                    )
                )
        self.emit(context, "synthesize", f"Generated {len(records)} synthetic requirements.", per_skill=per_skill)
        return records

    def _variants(self, skill: SkillRecord, profile: SkillFamilyProfile | None = None) -> list[str]:
        title = skill.title.strip()
        description = skill.description.strip()
        capability = skill.capabilities[0] if skill.capabilities else description
        shared_constraint = ""
        if profile and profile.common_constraints:
            shared_constraint = f"，并遵守这类 skill 的通用约束：{profile.common_constraints[0]}"
        shared_sections = ""
        if profile and profile.required_sections:
            shared_sections = f"，结构上包含 {', '.join(profile.required_sections[:5])}"
        variants = [
            f"请帮我生成一个用于「{title}」的 skill，要求覆盖核心工作流、触发条件、约束和资源使用方式。",
            f"我需要一个能处理「{description or title}」场景的 skill，请输出可直接保存为 SKILL.md 的内容{shared_sections}{shared_constraint}。",
            f"基于这个能力需求生成 skill：{capability}",
        ]
        if profile and profile.is_highly_templated:
            variants.append(f"按当前 skill 家族的固定模板生成一个「{title}」skill，重点保持章节和约束一致。")
        return variants

    def _llm_variants(self, skill: SkillRecord, per_skill: int, context: RunContext | None) -> list[str]:
        if context is not None and not context.budget.can_call_llm():
            return self._variants(skill)

        system = "You synthesize realistic Chinese user requirements for creating SKILL.md files. Return JSON only."
        prompt = "\n".join(
            [
                "根据下面的 skill 摘要，生成用户可能提出的需求。",
                f"数量: {per_skill}",
                "输出 JSON 数组，每个元素是字符串。不要复制原文大段内容。",
                "",
                skill.summary,
            ]
        )
        raw = self.llm.complete(system, prompt) if self.llm else ""
        if not raw:
            self.emit(context, "llm_fallback", "Requirement LLM generation failed or returned empty; using template.")
            return self._variants(skill)
        if context is not None:
            context.budget.record_text(system, prompt, raw, llm_calls=1)
        try:
            values = json.loads(raw)
            if isinstance(values, list):
                parsed = [str(item).strip() for item in values if str(item).strip()]
                if parsed:
                    return parsed
        except json.JSONDecodeError:
            pass
        return self._variants(skill)
