from __future__ import annotations

from .core import DistillAgent, RunContext
from .generation import SkillGenerator
from .models import GeneratedSkillRecord, RequirementRecord, SkillFamilyProfile, SkillRecord


class BaselineRunner(DistillAgent):
    """Generate baseline candidates for comparison with the coordinated agent loop."""

    name = "BaselineRunner"

    def __init__(self, generator: SkillGenerator | None = None) -> None:
        self.generator = generator or SkillGenerator()

    def direct(self, requirement: RequirementRecord, context: RunContext | None = None) -> GeneratedSkillRecord:
        self.emit(context, "direct", "Generated direct baseline candidate.", requirement_id=requirement.requirement_id)
        return self.generator.generate(requirement, meta_skill="", context=context, profile=None)

    def fixed_template(
        self,
        requirement: RequirementRecord,
        profile: SkillFamilyProfile,
        context: RunContext | None = None,
    ) -> GeneratedSkillRecord:
        self.emit(context, "fixed_template", "Generated fixed-template baseline candidate.", requirement_id=requirement.requirement_id)
        candidate = self.generator.generate(requirement, meta_skill="", context=context, profile=profile)
        return GeneratedSkillRecord(
            skill_id=candidate.skill_id,
            requirement_id=candidate.requirement_id,
            content=candidate.content,
            generator="baseline-fixed-template",
            profile_used=True,
        )

    def nearest_example(
        self,
        requirement: RequirementRecord,
        examples: list[SkillRecord],
        context: RunContext | None = None,
    ) -> GeneratedSkillRecord:
        best = self._nearest(requirement.request, examples)
        content = "\n".join(
            [
                f"# {best.title} Adapted Skill",
                "",
                "Use this skill when the user request is similar to this generated requirement:",
                "",
                f"- {requirement.request}",
                "",
                "## Adapted From",
                "",
                f"- `{best.path}`",
                "",
                "## Reference Skill Pattern",
                "",
                best.content[:6000],
            ]
        )
        self.emit(context, "nearest_example", "Generated nearest-example baseline candidate.", source=best.skill_id)
        return GeneratedSkillRecord(
            skill_id=requirement.skill_id,
            requirement_id=requirement.requirement_id,
            content=content,
            generator="baseline-nearest-example",
        )

    def _nearest(self, request: str, examples: list[SkillRecord]) -> SkillRecord:
        if not examples:
            raise ValueError("Nearest-example baseline requires at least one example.")
        request_terms = set(request.lower().split())
        return max(
            examples,
            key=lambda skill: len(request_terms & set((skill.title + " " + skill.description).lower().split())),
        )
