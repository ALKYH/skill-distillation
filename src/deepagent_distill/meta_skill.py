from __future__ import annotations

import re
from collections import Counter

from .core import DistillAgent, RunContext
from .llm_bridge import TextGenerator
from .models import GenerationContract, RequirementRecord, SkillFamilyProfile, SkillRecord


class MetaSkillGenerator(DistillAgent):
    """Generate a meta-skill that describes how to create skills like the samples."""

    name = "MetaSkillGenerator"

    def __init__(self, llm: TextGenerator | None = None) -> None:
        self.llm = llm

    def generate(
        self,
        skills: list[SkillRecord],
        requirements: list[RequirementRecord],
        context: RunContext | None = None,
        profile: SkillFamilyProfile | None = None,
    ) -> str:
        if self.llm and (context is None or context.budget.can_call_llm()):
            generated = self._generate_with_llm(skills, requirements, context, profile)
            if generated:
                self.emit(context, "generate", "Generated meta-skill with LLM.", skill_count=len(skills))
                return generated

        if profile and profile.generation_contract != GenerationContract():
            meta_skill = self._generate_from_contract(profile.generation_contract, requirements, profile)
            self.emit(context, "generate", "Generated contract-based meta-skill with template.", skill_count=len(skills))
            return meta_skill

        section_counts = Counter(section for skill in skills for section in skill.sections)
        common_sections = profile.common_sections if profile else [name for name, _ in section_counts.most_common(10)]
        required_sections = profile.required_sections if profile else common_sections[:6]
        capability_examples = self._clean_capability_examples([item for skill in skills for item in skill.capabilities[:2]])[:8]
        constraint_examples = [item for skill in skills for item in skill.constraints[:2]][:8]
        if profile:
            capability_examples = self._clean_capability_examples(profile.common_capabilities) or capability_examples
            constraint_examples = profile.common_constraints or constraint_examples
        requirement_examples = [record.request for record in requirements[:5]]
        template_note = (
            "This skill family is highly templated. Prefer strict structural consistency over creative variation."
            if profile and profile.is_highly_templated
            else "This skill family allows variation, but generated skills must preserve core capabilities and constraints."
        )

        meta_skill = "\n".join(
            [
                "# Skill Generator Meta-Skill",
                "",
                "Use this meta-skill when a user asks to create a new `SKILL.md` that follows the patterns in the provided skill family.",
                "",
                "## Objectives",
                "",
                "- Convert a natural-language user requirement into a complete skill file.",
                "- Preserve trigger conditions, workflow steps, safety constraints, and resource references.",
                "- Keep all generated text UTF-8 compatible, especially when the requirement or skill content is Chinese.",
                f"- {template_note}",
                "",
                "## Learned Structure",
                "",
                self._bullets(common_sections, fallback=["Overview", "Use When", "Workflow", "Constraints", "Resources"]),
                "",
                "## Required Sections",
                "",
                self._bullets(required_sections, fallback=["Use When", "Workflow", "Constraints", "Verification"]),
                "",
                "## Capability Patterns",
                "",
                self._bullets(capability_examples, fallback=["Identify the user's target task.", "Describe the exact workflow the agent should follow."]),
                "",
                "## Constraint Patterns",
                "",
                self._bullets(constraint_examples, fallback=["Avoid unsafe filesystem operations.", "Read and write files as UTF-8."]),
                "",
                "## Sample-Derived Structural Assets",
                "",
                "Fit strong conventions more tightly; keep weak or absent conventions neutral.",
                "",
                "### Strong Structural Conventions",
                "",
                self._bullets(
                    profile.strong_structural_asset_rules if profile else [],
                    fallback=["No strong structural conventions detected."],
                ),
                "",
                "### Observed Structural Conventions",
                "",
                self._bullets(
                    profile.structural_asset_rules if profile else [],
                    fallback=[
                        "No recurring structural asset rules detected. Do not add extra format conventions unless the user asks.",
                    ],
                ),
                "",
                "## Companion Asset Rules",
                "",
                "### Strong Companion Conventions",
                "",
                self._bullets(
                    profile.strong_companion_asset_rules if profile else [],
                    fallback=["No strong companion asset conventions detected."],
                ),
                "",
                "### Observed Companion Conventions",
                "",
                self._bullets(
                    profile.companion_asset_rules if profile else [],
                    fallback=["No recurring companion asset rules detected."],
                ),
                "",
                "## Asset Prevalence",
                "",
                self._prevalence_table(profile.asset_prevalence if profile else {}),
                "",
                "## Observed Metadata Keys",
                "",
                self._bullets(profile.metadata_keys if profile else [], fallback=["No common metadata keys detected."]),
                "",
                "## Observed Companion File Types",
                "",
                self._bullets(profile.companion_file_types if profile else [], fallback=["No companion file types detected."]),
                "",
                "## Representative Structural Snippets",
                "",
                self._blocks(
                    (profile.table_templates + profile.fewshot_templates) if profile else [],
                    fallback="No recurring structural snippets detected.",
                ),
                "",
                "## Synthetic Few-Shot Guides",
                "",
                self._blocks(
                    profile.synthetic_fewshot_guides if profile else [],
                    fallback="No synthetic convention few-shot guides needed.",
                ),
                "",
                "## Companion File Reading Policy",
                "",
                self._bullets(
                    profile.companion_relevance_rules if profile else [],
                    fallback=["Read companion files only when they are relevant to the skill operation."],
                ),
                "",
                "## Example User Requirements",
                "",
                self._bullets(requirement_examples, fallback=["请帮我生成一个用于特定任务的 skill。"]),
                "",
                "## Generation Workflow",
                "",
                "1. Restate the user's target skill category in one sentence.",
                "2. Define when the skill must be used and when it should not be used.",
                "3. Produce a concise workflow with ordered steps and verification points.",
                "4. Include constraints for safety, encoding, context loading, and resource usage.",
                "5. Mention required files, scripts, templates, or assets only when they are necessary.",
                "6. Return only the final `SKILL.md` content.",
                "",
                "## Output Contract",
                "",
                "The generated skill should include these sections: title, use conditions, inputs, workflow, constraints, resources, and verification.",
                "",
                "## Quality Bar",
                "",
                "- The generated skill must be useful from the user's request alone.",
                "- The generated skill must not simply restate the request; it must provide operational guidance.",
                "- If the family profile is highly templated, do not drift from the learned section layout.",
                "- Stay neutral: do not introduce tables, metadata, examples, scripts, or other structures unless they are present in the sampled family or required by the user.",
                "- If an asset is a strong family convention, fit its schema, placement, and role more tightly while avoiding sample-specific content.",
                "- Use synthetic few-shot guides only to demonstrate conventions; never copy training sample values into generated examples.",
                "- If companion scripts or files are present in the sampled family, describe their generation rules and expected interfaces at a high level without overfitting to sample-specific functionality.",
            ]
        )
        self.emit(context, "generate", "Generated meta-skill with template.", skill_count=len(skills))
        return meta_skill

    def _generate_from_contract(
        self,
        contract: GenerationContract,
        requirements: list[RequirementRecord],
        profile: SkillFamilyProfile,
    ) -> str:
        template_note = (
            "This family is highly templated; follow required sections closely and keep optional sections conditional."
            if profile.is_highly_templated
            else "This family has multiple variants; route by the user requirement instead of forcing one sample layout."
        )
        requirement_examples = [self._sanitize_line(record.request) for record in requirements[:3]]
        return "\n".join(
            [
                "# Skill Generator Meta-Skill",
                "",
                "Use this meta-skill to generate a new `SKILL.md` from a natural-language requirement using the contract below.",
                "",
                "## Generation Contract",
                "",
                f"- {template_note}",
                "- Output only the final `SKILL.md` content.",
                "- Keep all generated text UTF-8 compatible and preserve Chinese text directly.",
                "",
                "## Frontmatter Contract",
                "",
                self._bullets(
                    self._frontmatter_contract_lines(contract),
                    fallback=["Use frontmatter only when it helps triggering or interface declaration."],
                ),
                "",
                "## Section Contract",
                "",
                self._bullets(
                    [f"Required: {section}" for section in contract.required_sections]
                    + [f"Optional when relevant: {section}" for section in contract.optional_sections],
                    fallback=["Include use conditions, inputs, workflow, constraints, resources, and verification."],
                ),
                "",
                "## Trigger Contract",
                "",
                self._bullets(contract.trigger_policy, fallback=["State when to use the generated skill and when not to use it."]),
                "",
                "## Workflow Contract",
                "",
                self._numbered(contract.workflow_policy),
                "",
                "## Examples And Blocks",
                "",
                self._bullets(
                    contract.example_block_kinds,
                    fallback=["Add examples only when they clarify interface shape; use synthetic placeholder values."],
                ),
                "",
                "## Companion Resources",
                "",
                self._bullets(
                    contract.companion_contracts,
                    fallback=["Mention helper scripts, references, or assets only when required by the generated skill."],
                ),
                "",
                "## Constraints",
                "",
                self._bullets(contract.constraints, fallback=["Avoid unsafe filesystem operations.", "Read and write files as UTF-8."]),
                "",
                "## Context Budget Rules",
                "",
                self._bullets(contract.context_budget_rules, fallback=["Prefer compact schema guidance over raw sample text."]),
                "",
                "## Anti-Patterns",
                "",
                self._bullets(contract.anti_patterns, fallback=["Do not copy sample-specific values into generated skills."]),
                "",
                "## Example User Requirements",
                "",
                self._bullets(requirement_examples, fallback=["请帮我生成一个用于特定任务的 skill。"]),
                "",
                "## Generation Workflow",
                "",
                "1. Classify the user's requested capability and choose only the relevant contract parts.",
                "2. Define trigger conditions and boundaries before writing implementation steps.",
                "3. Fill frontmatter and parameter schema from the user request; use placeholders for unknown values.",
                "4. Write concise operational steps, required resources, constraints, and verification.",
                "5. Remove diagnostic statistics, raw snippets, local paths, and training-specific values.",
            ]
        )

    def _frontmatter_contract_lines(self, contract: GenerationContract) -> list[str]:
        lines: list[str] = []
        if contract.frontmatter_keys:
            lines.append(f"Allowed keys: {', '.join(contract.frontmatter_keys)}.")
        lines.extend(contract.parameter_schema)
        return lines

    def _numbered(self, items: list[str]) -> str:
        values = items or ["Clarify the task.", "Generate the skill.", "Verify the output."]
        return "\n".join(f"{index}. {item}" for index, item in enumerate(values, start=1))

    def _sanitize_line(self, text: str) -> str:
        cleaned = re.sub(r"[a-zA-Z]:\\[^\s`\"']+", "<local_path>", text.strip())
        cleaned = re.sub(r"https?://[^\s`\"']+", "<url>", cleaned)
        return cleaned[:240]

    def _bullets(self, items: list[str], fallback: list[str]) -> str:
        values = items or fallback
        return "\n".join(f"- {item}" for item in values)

    def _blocks(self, items: list[str], fallback: str) -> str:
        if not items:
            return fallback
        return "\n\n".join(items)

    def _prevalence_table(self, values: dict[str, float]) -> str:
        if not values:
            return "No asset prevalence data."
        lines = [
            "| Asset | Prevalence | Fit Strength |",
            "| --- | ---: | --- |",
        ]
        for key, value in values.items():
            if value >= 0.8:
                strength = "strong"
            elif value >= 0.6:
                strength = "observed"
            else:
                strength = "neutral"
            lines.append(f"| {key} | {value:.2f} | {strength} |")
        return "\n".join(lines)

    def _clean_capability_examples(self, items: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in items:
            text = item.strip()
            lowered = text.lower()
            if not text:
                continue
            if text.startswith("#") or text.startswith("|"):
                continue
            if lowered.startswith(("python ", "curl ", "bash ", "pip ", "description:", "name:", "type:", "required:", "default:")):
                continue
            if "\\" in text or re.search(r"[a-zA-Z]:\\", text):
                continue
            if text not in cleaned:
                cleaned.append(text)
        return cleaned

    def _generate_with_llm(
        self,
        skills: list[SkillRecord],
        requirements: list[RequirementRecord],
        context: RunContext | None,
        profile: SkillFamilyProfile | None,
    ) -> str:
        system = "You write concise meta-skills for generating SKILL.md files. Return Markdown only."
        contract = profile.generation_contract if profile else GenerationContract()
        requirement_text = "\n".join(f"- {self._sanitize_line(record.request)}" for record in requirements[:4])
        contract_text = self._contract_text(contract)
        fallback_summary = "\n\n".join(skill.summary[:600] for skill in skills[:3]) if contract == GenerationContract() else ""
        prompt = "\n".join(
            [
                "基于契约生成一个简洁 meta-skill，用来指导生成同类 SKILL.md。",
                "不要输出诊断统计、prevalence 表、原始样本片段、本地路径或训练样本真实值。",
                "必须包含：触发边界、frontmatter/参数 schema、章节规则、工作流、资源规则、UTF-8/中文约束、验证清单。",
                "只输出 Markdown。",
                "",
                "Generation contract:",
                contract_text or "none",
                "",
                "Requirement examples:",
                requirement_text,
                "",
                "Fallback skill summaries, only if the contract is empty:",
                fallback_summary or "none",
            ]
        )
        raw = self.llm.complete(system, prompt) if self.llm else ""
        if not raw:
            self.emit(context, "llm_fallback", "Meta-skill LLM generation failed or returned empty; using template.")
            return ""
        if context is not None:
            context.budget.record_text(system, prompt, raw, llm_calls=1)
        return raw if raw.startswith("#") else ""

    def _contract_text(self, contract: GenerationContract) -> str:
        if contract == GenerationContract():
            return ""
        sections = [
            ("frontmatter_keys", contract.frontmatter_keys),
            ("required_sections", contract.required_sections),
            ("optional_sections", contract.optional_sections),
            ("parameter_schema", contract.parameter_schema),
            ("example_blocks", contract.example_block_kinds),
            ("companion_contracts", contract.companion_contracts),
            ("trigger_policy", contract.trigger_policy),
            ("workflow_policy", contract.workflow_policy),
            ("constraints", contract.constraints),
            ("anti_patterns", contract.anti_patterns),
            ("context_budget_rules", contract.context_budget_rules),
        ]
        lines: list[str] = []
        for name, values in sections:
            if values:
                lines.append(f"{name}:")
                lines.extend(f"- {value}" for value in values[:8])
        return "\n".join(lines)
