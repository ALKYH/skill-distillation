from __future__ import annotations

import re
from collections import Counter

from .core import DistillAgent, RunContext
from .models import GenerationContract, SkillFamilyProfile, SkillRecord


class SkillProfiler(DistillAgent):
    """Learn reusable family-level patterns from indexed skills."""

    name = "SkillProfiler"

    def build_profile(self, skills: list[SkillRecord], context: RunContext | None = None) -> SkillFamilyProfile:
        if not skills:
            profile = SkillFamilyProfile()
            self.emit(context, "profile", "No skills available for profiling.")
            return profile

        section_counter = Counter(section for skill in skills for section in skill.sections)
        capability_counter = Counter(item for skill in skills for item in skill.capabilities)
        trigger_counter = Counter(item for skill in skills for item in skill.triggers)
        constraint_counter = Counter(item for skill in skills for item in skill.constraints)
        resource_counter = Counter(item for skill in skills for item in skill.resources)
        metadata_key_counter = Counter(key for skill in skills for key in self._metadata_keys(skill.metadata_block))
        top_metadata_key_counter = Counter(key for skill in skills for key in self._top_metadata_keys(skill.metadata_block))
        language_counter = Counter(language for skill in skills for language in self._code_languages(skill.code_blocks))
        companion_type_counter = Counter(file_type for skill in skills for file_type in skill.companion_file_types)
        threshold = max(1, round(len(skills) * 0.6))
        strong_threshold = max(1, round(len(skills) * 0.8))
        common_sections = [section for section, _ in section_counter.most_common(12)]
        required_sections = [section for section, count in section_counter.items() if count >= threshold]
        workflow_counts = [self._workflow_count(skill.content) for skill in skills]
        template_score = self._template_score(skills, required_sections, workflow_counts)
        profile = SkillFamilyProfile(
            common_sections=common_sections,
            required_sections=required_sections,
            common_capabilities=[item for item, _ in capability_counter.most_common(12)],
            common_triggers=[item for item, _ in trigger_counter.most_common(12)],
            common_constraints=[item for item, _ in constraint_counter.most_common(12)],
            common_resources=[item for item, _ in resource_counter.most_common(20)],
            metadata_keys=[item for item, _ in metadata_key_counter.most_common(20)],
            table_templates=self._representative_blocks([block for skill in skills for block in skill.table_blocks], 3),
            code_block_languages=[item for item, _ in language_counter.most_common(12)],
            fewshot_templates=self._representative_blocks([block for skill in skills for block in skill.fewshot_blocks], 4),
            structural_asset_rules=self._structural_asset_rules(skills, threshold, strong=False),
            strong_structural_asset_rules=self._structural_asset_rules(skills, strong_threshold, strong=True),
            asset_prevalence=self._asset_prevalence(skills),
            companion_asset_rules=self._companion_asset_rules(skills, threshold, strong=False),
            strong_companion_asset_rules=self._companion_asset_rules(skills, strong_threshold, strong=True),
            companion_file_types=[item for item, _ in companion_type_counter.most_common(20)],
            synthetic_fewshot_guides=self._synthetic_fewshot_guides(skills),
            companion_relevance_rules=self._companion_relevance_rules(skills, strong_threshold),
            workflow_step_range=(min(workflow_counts), max(workflow_counts)) if workflow_counts else (0, 0),
            is_highly_templated=template_score >= 0.78,
            template_score=template_score,
            generation_contract=self._generation_contract(
                skills,
                required_sections,
                metadata_key_counter,
                top_metadata_key_counter,
                language_counter,
                companion_type_counter,
                threshold,
                strong_threshold,
            ),
        )
        self.emit(
            context,
            "profile",
            "Built skill family profile.",
            template_score=template_score,
            is_highly_templated=profile.is_highly_templated,
        )
        return profile

    def _generation_contract(
        self,
        skills: list[SkillRecord],
        required_sections: list[str],
        metadata_key_counter: Counter[str],
        top_metadata_key_counter: Counter[str],
        language_counter: Counter[str],
        companion_type_counter: Counter[str],
        threshold: int,
        strong_threshold: int,
    ) -> GenerationContract:
        section_counter = Counter(section for skill in skills for section in skill.sections)
        common_sections = [section for section, _ in section_counter.most_common(12)]
        frontmatter_keys = [
            key
            for key, count in top_metadata_key_counter.most_common(12)
            if count >= threshold and self._clean_metadata_key(key)
        ]
        frontmatter_keys = self._stable_unique(self._clean_metadata_key(key) for key in frontmatter_keys)
        contract_required_sections = [section for section, count in section_counter.items() if count >= strong_threshold]
        contract_optional_sections = [
            section
            for section in common_sections
            if section not in contract_required_sections and section_counter[section] >= threshold
        ]
        parameter_schema = self._parameter_schema(metadata_key_counter)
        example_block_kinds = self._example_block_kinds(skills, language_counter, threshold)
        companion_contracts = self._companion_contracts(skills, companion_type_counter, threshold)
        return GenerationContract(
            frontmatter_keys=frontmatter_keys,
            required_sections=contract_required_sections[:10],
            optional_sections=contract_optional_sections[:8],
            parameter_schema=parameter_schema,
            example_block_kinds=example_block_kinds,
            companion_contracts=companion_contracts,
            trigger_policy=[
                "Write explicit use-when triggers from the user's task intent.",
                "Include do-not-use boundaries when the requested capability is adjacent but different.",
                "Avoid copying sample-specific names, paths, IDs, or literal trigger phrasing.",
            ],
            workflow_policy=self._workflow_policy(skills),
            constraints=[
                "Read and write text as UTF-8; preserve Chinese directly without escaping or mojibake.",
                "Avoid destructive filesystem operations unless the generated skill explicitly requires them and the user confirms.",
                "Mention only resources that the generated skill actually needs.",
            ],
            anti_patterns=[
                "Do not paste raw training snippets, broken YAML fragments, local absolute paths, API result IDs, or sample-specific defaults.",
                "Do not merge incompatible subfamilies into one rigid section layout; keep optional sections conditional.",
                "Do not include prevalence tables or diagnostic statistics in the generated SKILL.md.",
            ],
            context_budget_rules=[
                "Prefer schema names, section names, and contracts over raw sample text.",
                "Use at most one short synthetic example per required block type.",
                "Read companion files deeply only when SKILL.md references them or they define a required execution interface.",
            ],
        )

    def _clean_metadata_key(self, key: str) -> str:
        clean = key.strip().lstrip("-").strip()
        if not clean or " " in clean:
            return ""
        return clean

    def _stable_unique(self, values) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for value in values:
            if value and value not in seen:
                seen.add(value)
                result.append(value)
        return result

    def _parameter_schema(self, metadata_key_counter: Counter[str]) -> list[str]:
        keys = {self._clean_metadata_key(key) for key in metadata_key_counter}
        schema: list[str] = []
        if "input_params" in keys:
            schema.append("Use `input_params` entries with `name`, `type`, `required`, optional `default`, and `description`.")
        if "output_params" in keys:
            schema.append("Use `output_params` entries with `name`, `type`, and `description`.")
        if not schema and {"name", "description"} & keys:
            schema.append("Use concise YAML frontmatter keys only when they are needed for triggering or interface description.")
        return schema

    def _example_block_kinds(
        self,
        skills: list[SkillRecord],
        language_counter: Counter[str],
        threshold: int,
    ) -> list[str]:
        kinds: list[str] = []
        if sum(1 for skill in skills if skill.table_blocks) >= threshold:
            kinds.append("parameter or result tables are allowed when they clarify interface shape")
        if sum(1 for skill in skills if skill.code_blocks) >= threshold:
            languages = ", ".join(language for language, _ in language_counter.most_common(4)) or "plain text"
            kinds.append(f"fenced examples should use observed languages only when relevant: {languages}")
        if sum(1 for skill in skills if skill.fewshot_blocks) >= threshold:
            kinds.append("examples must use synthetic placeholders or tiny invented values, never training sample data")
        return kinds

    def _companion_contracts(
        self,
        skills: list[SkillRecord],
        companion_type_counter: Counter[str],
        threshold: int,
    ) -> list[str]:
        contracts: list[str] = []
        script_count = sum(1 for skill in skills if any(file.startswith("scripts/") for file in skill.companion_files))
        if script_count >= threshold:
            contracts.append("If a helper script is required, describe `scripts/<entrypoint>.py`, its CLI inputs, outputs, side effects, and validation signal.")
        if sum(1 for skill in skills if any(file.startswith("assets/") for file in skill.companion_files)) >= threshold:
            contracts.append("Assets should be mentioned by role and placement only; do not load binary assets into context.")
        file_types = ", ".join(file_type for file_type, _ in companion_type_counter.most_common(6))
        if file_types:
            contracts.append(f"Observed companion file types: {file_types}; include them only when required by the generated skill.")
        return contracts

    def _workflow_policy(self, skills: list[SkillRecord]) -> list[str]:
        if any("scripts/" in "\n".join(skill.companion_files) for skill in skills):
            return [
                "Clarify inputs and outputs.",
                "Use or define the helper script contract.",
                "Run or describe the command invocation.",
                "Verify output artifacts and report where they are saved.",
            ]
        return [
            "Clarify the target capability.",
            "Extract inputs, outputs, constraints, and resource needs.",
            "Write operational steps with verification points.",
        ]

    def _workflow_count(self, content: str) -> int:
        return len(re.findall(r"(?m)^\s*(?:\d+\.|-)\s+", content))

    def _template_score(
        self,
        skills: list[SkillRecord],
        required_sections: list[str],
        workflow_counts: list[int],
    ) -> float:
        if not skills:
            return 0.0
        section_sets = [set(skill.sections) for skill in skills]
        union = set().union(*section_sets) if section_sets else set()
        section_overlap = len(required_sections) / max(1, len(union))
        if workflow_counts:
            workflow_span = max(workflow_counts) - min(workflow_counts)
            workflow_stability = 1.0 / (1.0 + workflow_span)
        else:
            workflow_stability = 0.0
        length_values = [len(skill.content) for skill in skills]
        avg_length = sum(length_values) / len(length_values)
        length_variance = sum(abs(value - avg_length) for value in length_values) / max(1, len(length_values))
        length_stability = 1.0 - min(1.0, length_variance / max(avg_length, 1))
        return round(0.5 * section_overlap + 0.25 * workflow_stability + 0.25 * length_stability, 4)

    def _metadata_keys(self, metadata_block: str) -> list[str]:
        keys: list[str] = []
        for line in metadata_block.splitlines():
            if ":" in line and not line.strip().startswith("---"):
                keys.append(line.split(":", 1)[0].strip())
        return keys

    def _top_metadata_keys(self, metadata_block: str) -> list[str]:
        keys: list[str] = []
        for line in metadata_block.splitlines():
            if line.startswith((" ", "\t", "-")) or ":" not in line or line.strip().startswith("---"):
                continue
            keys.append(line.split(":", 1)[0].strip())
        return keys

    def _code_languages(self, code_blocks: list[str]) -> list[str]:
        languages: list[str] = []
        for block in code_blocks:
            first_line = block.splitlines()[0] if block.splitlines() else ""
            if first_line.startswith("```"):
                language = first_line.strip("`").strip()
                if language:
                    languages.append(language)
        return languages

    def _representative_blocks(self, blocks: list[str], limit: int) -> list[str]:
        seen: set[str] = set()
        selected: list[str] = []
        for block in blocks:
            key = block[:120]
            if key in seen:
                continue
            seen.add(key)
            selected.append(block[:2000])
            if len(selected) >= limit:
                break
        return selected

    def _structural_asset_rules(self, skills: list[SkillRecord], threshold: int, strong: bool) -> list[str]:
        rules: list[str] = []
        prefix = "Strong family convention:" if strong else "Observed family convention:"
        feature_names = {
            "metadata_block_count": "metadata/front-matter-like blocks should be represented by schema-level guidance without inventing values.",
            "table_count": "recurring structured blocks should be represented by their schema and role at a high level.",
            "code_block_count": "fenced code/config blocks inside the skill should preserve role and shape without copying irrelevant internals.",
            "fewshot_count": "example-like blocks should preserve the example pattern at a high level without overfitting exact sample content.",
        }
        for feature, label in feature_names.items():
            count = sum(1 for skill in skills if skill.format_features.get(feature, 0) > 0)
            if count >= threshold:
                rules.append(f"{prefix} {label}")
        if sum(skill.format_features.get("list_item_count", 0) for skill in skills) / max(1, len(skills)) >= 4:
            rules.append(f"{prefix} list-oriented instruction granularity should be preserved when the family relies on dense lists.")
        return rules

    def _companion_asset_rules(self, skills: list[SkillRecord], threshold: int, strong: bool) -> list[str]:
        rules: list[str] = []
        prefix = "Strong family convention:" if strong else "Observed family convention:"
        with_companions = [skill for skill in skills if skill.companion_files]
        if len(with_companions) >= threshold:
            rules.append(f"{prefix} companion file categories should be mentioned with their support role.")
            rules.append(f"{prefix} scripts or executable helpers should be described by generation rules, interfaces, and placement; avoid hard-coding sample-specific business logic.")
        script_count = sum(1 for skill in skills if any(file.startswith("scripts/") or "/scripts/" in file for file in skill.companion_files))
        if script_count >= threshold:
            rules.append(f"{prefix} scripts should be described by scope, inputs, outputs, and validation role instead of original script function.")
        return rules

    def _asset_prevalence(self, skills: list[SkillRecord]) -> dict[str, float]:
        total = max(1, len(skills))
        return {
            "metadata_like_blocks": round(sum(1 for skill in skills if skill.metadata_block) / total, 4),
            "structured_blocks": round(sum(1 for skill in skills if skill.table_blocks) / total, 4),
            "fenced_blocks": round(sum(1 for skill in skills if skill.code_blocks) / total, 4),
            "example_like_blocks": round(sum(1 for skill in skills if skill.fewshot_blocks) / total, 4),
            "companion_files": round(sum(1 for skill in skills if skill.companion_files) / total, 4),
            "scripts": round(
                sum(1 for skill in skills if any(file.startswith("scripts/") or "/scripts/" in file for file in skill.companion_files)) / total,
                4,
            ),
        }

    def _synthetic_fewshot_guides(self, skills: list[SkillRecord]) -> list[str]:
        prevalence = self._asset_prevalence(skills)
        guides: list[str] = []
        if prevalence.get("metadata_like_blocks", 0.0) >= 0.8:
            guides.append(
                "\n".join(
                    [
                        "Convention example: metadata schema",
                        "Input requirement: create a skill for <TASK_FAMILY> with declared metadata.",
                        "Output pattern:",
                        "---",
                        "name: <skill_name>",
                        "description: <capability_summary>",
                        "version: <semantic_or_project_version>",
                        "---",
                        "Do not copy metadata values from training samples; use placeholders or user-provided values.",
                    ]
                )
            )
        if prevalence.get("structured_blocks", 0.0) >= 0.8:
            guides.append(
                "\n".join(
                    [
                        "Convention example: structured block schema",
                        "| Field | Purpose | Generation Rule |",
                        "| --- | --- | --- |",
                        "| <field_name> | <why_it_exists> | <how_to_fill_without_copying_sample_data> |",
                    ]
                )
            )
        if prevalence.get("example_like_blocks", 0.0) >= 0.8:
            guides.append(
                "\n".join(
                    [
                        "Convention example: synthetic input/output guide",
                        "Input: <synthetic_user_need_or_placeholder_payload>",
                        "Expected output: <synthetic_result_shape>",
                        "Rule: demonstrate structure only; never reuse training sample values.",
                    ]
                )
            )
        if prevalence.get("scripts", 0.0) >= 0.8:
            guides.append(
                "\n".join(
                    [
                        "Convention example: companion script contract",
                        "Path: scripts/<helper_name>.py",
                        "Inputs: <validated_input_schema>",
                        "Outputs: <result_schema_or_artifact>",
                        "Validation: <how_the_skill_checks_success>",
                        "Scope: describe helper boundaries, not sample-specific business logic.",
                    ]
                )
            )
        return guides[:4]

    def _companion_relevance_rules(self, skills: list[SkillRecord], strong_threshold: int) -> list[str]:
        rules: list[str] = [
            "Read companion files deeply only when SKILL.md explicitly references them or when they define required execution interfaces.",
            "For unreferenced companion files, record path, type, and likely role only; avoid loading full content into training context.",
        ]
        referenced_count = 0
        for skill in skills:
            referenced = set(skill.resources)
            if any(file in skill.content for file in skill.companion_files) or referenced:
                referenced_count += 1
        if referenced_count >= strong_threshold:
            rules.append("Strong convention: referenced companion files should be summarized by interface, schema, side effects, and validation role.")
        return rules
