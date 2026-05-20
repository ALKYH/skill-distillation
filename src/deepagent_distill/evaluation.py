from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .core import DistillAgent, RunContext
from .models import EvaluationRecord, GeneratedSkillRecord, LossBreakdown, RequirementRecord, SkillFamilyProfile, SkillRecord


DEFAULT_WEIGHTS = {
    "structure": 1.0,
    "semantic": 1.5,
    "trigger": 1.0,
    "workflow": 1.0,
    "constraints": 1.0,
    "resource": 0.8,
    "style": 0.5,
    "efficiency": 0.4,
}


@dataclass(frozen=True)
class EvaluationConfig:
    token_budget: int = 4000
    call_budget: int = 8
    weights: dict[str, float] | None = None


class SkillEvaluator(DistillAgent):
    """Hybrid rule evaluator for candidate skills."""

    name = "SkillEvaluator"

    def __init__(self, config: EvaluationConfig | None = None) -> None:
        self.config = config or EvaluationConfig()
        self.weights = self.config.weights or DEFAULT_WEIGHTS

    def evaluate(
        self,
        gold: SkillRecord,
        requirement: RequirementRecord,
        candidate: GeneratedSkillRecord,
        llm_calls: int = 0,
        context: RunContext | None = None,
        profile: SkillFamilyProfile | None = None,
    ) -> EvaluationRecord:
        structure = self._structure_loss(candidate.content, profile)
        semantic = 1.0 - self._jaccard(self._terms(gold.summary), self._terms(candidate.content))
        trigger = 1.0 - self._jaccard(self._terms(requirement.request), self._terms(candidate.content))
        workflow = self._workflow_loss(gold.content, candidate.content)
        constraints = self._constraint_loss(gold, candidate.content, profile)
        resource = self._resource_loss(gold, candidate.content, profile)
        style = self._style_loss(gold.content, candidate.content)
        structure = max(structure, self._structural_asset_loss(gold, candidate.content, profile))
        efficiency = self._efficiency_loss(candidate.content, llm_calls)
        total = self._weighted_total(
            {
                "structure": structure,
                "semantic": semantic,
                "trigger": trigger,
                "workflow": workflow,
                "constraints": constraints,
                "resource": resource,
                "style": style,
                "efficiency": efficiency,
            }
        )

        losses = LossBreakdown(
            total=total,
            structure=structure,
            semantic=semantic,
            trigger=trigger,
            workflow=workflow,
            constraints=constraints,
            resource=resource,
            style=style,
            efficiency=efficiency,
        )
        record = EvaluationRecord(
            skill_id=gold.skill_id,
            requirement_id=requirement.requirement_id,
            losses=losses,
            findings=self._findings(losses) + self._asset_findings(gold, candidate.content, profile),
        )
        self.emit(context, "evaluate", f"Evaluated candidate with total loss {total:.3f}.", skill_id=gold.skill_id)
        return record

    def _structure_loss(self, content: str, profile: SkillFamilyProfile | None = None) -> float:
        required = ("#", "Use", "Inputs", "Workflow", "Constraints", "Resources", "Verification")
        required_terms = list(required)
        if profile and profile.required_sections:
            required_terms.extend(profile.required_sections)
        present = sum(1 for item in required_terms if item.lower() in content.lower())
        return 1.0 - present / len(required_terms)

    def _workflow_loss(self, gold: str, candidate: str) -> float:
        gold_steps = len(re.findall(r"(?m)^\s*(?:\d+\.|-)\s+", gold))
        candidate_steps = len(re.findall(r"(?m)^\s*(?:\d+\.|-)\s+", candidate))
        if gold_steps == 0:
            return 0.0 if candidate_steps > 0 else 0.5
        ratio = min(candidate_steps, gold_steps) / max(candidate_steps, gold_steps)
        return 1.0 - ratio

    def _constraint_loss(self, gold: SkillRecord, candidate: str, profile: SkillFamilyProfile | None = None) -> float:
        required_terms = ["utf-8", "constraint", "must", "never", "必须", "不要", "约束"]
        gold_terms = [term for term in required_terms if term in gold.content.lower()]
        if profile:
            gold_terms.extend(term.lower() for term in profile.common_constraints[:4])
        if not gold_terms:
            gold_terms = ["utf-8"]
        present = sum(1 for term in gold_terms if term in candidate.lower())
        return 1.0 - present / len(gold_terms)

    def _resource_loss(self, gold: SkillRecord, candidate: str, profile: SkillFamilyProfile | None = None) -> float:
        resources = gold.resources or (profile.common_resources if profile else [])
        if not resources:
            return 0.0 if "Resources" in candidate else 0.5
        present = sum(1 for resource in resources if resource in candidate)
        return 1.0 - present / len(resources)

    def _style_loss(self, gold: str, candidate: str) -> float:
        gold_heading_count = max(1, gold.count("\n#"))
        candidate_heading_count = max(1, candidate.count("\n#"))
        heading_delta = abs(math.log(candidate_heading_count / gold_heading_count))
        gold_line = self._average_line_length(gold)
        candidate_line = self._average_line_length(candidate)
        line_delta = abs(gold_line - candidate_line) / max(gold_line, candidate_line, 1)
        return min(1.0, 0.5 * heading_delta + 0.5 * line_delta)

    def _structural_asset_loss(
        self,
        gold: SkillRecord,
        candidate: str,
        profile: SkillFamilyProfile | None,
    ) -> float:
        multiplier = 1.0
        if profile and any(value >= 0.8 for value in profile.asset_prevalence.values()):
            multiplier = 1.25
        required = 0
        missing = 0
        if gold.metadata_block:
            required += 1
            missing += 0 if "---" in candidate[:500] else 1
        if gold.table_blocks:
            required += 1
            missing += 0 if "|" in candidate and re.search(r"(?m)^\|[-:\s|]+\|", candidate) else 1
        if gold.code_blocks:
            required += 1
            missing += 0 if "```" in candidate else 1
        if gold.fewshot_blocks:
            required += 1
            lowered = candidate.lower()
            missing += 0 if any(term in lowered for term in ("example", "示例", "input", "output", "输入", "输出")) else 1
        if required == 0:
            return 0.0
        return min(1.0, (missing / required) * multiplier)

    def _efficiency_loss(self, content: str, llm_calls: int) -> float:
        approx_tokens = max(1, len(content) // 4)
        token_part = min(1.0, approx_tokens / self.config.token_budget)
        call_part = min(1.0, llm_calls / self.config.call_budget)
        return 0.5 * token_part + 0.5 * call_part

    def _weighted_total(self, values: dict[str, float]) -> float:
        total_weight = sum(self.weights.values())
        return sum(values[name] * self.weights[name] for name in values) / total_weight

    def _terms(self, text: str) -> set[str]:
        ascii_terms = set(re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", text.lower()))
        cjk_terms = set(re.findall(r"[\u4e00-\u9fff]{2,}", text))
        return ascii_terms | cjk_terms

    def _jaccard(self, left: set[str], right: set[str]) -> float:
        if not left and not right:
            return 1.0
        if not left or not right:
            return 0.0
        return len(left & right) / len(left | right)

    def _average_line_length(self, content: str) -> float:
        lines = [line for line in content.splitlines() if line.strip()]
        if not lines:
            return 0.0
        return sum(len(line) for line in lines) / len(lines)

    def _findings(self, losses: LossBreakdown) -> list[str]:
        findings: list[str] = []
        for name in ("structure", "semantic", "trigger", "workflow", "constraints", "resource", "style", "efficiency"):
            value = getattr(losses, name)
            if value >= 0.5:
                findings.append(f"{name} loss is high: {value:.3f}")
        if not findings:
            findings.append("No high-loss dimension detected by rule evaluator.")
        return findings

    def _asset_findings(
        self,
        gold: SkillRecord,
        candidate: str,
        profile: SkillFamilyProfile | None,
    ) -> list[str]:
        findings: list[str] = []
        strength = "strong " if profile and any(value >= 0.8 for value in profile.asset_prevalence.values()) else ""
        if gold.metadata_block and "---" not in candidate[:500]:
            findings.append(f"{strength}sample structural asset missing: metadata/front-matter-like block")
        if gold.table_blocks and not ("|" in candidate and re.search(r"(?m)^\|[-:\s|]+\|", candidate)):
            findings.append(f"{strength}sample structural asset missing: structured block")
        if gold.code_blocks and "```" not in candidate:
            findings.append(f"{strength}sample structural asset missing: fenced block")
        if gold.fewshot_blocks:
            lowered = candidate.lower()
            if not any(term in lowered for term in ("example", "示例", "input", "output", "输入", "输出")):
                findings.append(f"{strength}sample structural asset missing: example-like block")
        if gold.companion_files:
            lowered = candidate.lower()
            if not any(term in lowered for term in ("script", "companion", "asset", "resource", "资源", "脚本", "附带")):
                findings.append("companion asset guidance missing: skill folder contains supporting files")
        return findings
