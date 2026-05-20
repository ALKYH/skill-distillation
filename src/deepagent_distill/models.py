from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SkillRecord:
    skill_id: str
    path: str
    title: str
    description: str
    content: str
    content_hash: str
    sections: list[str] = field(default_factory=list)
    capabilities: list[str] = field(default_factory=list)
    triggers: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    resources: list[str] = field(default_factory=list)
    metadata_block: str = ""
    table_blocks: list[str] = field(default_factory=list)
    code_blocks: list[str] = field(default_factory=list)
    fewshot_blocks: list[str] = field(default_factory=list)
    companion_files: list[str] = field(default_factory=list)
    companion_file_types: list[str] = field(default_factory=list)
    format_features: dict[str, int] = field(default_factory=dict)
    summary: str = ""


@dataclass(frozen=True)
class GenerationContract:
    """Compact generation policy derived from samples.

    This is intentionally smaller and more actionable than the diagnostic
    family profile so it can be sent to LLM prompts cheaply.
    """

    frontmatter_keys: list[str] = field(default_factory=list)
    required_sections: list[str] = field(default_factory=list)
    optional_sections: list[str] = field(default_factory=list)
    parameter_schema: list[str] = field(default_factory=list)
    example_block_kinds: list[str] = field(default_factory=list)
    companion_contracts: list[str] = field(default_factory=list)
    trigger_policy: list[str] = field(default_factory=list)
    workflow_policy: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    anti_patterns: list[str] = field(default_factory=list)
    context_budget_rules: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class SkillFamilyProfile:
    common_sections: list[str] = field(default_factory=list)
    required_sections: list[str] = field(default_factory=list)
    common_capabilities: list[str] = field(default_factory=list)
    common_triggers: list[str] = field(default_factory=list)
    common_constraints: list[str] = field(default_factory=list)
    common_resources: list[str] = field(default_factory=list)
    metadata_keys: list[str] = field(default_factory=list)
    table_templates: list[str] = field(default_factory=list)
    code_block_languages: list[str] = field(default_factory=list)
    fewshot_templates: list[str] = field(default_factory=list)
    structural_asset_rules: list[str] = field(default_factory=list)
    strong_structural_asset_rules: list[str] = field(default_factory=list)
    asset_prevalence: dict[str, float] = field(default_factory=dict)
    companion_asset_rules: list[str] = field(default_factory=list)
    strong_companion_asset_rules: list[str] = field(default_factory=list)
    companion_file_types: list[str] = field(default_factory=list)
    synthetic_fewshot_guides: list[str] = field(default_factory=list)
    companion_relevance_rules: list[str] = field(default_factory=list)
    workflow_step_range: tuple[int, int] = (0, 0)
    is_highly_templated: bool = False
    template_score: float = 0.0
    generation_contract: GenerationContract = field(default_factory=GenerationContract)


@dataclass(frozen=True)
class RequirementRecord:
    skill_id: str
    requirement_id: str
    request: str
    language: str = "zh"


@dataclass(frozen=True)
class GeneratedSkillRecord:
    skill_id: str
    requirement_id: str
    content: str
    generator: str = "template-v1"
    profile_used: bool = False
    source_skill_id: str | None = None


@dataclass(frozen=True)
class LossBreakdown:
    total: float
    structure: float
    semantic: float
    trigger: float
    workflow: float
    constraints: float
    resource: float
    style: float
    efficiency: float


@dataclass(frozen=True)
class EvaluationRecord:
    skill_id: str
    requirement_id: str
    losses: LossBreakdown
    findings: list[str]


@dataclass(frozen=True)
class OptimizationPatch:
    round_index: int
    reason: str
    patch: str
    target: str = "meta_skill"


@dataclass(frozen=True)
class TrainingResult:
    output_dir: str
    meta_skill_path: str
    requirements_path: str
    evaluation_report_path: str
    optimization_trace_path: str
    generated_dir: str
    train_count: int
    heldout_count: int
    average_loss: float
    loss_curve_path: str = ""
    rounds: int = 1
    validation_strategy: str = "heldout"
    completed_items: int = 0


def to_dict(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    return value
