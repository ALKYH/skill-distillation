from __future__ import annotations

from pathlib import Path

from .core import DistillationConfig, DistillAgent, RunContext
from .baselines import BaselineRunner
from .evaluation import SkillEvaluator
from .generation import SkillGenerator
from .indexing import SkillIndexer
from .io import write_json, write_jsonl
from .meta_skill import MetaSkillGenerator
from .models import EvaluationRecord, OptimizationPatch, SkillRecord, TrainingResult
from .profiling import SkillProfiler
from .requirement import RequirementSynthesizer


class Optimizer(DistillAgent):
    """Patch-style optimizer for the meta-skill."""

    name = "Optimizer"

    def propose_patch(
        self,
        evaluations: list[EvaluationRecord],
        round_index: int,
        context: RunContext | None = None,
    ) -> OptimizationPatch:
        averages = self._average_dimensions(evaluations)
        worst = max(averages, key=averages.get)
        reason = f"{worst} loss is the highest average dimension at {averages[worst]:.3f}."
        patch = self._patch_for(worst)
        self.emit(context, "propose_patch", reason, target="meta_skill", patch=patch)
        return OptimizationPatch(round_index=round_index, reason=reason, patch=patch)

    def apply_patch(self, meta_skill: str, patch: OptimizationPatch, context: RunContext | None = None) -> str:
        block = "\n".join(
            [
                "",
                f"## Optimization Patch Round {patch.round_index}",
                "",
                f"- Reason: {patch.reason}",
                f"- Rule: {patch.patch}",
            ]
        )
        self.emit(context, "apply_patch", f"Applied patch for round {patch.round_index}.")
        return meta_skill.rstrip() + "\n" + block + "\n"

    def _average_dimensions(self, evaluations: list[EvaluationRecord]) -> dict[str, float]:
        names = ("structure", "semantic", "trigger", "workflow", "constraints", "resource", "style", "efficiency")
        if not evaluations:
            return {name: 0.0 for name in names}
        return {
            name: sum(getattr(evaluation.losses, name) for evaluation in evaluations) / len(evaluations)
            for name in names
        }

    def _patch_for(self, dimension: str) -> str:
        patches = {
            "structure": "Require generated skills to include title, use conditions, inputs, workflow, constraints, resources, and verification sections.",
            "semantic": "Before writing, extract a capability checklist from the user request and ensure each item appears in the generated skill.",
            "trigger": "Write explicit use-when and do-not-use-when trigger boundaries.",
            "workflow": "Use ordered steps with inspection, action, verification, and fallback guidance.",
            "constraints": "Carry over safety, UTF-8, Chinese handling, and tool-use constraints into the generated skill.",
            "resource": "List only necessary existing resources and avoid inventing unavailable files.",
            "style": "Match the sample family's Markdown density, heading depth, and instruction granularity.",
            "efficiency": "Prefer concise instructions and avoid loading unnecessary context or long references.",
            "format": "Preserve only sample-derived structural assets, and describe companion file generation rules at a high level when supporting files exist.",
        }
        return patches.get(dimension, "Improve the generated skill according to the evaluation findings.")


class DistillationTrainer:
    """Offline MVP trainer for the PRD's multi-agent loop."""

    def __init__(
        self,
        indexer: SkillIndexer | None = None,
        requirement_synthesizer: RequirementSynthesizer | None = None,
        meta_skill_generator: MetaSkillGenerator | None = None,
        skill_generator: SkillGenerator | None = None,
        evaluator: SkillEvaluator | None = None,
        optimizer: Optimizer | None = None,
        profiler: SkillProfiler | None = None,
        baseline_runner: BaselineRunner | None = None,
    ) -> None:
        self.indexer = indexer or SkillIndexer()
        self.requirement_synthesizer = requirement_synthesizer or RequirementSynthesizer()
        self.meta_skill_generator = meta_skill_generator or MetaSkillGenerator()
        self.skill_generator = skill_generator or SkillGenerator()
        self.evaluator = evaluator or SkillEvaluator()
        self.optimizer = optimizer or Optimizer()
        self.profiler = profiler or SkillProfiler()
        self.baseline_runner = baseline_runner or BaselineRunner()

    def train(
        self,
        skills_path: Path,
        output_dir: Path,
        max_samples: int | None = None,
        heldout_ratio: float = 0.34,
        max_iterations: int = 1,
        requirements_per_skill: int = 1,
        config: DistillationConfig | None = None,
    ) -> TrainingResult:
        config = config or DistillationConfig(
            max_samples=max_samples,
            heldout_ratio=heldout_ratio,
            max_iterations=max_iterations,
            requirements_per_skill=requirements_per_skill,
        )
        context = RunContext.create(config)
        context.progress(
            "training started",
            skills_path=str(skills_path),
            output_dir=str(output_dir),
            engine=config.engine,
            max_samples=config.max_samples,
            max_iterations=config.max_iterations,
            requirements_per_skill=config.requirements_per_skill,
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        context.progress("indexing skills")
        skills = self.indexer.index(skills_path, max_samples=config.max_samples, context=context)
        if not skills:
            raise RuntimeError(f"No skill files found under {skills_path}")

        context.progress("building initial profile", skill_count=len(skills))
        initial_profile = self.profiler.build_profile(skills, context=context)
        train_skills, heldout_skills, validation_strategy = self._split(
            skills,
            config.heldout_ratio,
            config.validation_strategy,
            initial_profile.is_highly_templated,
        )
        context.progress(
            "split skills",
            train=len(train_skills),
            heldout=len(heldout_skills),
            validation_strategy=validation_strategy,
        )
        train_profile = self.profiler.build_profile(train_skills, context=context)
        context.progress("synthesizing requirements")
        requirements = self.requirement_synthesizer.synthesize(
            skills,
            per_skill=config.requirements_per_skill,
            context=context,
            profile=train_profile,
        )
        context.progress("generating meta-skill", requirement_count=len(requirements))
        meta_skill = self.meta_skill_generator.generate(
            train_skills,
            requirements,
            context=context,
            profile=train_profile,
        )

        meta_skill_path = output_dir / "meta_skill.md"
        requirements_path = output_dir / "synthetic_requirements.jsonl"
        generated_dir = output_dir / "generated_skills"
        report_path = output_dir / "evaluation_report.json"
        trace_path = output_dir / "optimization_trace.jsonl"
        loss_curve_path = output_dir / "loss_curve.md"

        write_jsonl(requirements_path, requirements)
        meta_skill_path.write_text(meta_skill, encoding="utf-8", newline="\n")

        skill_by_id: dict[str, SkillRecord] = {skill.skill_id: skill for skill in skills}
        latest_evaluations: list[EvaluationRecord] = []
        latest_train_evaluations: list[EvaluationRecord] = []
        latest_validation_evaluations: list[EvaluationRecord] = []
        baseline_evaluations: dict[str, list[EvaluationRecord]] = {
            "direct": [],
            "fixed_template": [],
            "nearest_example": [],
        }
        all_trace_rows: list[dict[str, object]] = []
        generated_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = output_dir / "checkpoint.json"

        previous_loss: float | None = None
        completed_rounds = 0
        completed_items = 0
        for round_index in range(config.max_iterations):
            context.round_index = round_index
            context.progress(
                "round started",
                total_requirements=len(requirements),
                train=len(train_skills),
                heldout=len(heldout_skills),
            )
            latest_evaluations = []
            latest_train_evaluations = []
            latest_validation_evaluations = []

            for requirement_index, requirement in enumerate(requirements, start=1):
                if context.budget.should_stop():
                    context.emit(
                        "DistillationTrainer",
                        "budget_stop",
                        "Budget reached before processing all requirements.",
                        llm_calls=context.budget.llm_calls,
                        estimated_tokens=context.budget.estimated_tokens,
                    )
                    break

                if self._should_report_progress(requirement_index, config.progress_every):
                    context.progress(
                        "generating candidate",
                        item=f"{requirement_index}/{len(requirements)}",
                        skill_id=requirement.skill_id,
                    )
                candidate = self.skill_generator.generate(
                    requirement,
                    meta_skill,
                    context=context,
                    profile=train_profile,
                )
                candidate_path = generated_dir / f"round_{round_index}" / requirement.skill_id / "SKILL.md"
                candidate_path.parent.mkdir(parents=True, exist_ok=True)
                candidate_path.write_text(candidate.content, encoding="utf-8", newline="\n")
                latest_candidate_path = generated_dir / requirement.skill_id / "SKILL.md"
                latest_candidate_path.parent.mkdir(parents=True, exist_ok=True)
                latest_candidate_path.write_text(candidate.content, encoding="utf-8", newline="\n")

                gold = skill_by_id[requirement.skill_id]
                latest_evaluations.append(
                    self.evaluator.evaluate(
                        gold,
                        requirement,
                        candidate,
                        llm_calls=context.budget.llm_calls,
                        context=context,
                        profile=train_profile,
                    )
                )
                if gold.skill_id in {skill.skill_id for skill in heldout_skills}:
                    latest_validation_evaluations.append(latest_evaluations[-1])
                else:
                    latest_train_evaluations.append(latest_evaluations[-1])

                if round_index == 0:
                    if self._should_report_progress(requirement_index, config.progress_every):
                        context.progress(
                            "evaluating baselines",
                            item=f"{requirement_index}/{len(requirements)}",
                            skill_id=requirement.skill_id,
                        )
                    self._evaluate_baselines(
                        baseline_evaluations,
                        requirement,
                        gold,
                        train_skills,
                        train_profile,
                        context,
                    )

                completed_items += 1
                self._write_checkpoint(
                    checkpoint_path,
                    round_index,
                    requirement_index,
                    len(requirements),
                    completed_items,
                    latest_evaluations,
                    context,
                )
                self._write_partial_report(
                    report_path,
                    validation_strategy,
                    train_skills,
                    heldout_skills,
                    train_profile,
                    baseline_evaluations,
                    latest_evaluations,
                    latest_train_evaluations,
                    latest_validation_evaluations,
                    context,
                )

            average_loss = self._average_loss(latest_evaluations)
            train_loss = self._average_loss(latest_train_evaluations)
            validation_loss = self._average_loss(latest_validation_evaluations)
            patch = self.optimizer.propose_patch(latest_train_evaluations or latest_evaluations, round_index + 1, context=context)
            context.progress(
                "round completed",
                average_loss=round(average_loss, 4),
                train_loss=round(train_loss, 4),
                validation_loss=round(validation_loss, 4),
                evaluated=len(latest_evaluations),
            )
            all_trace_rows.append(
                self._trace_row(
                    round_index,
                    average_loss,
                    train_loss,
                    validation_loss,
                    latest_evaluations,
                    patch,
                    context,
                )
            )
            write_jsonl(trace_path, all_trace_rows)
            self._write_loss_curve(loss_curve_path, all_trace_rows)
            completed_rounds = round_index + 1

            if previous_loss is not None and abs(previous_loss - average_loss) < config.stop_loss_delta:
                context.emit("DistillationTrainer", "stop", "Loss delta is below stop threshold.", average_loss=average_loss)
                break
            previous_loss = average_loss

            if round_index < config.max_iterations - 1:
                meta_skill = self.optimizer.apply_patch(meta_skill, patch, context=context)
                meta_skill_path.write_text(meta_skill, encoding="utf-8", newline="\n")

        meta_skill_path.write_text(meta_skill, encoding="utf-8", newline="\n")
        average_loss = self._average_loss(latest_evaluations)
        context.progress(
            "writing reports",
            average_loss=round(average_loss, 4),
            meta_skill_path=str(meta_skill_path),
            report_path=str(report_path),
        )
        write_json(
            report_path,
            {
                "status": "completed",
                "average_loss": average_loss,
                "train_loss": self._average_loss(latest_train_evaluations),
                "validation_loss": self._average_loss(latest_validation_evaluations),
                "completed_items": completed_items,
                "loss_history": self._loss_history(all_trace_rows),
                "validation_strategy": validation_strategy,
                "train_skill_ids": [skill.skill_id for skill in train_skills],
                "heldout_skill_ids": [skill.skill_id for skill in heldout_skills],
                "skill_family_profile": train_profile,
                "baselines": {
                    name: {
                        "average_loss": self._average_loss(records),
                        "evaluations": records,
                    }
                    for name, records in baseline_evaluations.items()
                },
                "budget": {
                    "llm_calls": context.budget.llm_calls,
                    "estimated_tokens": context.budget.estimated_tokens,
                    "max_llm_calls": context.budget.max_llm_calls,
                    "token_budget": context.budget.token_budget,
                },
                "events": context.events,
                "evaluations": latest_evaluations,
            },
        )
        write_jsonl(trace_path, all_trace_rows)
        self._write_loss_curve(loss_curve_path, all_trace_rows)

        return TrainingResult(
            output_dir=str(output_dir),
            meta_skill_path=str(meta_skill_path),
            requirements_path=str(requirements_path),
            evaluation_report_path=str(report_path),
            optimization_trace_path=str(trace_path),
            generated_dir=str(generated_dir),
            loss_curve_path=str(loss_curve_path),
            train_count=len(train_skills),
            heldout_count=len(heldout_skills),
            average_loss=average_loss,
            rounds=completed_rounds,
            validation_strategy=validation_strategy,
            completed_items=completed_items,
        )

    def _write_checkpoint(
        self,
        checkpoint_path: Path,
        round_index: int,
        requirement_index: int,
        total_requirements: int,
        completed_items: int,
        evaluations: list[EvaluationRecord],
        context: RunContext,
    ) -> None:
        write_json(
            checkpoint_path,
            {
                "round": round_index,
                "requirement_index": requirement_index,
                "total_requirements": total_requirements,
                "completed_items": completed_items,
                "average_loss_so_far": self._average_loss(evaluations),
                "budget": {
                    "llm_calls": context.budget.llm_calls,
                    "estimated_tokens": context.budget.estimated_tokens,
                    "max_llm_calls": context.budget.max_llm_calls,
                    "token_budget": context.budget.token_budget,
                },
            },
        )

    def _write_partial_report(
        self,
        report_path: Path,
        validation_strategy: str,
        train_skills: list[SkillRecord],
        heldout_skills: list[SkillRecord],
        train_profile,
        baseline_evaluations: dict[str, list[EvaluationRecord]],
        evaluations: list[EvaluationRecord],
        train_evaluations: list[EvaluationRecord],
        validation_evaluations: list[EvaluationRecord],
        context: RunContext,
    ) -> None:
        write_json(
            report_path,
            {
                "status": "running",
                "average_loss": self._average_loss(evaluations),
                "train_loss": self._average_loss(train_evaluations),
                "validation_loss": self._average_loss(validation_evaluations),
                "loss_history": self._loss_history([]),
                "current_loss_snapshot": {
                    "average_loss": self._average_loss(evaluations),
                    "train_loss": self._average_loss(train_evaluations),
                    "validation_loss": self._average_loss(validation_evaluations),
                    "evaluation_count": len(evaluations),
                },
                "validation_strategy": validation_strategy,
                "train_skill_ids": [skill.skill_id for skill in train_skills],
                "heldout_skill_ids": [skill.skill_id for skill in heldout_skills],
                "skill_family_profile": train_profile,
                "baselines": {
                    name: {
                        "average_loss": self._average_loss(records),
                        "evaluations": records,
                    }
                    for name, records in baseline_evaluations.items()
                },
                "budget": {
                    "llm_calls": context.budget.llm_calls,
                    "estimated_tokens": context.budget.estimated_tokens,
                    "max_llm_calls": context.budget.max_llm_calls,
                    "token_budget": context.budget.token_budget,
                },
                "events": context.events,
                "evaluations": evaluations,
            },
        )

    def _should_report_progress(self, index: int, progress_every: int) -> bool:
        return progress_every <= 1 or index == 1 or index % progress_every == 0

    def _evaluate_baselines(
        self,
        baseline_evaluations: dict[str, list[EvaluationRecord]],
        requirement,
        gold: SkillRecord,
        train_skills: list[SkillRecord],
        train_profile,
        context: RunContext,
    ) -> None:
        direct = self.baseline_runner.direct(requirement, context=context)
        fixed_template = self.baseline_runner.fixed_template(requirement, train_profile, context=context)
        nearest = self.baseline_runner.nearest_example(requirement, train_skills, context=context)
        for name, candidate in (
            ("direct", direct),
            ("fixed_template", fixed_template),
            ("nearest_example", nearest),
        ):
            baseline_evaluations[name].append(
                self.evaluator.evaluate(
                    gold,
                    requirement,
                    candidate,
                    llm_calls=context.budget.llm_calls,
                    context=context,
                    profile=train_profile,
                )
            )

    def _split(
        self,
        skills: list[SkillRecord],
        heldout_ratio: float | None,
        validation_strategy: str,
        is_highly_templated: bool,
    ) -> tuple[list[SkillRecord], list[SkillRecord], str]:
        if validation_strategy == "none" or (validation_strategy == "auto" and is_highly_templated):
            return skills, [], "none-template-check"
        if validation_strategy == "leave-one-out" or (validation_strategy == "auto" and 3 <= len(skills) <= 4):
            return skills[1:], skills[:1], "leave-one-out"
        if len(skills) < 3:
            return skills, [], "none-too-few-samples"
        ratio = 0.34 if heldout_ratio is None else heldout_ratio
        heldout_count = max(1, int(round(len(skills) * ratio)))
        heldout_count = min(heldout_count, len(skills) - 1)
        return skills[:-heldout_count], skills[-heldout_count:], "heldout"

    def _average_loss(self, evaluations: list[EvaluationRecord]) -> float:
        if not evaluations:
            return 0.0
        return sum(item.losses.total for item in evaluations) / len(evaluations)

    def _loss_history(self, trace_rows: list[dict[str, object]]) -> list[dict[str, object]]:
        history: list[dict[str, object]] = []
        previous_loss: float | None = None
        for row in trace_rows:
            average_loss = float(row.get("average_loss", 0.0))
            delta = None if previous_loss is None else average_loss - previous_loss
            history.append(
                {
                    "round": row.get("round", 0),
                    "average_loss": average_loss,
                    "train_loss": row.get("train_loss", 0.0),
                    "validation_loss": row.get("validation_loss", 0.0),
                    "generalization_gap": row.get("generalization_gap", 0.0),
                    "delta_from_previous": delta,
                    "evaluation_count": row.get("evaluation_count", 0),
                    "llm_calls": (row.get("budget") or {}).get("llm_calls", 0) if isinstance(row.get("budget"), dict) else 0,
                    "estimated_tokens": (row.get("budget") or {}).get("estimated_tokens", 0) if isinstance(row.get("budget"), dict) else 0,
                }
            )
            previous_loss = average_loss
        return history

    def _write_loss_curve(self, path: Path, trace_rows: list[dict[str, object]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Loss Curve",
            "",
            "| Round | Avg Loss | Delta | Train Loss | Validation Loss | Gap | Eval Count | LLM Calls | Est. Tokens |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for item in self._loss_history(trace_rows):
            delta = item["delta_from_previous"]
            delta_text = "" if delta is None else f"{float(delta):.4f}"
            lines.append(
                "| {round} | {average_loss:.4f} | {delta} | {train_loss:.4f} | {validation_loss:.4f} | {gap:.4f} | {evaluation_count} | {llm_calls} | {estimated_tokens} |".format(
                    round=int(item["round"]),
                    average_loss=float(item["average_loss"]),
                    delta=delta_text,
                    train_loss=float(item["train_loss"]),
                    validation_loss=float(item["validation_loss"]),
                    gap=float(item["generalization_gap"]),
                    evaluation_count=int(item["evaluation_count"]),
                    llm_calls=int(item["llm_calls"]),
                    estimated_tokens=int(item["estimated_tokens"]),
                )
            )
        if len(lines) == 4:
            lines.append("| - | - | - | - | - | - | - | - | - |")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _trace_row(
        self,
        round_index: int,
        average_loss: float,
        train_loss: float,
        validation_loss: float,
        evaluations: list[EvaluationRecord],
        patch: OptimizationPatch,
        context: RunContext,
    ) -> dict[str, object]:
        high_loss_dimensions: dict[str, int] = {}
        for evaluation in evaluations:
            for finding in evaluation.findings:
                dimension = finding.split(" ", 1)[0]
                high_loss_dimensions[dimension] = high_loss_dimensions.get(dimension, 0) + 1
        return {
            "round": round_index,
            "average_loss": average_loss,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "generalization_gap": validation_loss - train_loss if validation_loss else 0.0,
            "evaluation_count": len(evaluations),
            "high_loss_dimensions": high_loss_dimensions,
            "patch": patch,
            "budget": {
                "llm_calls": context.budget.llm_calls,
                "estimated_tokens": context.budget.estimated_tokens,
            },
        }
