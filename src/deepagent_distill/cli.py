from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from deepagent.llm import LLMClient, LLMConfig

from .core import DistillationConfig
from .env import load_dotenv
from .evaluation import SkillEvaluator
from .generation import SkillGenerator
from .indexing import SkillIndexer
from .io import write_json
from .llm_bridge import ChatCompletionTextGenerator, SafeTextGenerator
from .meta_skill import MetaSkillGenerator
from .models import RequirementRecord
from .optimization import DistillationTrainer
from .requirement import RequirementSynthesizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Skill Distillation Agent MVP.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Run the offline distillation loop.")
    train.add_argument("--skills", required=True, type=Path, help="Skill file or directory.")
    train.add_argument("--out", required=True, type=Path, help="Output run directory.")
    train.add_argument("--max-samples", type=int, default=None)
    train.add_argument("--heldout-ratio", type=float, default=0.34)
    train.add_argument("--max-iterations", type=int, default=1)
    train.add_argument("--requirements-per-skill", type=int, default=1)
    train.add_argument("--engine", choices=["template", "llm"], default="template")
    train.add_argument("--max-llm-calls", type=int, default=64)
    train.add_argument("--token-budget", type=int, default=120000)
    train.add_argument("--stop-loss-delta", type=float, default=0.01)
    train.add_argument(
        "--validation-strategy",
        choices=["auto", "heldout", "leave-one-out", "none"],
        default="auto",
    )
    train.add_argument("--env-file", type=Path, default=Path(".env"), help="UTF-8 .env file for LLM settings.")
    train.add_argument("--verbose", action="store_true", help="Print stage, round, sample, and budget progress.")
    train.add_argument("--progress-every", type=int, default=1, help="Print per-sample progress every N items.")

    generate = subparsers.add_parser("generate", help="Generate a skill from a meta-skill and request.")
    generate.add_argument("--meta", required=True, type=Path)
    generate.add_argument("--request", required=True)
    generate.add_argument("--out", type=Path, default=None)
    generate.add_argument("--engine", choices=["template", "llm"], default="template")
    generate.add_argument("--env-file", type=Path, default=Path(".env"), help="UTF-8 .env file for LLM settings.")

    evaluate = subparsers.add_parser("evaluate", help="Evaluate a candidate skill against a gold skill.")
    evaluate.add_argument("--gold", required=True, type=Path)
    evaluate.add_argument("--candidate", required=True, type=Path)
    evaluate.add_argument("--request", default="Generate a skill matching the gold skill.")
    evaluate.add_argument("--out", type=Path, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(args, "env_file"):
        load_dotenv(args.env_file)

    try:
        if args.command == "train":
            config = DistillationConfig(
                max_samples=args.max_samples,
                heldout_ratio=args.heldout_ratio,
                max_iterations=args.max_iterations,
                requirements_per_skill=args.requirements_per_skill,
                engine=args.engine,
                max_llm_calls=args.max_llm_calls,
                token_budget=args.token_budget,
                stop_loss_delta=args.stop_loss_delta,
                validation_strategy=args.validation_strategy,
                verbose=args.verbose,
                progress_every=args.progress_every,
            )
            result = _trainer_for_engine(args.engine).train(
                skills_path=args.skills,
                output_dir=args.out,
                config=config,
            )
            print(json.dumps(result.__dict__, ensure_ascii=False, indent=2))
            return 0

        if args.command == "generate":
            meta_skill = args.meta.read_text(encoding="utf-8")
            requirement = RequirementRecord(skill_id="ad-hoc", requirement_id="ad-hoc-1", request=args.request)
            llm = _text_generator_for_engine(args.engine)
            candidate = SkillGenerator(llm=llm).generate(requirement, meta_skill)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(candidate.content, encoding="utf-8", newline="\n")
            else:
                print(candidate.content)
            return 0

        if args.command == "evaluate":
            indexer = SkillIndexer()
            gold = indexer.index_path(args.gold)
            requirement = RequirementRecord(skill_id=gold.skill_id, requirement_id=f"{gold.skill_id}-eval", request=args.request)
            content = args.candidate.read_text(encoding="utf-8")
            candidate = SkillGenerator().generate(requirement, "")
            candidate = candidate.__class__(
                skill_id=gold.skill_id,
                requirement_id=requirement.requirement_id,
                content=content,
                generator="file",
            )
            evaluation = SkillEvaluator().evaluate(gold, requirement, candidate)
            if args.out:
                write_json(args.out, evaluation)
            else:
                print(json.dumps(evaluation.__dict__, ensure_ascii=False, indent=2, default=lambda value: value.__dict__))
            return 0

    except Exception as exc:  # noqa: BLE001 - CLI should report readable errors.
        print(f"deepagent-distill failed: {exc}", file=sys.stderr)
        return 1

    parser.error(f"Unknown command: {args.command}")
    return 2


def _text_generator_for_engine(engine: str):
    if engine != "llm":
        return None
    return SafeTextGenerator(ChatCompletionTextGenerator(LLMClient(LLMConfig.from_env())))


def _trainer_for_engine(engine: str) -> DistillationTrainer:
    llm = _text_generator_for_engine(engine)
    return DistillationTrainer(
        requirement_synthesizer=RequirementSynthesizer(llm=llm),
        meta_skill_generator=MetaSkillGenerator(llm=llm),
        skill_generator=SkillGenerator(llm=llm),
    )
