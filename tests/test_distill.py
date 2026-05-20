from __future__ import annotations

import json

from deepagent_distill.optimization import DistillationTrainer
from deepagent_distill.indexing import SkillIndexer
from deepagent_distill.meta_skill import MetaSkillGenerator
from deepagent_distill.profiling import SkillProfiler


def test_distillation_trainer_runs_offline(tmp_path):
    skills_dir = tmp_path / "skills"
    for name, title in [
        ("pdf", "PDF Analysis"),
        ("speech", "Speech Skill"),
        ("docs", "文档处理 Skill"),
    ]:
        skill_dir = skills_dir / name
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "\n".join(
                [
                    f"# {title}",
                    "",
                    "Use when the user needs this capability.",
                    "",
                    "## Workflow",
                    "",
                    "1. Inspect the request.",
                    "2. Produce the output.",
                    "",
                    "## Constraints",
                    "",
                    "- Must use UTF-8.",
                    "- 不要破坏用户文件。",
                ]
            ),
            encoding="utf-8",
        )

    result = DistillationTrainer().train(skills_dir, tmp_path / "run", max_iterations=2)

    assert result.train_count == 2
    assert result.heldout_count == 1
    assert result.rounds >= 1
    assert (tmp_path / "run" / "meta_skill.md").exists()
    assert (tmp_path / "run" / "synthetic_requirements.jsonl").exists()
    assert (tmp_path / "run" / "generated_skills" / "pdf" / "SKILL.md").exists()

    report = json.loads((tmp_path / "run" / "evaluation_report.json").read_text(encoding="utf-8"))
    assert report["average_loss"] >= 0
    assert len(report["evaluations"]) == 3
    assert report["events"]
    assert "skill_family_profile" in report
    assert "baselines" in report
    assert set(report["baselines"]) == {"direct", "fixed_template", "nearest_example"}

    trace_lines = (tmp_path / "run" / "optimization_trace.jsonl").read_text(encoding="utf-8").splitlines()
    assert trace_lines
    assert "patch" in json.loads(trace_lines[0])


def test_meta_skill_uses_generation_contract_without_raw_snippets(tmp_path):
    skills_dir = tmp_path / "skills"
    skill_dir = skills_dir / "clean"
    skill_dir.mkdir(parents=True)
    (skill_dir / "scripts").mkdir()
    (skill_dir / "scripts" / "run_clean.py").write_text("print('ok')\n", encoding="utf-8")
    (skill_dir / "SKILL.md").write_text(
        "\n".join(
            [
                "---",
                "name: clean",
                "description: 清理工具",
                "input_params:",
                "  - name: input",
                "    type: string",
                "    required: true",
                "    description: D:\\secret\\sample.json",
                "output_params:",
                "  - name: output",
                "    type: json_file",
                "    description: 输出",
                "---",
                "",
                "# Clean Skill",
                "",
                "## 功能概述",
                "清理中文文本。",
                "",
                "## 触发条件",
                "- 用户需要清理文本。",
                "",
                "## 使用方法",
                "```bash",
                "python scripts/run_clean.py --input D:\\secret\\sample.json --output out.json",
                "```",
                "",
                "## 注意事项",
                "- 必须使用 UTF-8。",
            ]
        ),
        encoding="utf-8",
    )

    skills = SkillIndexer().index(skills_dir)
    profile = SkillProfiler().build_profile(skills)
    meta_skill = MetaSkillGenerator().generate(skills, [], profile=profile)

    assert profile.generation_contract.frontmatter_keys
    assert "## Generation Contract" in meta_skill
    assert "input_params" in meta_skill
    assert "scripts/<entrypoint>.py" in meta_skill
    assert "D:\\secret" not in meta_skill
    assert "| Asset | Prevalence |" not in meta_skill
