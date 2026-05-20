from __future__ import annotations

import json

from deepagent_distill.cli import main


def test_train_cli_runs(tmp_path):
    skills_dir = tmp_path / "skills"
    for name in ("a", "b", "c"):
        skill_dir = skills_dir / name
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            f"# {name} Skill\n\nUse when needed.\n\n## Workflow\n\n1. Work.\n\n## Constraints\n\n- Must use UTF-8.\n",
            encoding="utf-8",
        )

    out_dir = tmp_path / "run"
    status = main(
        [
            "train",
            "--skills",
            str(skills_dir),
            "--out",
            str(out_dir),
            "--max-iterations",
            "2",
            "--requirements-per-skill",
            "2",
        ]
    )

    assert status == 0
    report = json.loads((out_dir / "evaluation_report.json").read_text(encoding="utf-8"))
    assert report["train_skill_ids"]
    assert len(report["evaluations"]) == 6
    assert "validation_strategy" in report
    assert report["baselines"]["direct"]["evaluations"]
