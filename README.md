# Skill Distillation DeepAgent

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: GPL v3](https://img.shields.io/badge/license-GPLv3-blue.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-experimental-orange.svg)](#current-status)
[![Tests](https://img.shields.io/badge/tests-pytest-informational.svg)](#development)
[![UTF-8](https://img.shields.io/badge/encoding-UTF--8-brightgreen.svg)](#security-and-git-hygiene)

[中文文档](README.zh-CN.md)

A lightweight, UTF-8-first framework for distilling a collection of `SKILL.md`
files into a reusable meta-skill and then generating new skills from natural
language requirements.

The project includes:

- a minimal OpenAI-compatible DeepAgent runtime,
- an offline skill-distillation training loop,
- rule-first profiling/evaluation with optional LLM generation,
- contract-oriented meta-skill generation,
- Chinese-friendly UTF-8 file handling.

## Why This Exists

Many agent systems use hand-written skills: small Markdown files that describe
when an agent should activate, what inputs it needs, what workflow to follow,
and which bundled scripts or assets matter.

This project explores a practical question:

> Given a folder of existing skills, can an agent learn the reusable writing
> pattern and generate useful new skills without simply copying examples?

The current implementation is an MVP intended for experimentation,
benchmarking, and iterative prompt/meta-skill optimization.

## Features

- **Skill indexing**: scan `SKILL.md` files and extract sections, triggers,
  constraints, resources, code blocks, tables, and companion files.
- **Skill family profiling**: infer common structure and build a compact
  generation contract instead of passing raw samples everywhere.
- **Synthetic requirements**: derive user-like requests from existing skills.
- **Meta-skill generation**: produce a Markdown guide for generating similar
  skills.
- **Candidate generation**: generate new `SKILL.md` files in template or LLM
  mode.
- **Evaluation reports**: compute structure, semantic, trigger, workflow,
  constraint, resource, style, and efficiency losses.
- **Safety hygiene**: ignore generated outputs and local secrets; provide a
  simple staged-file secret scanner.

## Repository Layout

```text
.
├── data/input/skills/          # Training skill corpus
├── docs/                       # Design docs and framework notes
├── scripts/
│   ├── check_secrets.py         # Lightweight staged-file secret scanner
│   └── start_llm_train.ps1      # PowerShell helper for LLM training runs
├── src/
│   ├── deepagent/               # Minimal tool-calling agent runtime
│   └── deepagent_distill/       # Skill distillation framework
├── tests/                       # Pytest test suite
├── .env.example                 # Safe environment template
└── pyproject.toml
```

Generated runs are written to `data/output/` by default and are ignored by git.

## Placeholder Notes

This repository currently uses project-neutral placeholders so it can be
published safely before a public GitHub location is finalized:

- Badge URLs are static shields and do not imply that CI, coverage, PyPI, or
  release automation already exists.
- Replace badge targets with real GitHub Actions, coverage, package, and
  release URLs after publishing the repository.
- Keep `.env.example` as placeholders only; put real provider credentials in
  local `.env`.
- Update package metadata, owner names, copyright notices, and repository URLs
  before the first public release.

## Requirements

- Python 3.10+
- PowerShell, if using `scripts/start_llm_train.ps1`
- An OpenAI-compatible chat completions API for LLM mode

The base package intentionally has no mandatory third-party dependencies.

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

For development:

```powershell
pip install pytest
pytest -q
```

## Configuration

Copy the example environment file and fill in your local values:

```powershell
Copy-Item .env.example .env
```

Important variables:

```env
LLM_API_KEY=your_api_key_here
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
LLM_TEMPERATURE=0.2
LLM_TIMEOUT_SECONDS=60
LLM_MAX_RETRIES=5
```

`.env` is ignored by git. Do not commit real provider credentials.

## Quick Start

Run the offline template-based distillation loop:

```powershell
python -m deepagent_distill train `
  --skills data/input/skills `
  --out data/output/template-run `
  --max-samples 5 `
  --max-iterations 1
```

Run the LLM-backed loop:

```powershell
python -m deepagent_distill train `
  --skills data/input/skills `
  --out data/output/llm-run `
  --engine llm `
  --max-samples 5 `
  --max-llm-calls 12 `
  --token-budget 40000
```

Or use the PowerShell helper:

```powershell
.\scripts\start_llm_train.ps1 -MaxSamples 5 -MaxIterations 1 -MaxLlmCalls 12
```

If your provider is flaky or you are testing local plumbing, you can skip the
API preflight:

```powershell
.\scripts\start_llm_train.ps1 -MaxSamples 2 -MaxLlmCalls 6 -SkipApiPreflight
```

## CLI Usage

### Train

```powershell
python -m deepagent_distill train `
  --skills <skill-file-or-directory> `
  --out <output-directory> `
  --engine template
```

Useful options:

- `--engine template|llm`
- `--max-samples N`
- `--max-iterations N`
- `--requirements-per-skill N`
- `--heldout-ratio 0.34`
- `--validation-strategy auto|heldout|leave-one-out|none`
- `--max-llm-calls N`
- `--token-budget N`
- `--verbose`

### Generate

Generate a skill from a meta-skill and a user request:

```powershell
python -m deepagent_distill generate `
  --meta data/output/template-run/meta_skill.md `
  --request "请生成一个用于清理文本 URL 的 skill" `
  --out data/output/generated/SKILL.md
```

### Evaluate

Compare a generated skill against a reference skill:

```powershell
python -m deepagent_distill evaluate `
  --gold data/input/skills/alphanumeric_filter/SKILL.md `
  --candidate data/output/generated/SKILL.md `
  --request "生成一个按字母数字比例过滤文本的 skill"
```

## Output Files

Each training run writes:

```text
<run>/
├── checkpoint.json
├── evaluation_report.json
├── generated_skills/
├── loss_curve.md
├── meta_skill.md
├── optimization_trace.jsonl
└── synthetic_requirements.jsonl
```

These files are runtime artifacts and should normally stay out of git.

## Architecture

The distillation pipeline is composed of small agents:

```text
SkillIndexer
  -> RequirementSynthesizer
  -> SkillProfiler
  -> MetaSkillGenerator
  -> SkillGenerator
  -> SkillEvaluator
  -> Optimizer
```

Core modules:

- `indexing.py`: parse skills and companion files.
- `profiling.py`: infer family-level patterns and generation contracts.
- `meta_skill.py`: render contract-oriented meta-skills.
- `generation.py`: generate candidate skills.
- `evaluation.py`: score candidates against references.
- `optimization.py`: orchestrate training rounds and reports.

Design notes live in:

- `docs/skill_distillation_agent_prd.md`
- `docs/deepagent_distill_framework.md`

## DeepAgent Runtime

The repository also exposes a minimal tool-calling agent:

```powershell
deepagent "列出当前目录文件，然后写一个中文说明到 demo.txt"
```

Equivalent module invocation:

```powershell
python -m deepagent "请用中文总结什么是技能蒸馏"
```

The runtime supports OpenAI-style `tools/tool_calls` and UTF-8 local file
operations.

## Security And Git Hygiene

This repository is configured to avoid committing common local artifacts:

- `.env`
- `data/output/`
- `examples/`
- Python caches
- skill `evals/`
- skill script `example_*` and `output*.json` files

Before committing, run:

```powershell
python scripts/check_secrets.py --staged
```

A local pre-commit hook can call the same scanner:

```sh
python scripts/check_secrets.py --staged
```

The scanner is intentionally lightweight. Treat it as a guardrail, not a
substitute for review.

## Development

Run tests:

```powershell
pytest -q
```

Check the current git view:

```powershell
git status --short --ignored
```

If you add new generated artifacts, update `.gitignore` before staging.

## Current Status

This is an experimental MVP. The rule-first path is useful for offline
iteration and regression tests; LLM mode is intended for exploratory runs and
depends on provider reliability, prompt quality, and token budget.

## License

This project is licensed under the GNU General Public License v3.0 or later.
See [LICENSE](LICENSE) for details.
