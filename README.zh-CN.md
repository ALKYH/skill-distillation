# Skill Distillation DeepAgent

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: GPL v3](https://img.shields.io/badge/license-GPLv3-blue.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-experimental-orange.svg)](#当前状态)
[![Tests](https://img.shields.io/badge/tests-pytest-informational.svg)](#开发)
[![UTF-8](https://img.shields.io/badge/encoding-UTF--8-brightgreen.svg)](#安全与-git-卫生)

一个轻量级、优先支持 UTF-8/中文内容的 Skill Distillation Agent 框架。它可以读取一批已有的 `SKILL.md`，归纳出可复用的 skill 写作契约和 meta-skill，并根据自然语言需求生成新的 skill。

本项目包含：

- 一个最小 OpenAI-compatible DeepAgent 运行时；
- 一个离线 skill 蒸馏训练闭环；
- 基于规则的 profile/evaluation，以及可选的 LLM 生成能力；
- 面向“生成契约”的 meta-skill 生成器；
- 面向中文内容的 UTF-8 文件读写约束。

## 项目动机

很多 Agent 系统会使用手写 skill：这类 Markdown 文件通常描述“何时触发、需要哪些输入、执行什么流程、引用哪些脚本或资源”。

本项目探索的问题是：

> 给定一组已有 skill，Agent 能否学习它们背后的可迁移写作模式，并在不简单复制样本的前提下生成新的 skill？

当前实现是一个 MVP，适合用于实验、框架迭代、评估指标设计和 meta-skill 优化。

## 功能特性

- **Skill 索引**：扫描 `SKILL.md`，提取章节、触发条件、约束、资源引用、表格、代码块和附带文件。
- **Skill 家族画像**：从样本中归纳共同结构，并生成紧凑的 `GenerationContract`，避免在后续 prompt 中反复塞入原始样本。
- **合成用户需求**：根据已有 skill 反推用户可能提出的自然语言需求。
- **Meta-skill 生成**：输出用于指导生成同类 `SKILL.md` 的 Markdown meta-skill。
- **候选 skill 生成**：支持 template 和 LLM 两种生成模式。
- **评估报告**：输出结构、语义、触发条件、流程、约束、资源、风格和效率等维度的损失。
- **脱密与仓库卫生**：忽略运行产物、本地密钥和测试样例文件，并提供轻量级 staged 文件密钥扫描脚本。

## 仓库结构

```text
.
├── data/input/skills/          # 训练 skill 语料
├── docs/                       # 设计文档和框架说明
├── scripts/
│   ├── check_secrets.py         # 轻量级提交前密钥扫描脚本
│   └── start_llm_train.ps1      # LLM 训练辅助脚本
├── src/
│   ├── deepagent/               # 最小工具调用 Agent 运行时
│   └── deepagent_distill/       # Skill 蒸馏框架
├── tests/                       # pytest 测试
├── .env.example                 # 安全的环境变量模板
└── pyproject.toml
```

默认训练输出目录是 `data/output/`，该目录已被 `.gitignore` 忽略。

## 占位说明

当前仓库使用的是发布前安全占位信息，方便先整理开源项目结构：

- 顶部 badge 是静态 shields，不代表当前已经配置 CI、覆盖率、PyPI 发布或 release 自动化。
- 仓库公开发布后，请把 badge 链接替换为真实的 GitHub Actions、coverage、package 和 release 地址。
- `.env.example` 只能保留占位值；真实 API Key 和服务商配置应写入本地 `.env`。
- 首次公开发布前，请更新包元数据、维护者信息、版权声明和仓库 URL。

## 环境要求

- Python 3.10+
- 如果使用 `scripts/start_llm_train.ps1`，需要 PowerShell
- 如果使用 LLM 模式，需要 OpenAI-compatible Chat Completions API

基础包没有强制第三方依赖。

## 安装

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

开发和测试：

```powershell
pip install pytest
pytest -q
```

## 配置

复制环境变量模板：

```powershell
Copy-Item .env.example .env
```

常用配置：

```env
LLM_API_KEY=your_api_key_here
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
LLM_TEMPERATURE=0.2
LLM_TIMEOUT_SECONDS=60
LLM_MAX_RETRIES=5
```

`.env` 已被 git 忽略。不要提交真实 API Key 或任何本地凭证。

## 快速开始

运行离线 template 模式训练：

```powershell
python -m deepagent_distill train `
  --skills data/input/skills `
  --out data/output/template-run `
  --max-samples 5 `
  --max-iterations 1
```

运行 LLM 模式训练：

```powershell
python -m deepagent_distill train `
  --skills data/input/skills `
  --out data/output/llm-run `
  --engine llm `
  --max-samples 5 `
  --max-llm-calls 12 `
  --token-budget 40000
```

也可以使用 PowerShell 辅助脚本：

```powershell
.\scripts\start_llm_train.ps1 -MaxSamples 5 -MaxIterations 1 -MaxLlmCalls 12
```

如果只是测试流程，或者服务商接口不稳定，可以跳过 API 预检：

```powershell
.\scripts\start_llm_train.ps1 -MaxSamples 2 -MaxLlmCalls 6 -SkipApiPreflight
```

## CLI 用法

### 训练

```powershell
python -m deepagent_distill train `
  --skills <skill文件或目录> `
  --out <输出目录> `
  --engine template
```

常用参数：

- `--engine template|llm`
- `--max-samples N`
- `--max-iterations N`
- `--requirements-per-skill N`
- `--heldout-ratio 0.34`
- `--validation-strategy auto|heldout|leave-one-out|none`
- `--max-llm-calls N`
- `--token-budget N`
- `--verbose`

### 生成

根据 meta-skill 和用户需求生成新 skill：

```powershell
python -m deepagent_distill generate `
  --meta data/output/template-run/meta_skill.md `
  --request "请生成一个用于清理文本 URL 的 skill" `
  --out data/output/generated/SKILL.md
```

### 评估

将候选 skill 与参考 skill 做对比：

```powershell
python -m deepagent_distill evaluate `
  --gold data/input/skills/alphanumeric_filter/SKILL.md `
  --candidate data/output/generated/SKILL.md `
  --request "生成一个按字母数字比例过滤文本的 skill"
```

## 输出文件

每次训练运行会输出：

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

这些都是运行产物，默认不应提交到 git。

## 架构

蒸馏流程由多个小 Agent/模块组成：

```text
SkillIndexer
  -> RequirementSynthesizer
  -> SkillProfiler
  -> MetaSkillGenerator
  -> SkillGenerator
  -> SkillEvaluator
  -> Optimizer
```

核心模块：

- `indexing.py`：解析 skill 和附带资源。
- `profiling.py`：生成 skill 家族画像和生成契约。
- `meta_skill.py`：渲染契约化 meta-skill。
- `generation.py`：生成候选 `SKILL.md`。
- `evaluation.py`：计算候选 skill 的多维损失。
- `optimization.py`：编排训练轮次、checkpoint 和报告输出。

更多设计说明见：

- `docs/skill_distillation_agent_prd.md`
- `docs/deepagent_distill_framework.md`

## DeepAgent 运行时

仓库也提供了一个最小工具调用 Agent：

```powershell
deepagent "列出当前目录文件，然后写一个中文说明到 demo.txt"
```

也可以用模块方式运行：

```powershell
python -m deepagent "请用中文总结什么是技能蒸馏"
```

运行时支持 OpenAI 风格的 `tools/tool_calls`，并使用 UTF-8 进行本地文本文件读写。

## 安全与 Git 卫生

当前仓库默认忽略：

- `.env`
- `data/output/`
- `examples/`
- Python 缓存
- skill `evals/`
- skill 脚本中的 `example_*` 和 `output*.json`

提交前建议运行：

```powershell
python scripts/check_secrets.py --staged
```

也可以在本地 pre-commit hook 中调用该脚本：

```sh
python scripts/check_secrets.py --staged
```

该扫描器是轻量防线，不能替代人工 review。

## 开发

运行测试：

```powershell
pytest -q
```

查看当前 git 状态：

```powershell
git status --short --ignored
```

如果新增了运行产物、缓存或测试数据，请先更新 `.gitignore`，再执行 `git add`。

## 当前状态

这是一个实验性 MVP。规则路径适合离线迭代和回归测试；LLM 模式适合探索性训练，效果会受模型能力、服务商稳定性、prompt 质量和 token 预算影响。

## License

本项目使用 GNU General Public License v3.0 or later 授权。详情见 [LICENSE](LICENSE)。
