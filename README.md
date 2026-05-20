# DeepAgent Minimal Framework

一个最小可运行的 DeepAgent 框架，使用 UTF-8 处理中文内容，并通过 OpenAI-compatible LLM API 运行 Agent。

## 快速开始

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .

$env:LLM_API_KEY="你的 API Key"
$env:LLM_BASE_URL="https://api.openai.com/v1"
$env:LLM_MODEL="gpt-4o-mini"

deepagent "请用中文总结一下什么是技能蒸馏"
```

安装后也可以用模块方式运行：

```powershell
python -m deepagent "请用中文总结一下什么是技能蒸馏"
```

## 环境变量

可以复制 `.env.example` 为 `.env`，或直接在 PowerShell 中设置环境变量。

- `LLM_API_KEY`: 必填，LLM API Key。
- `LLM_BASE_URL`: 可选，默认 `https://api.openai.com/v1`。
- `LLM_MODEL`: 可选，默认 `gpt-4o-mini`。
- `LLM_TEMPERATURE`: 可选，默认 `0.2`。

## Agent 能力

当前最小框架支持：

- 多轮 Agent 循环。
- LLM 工具调用，兼容 OpenAI `tools/tool_calls` 格式。
- 内置工具：`think`、`final_answer`、`read_text_file`、`write_text_file`、`list_files`。
- 所有文件读写默认使用 UTF-8，适合中文内容。

## 示例

```powershell
deepagent "列出当前目录文件，然后写一个中文说明到 demo.txt"
```

Agent 会根据模型返回的工具调用执行本地工具，直到调用 `final_answer` 或达到最大步数。

## Skill Distillation Agent PRD

本项目后续的 Skill Distillation Agent 设计见：

```text
docs/skill_distillation_agent_prd.md
```

当前主体框架说明见：

```text
docs/deepagent_distill_framework.md
```

## Skill Distillation MVP

已提供一个离线可运行的 `deepagent_distill` 基本框架，先用规则和模板跑通 PRD 的多 Agent 闭环，后续可逐步替换为 LLM 驱动实现。

```powershell
python -m deepagent_distill train --skills ./skills --out ./runs/skill-distill
python -m deepagent_distill generate --meta ./runs/skill-distill/meta_skill.md --request "帮我生成一个用于分析 PDF 的 skill"
python -m deepagent_distill evaluate --gold ./skills/pdf/SKILL.md --candidate ./runs/skill-distill/generated_skills/pdf/SKILL.md
```

多轮模板训练：

```powershell
python -m deepagent_distill train --skills ./skills --out ./runs/skill-distill --max-iterations 3 --requirements-per-skill 2
```

本仓库自带一组示例 skill，可直接试跑：

```powershell
python -m deepagent_distill train --skills ./examples/skills --out ./runs/example-distill --max-iterations 2
```

使用 `data/input/skills` 和真实 LLM API 启动一轮小样本训练：

```powershell
.\scripts\start_llm_train.ps1 -MaxSamples 5 -MaxIterations 1 -MaxLlmCalls 12
```

如果服务商偶发 `503 Service temporarily unavailable`，脚本会先做一次 API 预检，底层客户端也会按 `LLM_MAX_RETRIES` 自动重试。想跳过预检可加：

```powershell
.\scripts\start_llm_train.ps1 -SkipApiPreflight
```

如果遇到 `[SSL: DECRYPTION_FAILED_OR_BAD_RECORD_MAC]`，通常是代理、网关或服务商 TLS 连接瞬断。客户端会自动重试，LLM 步骤多次失败后会回退模板继续产出结果。建议先用小样本跑：

```powershell
.\scripts\start_llm_train.ps1 -MaxSamples 2 -MaxLlmCalls 6 -SkipApiPreflight
```

默认最终产物会复制到：

```text
data/output/final_skill/SKILL.md
```

训练语义：

- `MaxIterations` 表示完整遍历 skill 列表的次数，默认 `1`。
- 每处理完一个 skill 样本都会即时写入 candidate、checkpoint 和 partial report。
- 中断后可查看 `data/output/<run>/checkpoint.json`、`evaluation_report.json` 和 `generated_skills/`。
- 每轮 loss 曲线会输出到 `data/output/<run>/loss_curve.md`，最终报告也包含 `loss_history`。
- 训练会抽取样本中实际存在的结构资产和附带资源资产，用于降低欠拟合，但不会默认偏向某种固定格式。
- 如果某类结构或附带资源在样本中覆盖率很高，meta-skill 会提高拟合强度；低频资产保持中立。

接入 LLM 版本时使用同一套 `.env.example` 环境变量，并增加 `--engine llm`：

```powershell
python -m deepagent_distill train --skills ./skills --out ./runs/skill-distill-llm --engine llm
```

当前模块映射：

- `SkillIndexer`: 扫描并解析 UTF-8 `SKILL.md`。
- `RequirementSynthesizer`: 从 skill 反推中文用户需求。
- `MetaSkillGenerator`: 生成 `meta_skill.md`。
- `SkillGenerator`: 根据需求生成候选 `SKILL.md`。
- `SkillEvaluator`: 输出规则损失和可解释发现。
- `DistillationTrainer`: 编排离线训练闭环。
