# DeepAgent Distill Framework

这是 `deepagent_distill` 当前主体框架说明。它先实现一个可测试、可离线运行的多 Agent 训练骨架，再逐步把模板 Agent 替换为 LLM Agent。

## Pipeline

```text
SkillIndexer
  -> RequirementSynthesizer
  -> MetaSkillGenerator
  -> SkillGenerator
  -> SkillEvaluator
  -> Optimizer
  -> next round
```

`max_iterations` 表示对 skill 列表的完整遍历次数，默认 `1`。每次遍历中，每个 skill 样本都会生成对应 requirement、candidate skill、evaluation，并立即沉淀到磁盘。训练被打断时，已经完成的样本仍然可从 `generated_skills/`、`checkpoint.json` 和 `evaluation_report.json` 中读取。

## Core Runtime

- `DistillationConfig`: 训练配置，包括样本数、held-out 比例、迭代轮数、需求数量、预算和引擎。
- `BudgetTracker`: 记录 LLM 调用次数和估算 token。
- `RunContext`: 在多个 Agent 之间共享配置、预算、轮次和事件。
- `AgentEvent`: 每个 Agent 的动作记录，用于 trace 和误差归因。
- `DistillAgent`: Agent 基类，提供统一事件上报。

## Agent Implementations

### SkillIndexer

当前是规则实现：

- 扫描 `SKILL.md` 或 Markdown 文件。
- 提取标题、章节、能力线索、触发线索、约束和资源引用。
- 所有文件按 UTF-8 读取。

### RequirementSynthesizer

当前支持两种模式：

- `template`: 根据 skill 标题、描述和能力线索生成中文用户需求。
- `llm`: 通过 `TextGenerator` 生成 JSON 数组形式的用户需求，失败时回退模板。

### MetaSkillGenerator

当前支持两种模式：

- `template`: 汇总常见章节、能力模式、约束模式和需求样例，生成 `meta_skill.md`。
- `llm`: 使用 skill 摘要和需求样例生成 Markdown meta-skill，失败时回退模板。

### SkillGenerator

当前支持两种模式：

- `template`: 生成结构稳定的候选 `SKILL.md`。
- `llm`: 使用 meta-skill 和用户需求生成候选 skill，失败时回退模板。

### SkillEvaluator

当前是规则评估器：

- 结构损失。
- 语义词项重合损失。
- 触发条件损失。
- 工作流损失。
- 约束损失。
- 资源损失。
- 风格损失。
- 效率损失。

### Optimizer

当前是 patch-style 最小实现：

- 找出平均损失最高的维度。
- 生成针对 meta-skill 的规则补丁。
- 多轮训练时把补丁追加到 meta-skill。

## CLI

模板模式：

```powershell
python -m deepagent_distill train --skills ./skills --out ./runs/skill-distill --max-iterations 3
```

LLM 模式：

```powershell
python -m deepagent_distill train --skills ./skills --out ./runs/skill-distill-llm --engine llm
```

需要环境变量：

```powershell
$env:LLM_API_KEY="..."
$env:LLM_BASE_URL="https://api.openai.com/v1"
$env:LLM_MODEL="gpt-4o-mini"
```

## Outputs

```text
runs/skill-distill/
  checkpoint.json
  meta_skill.md
  synthetic_requirements.jsonl
  evaluation_report.json
  optimization_trace.jsonl
  generated_skills/
    <skill_id>/SKILL.md
    round_0/<skill_id>/SKILL.md
    round_1/<skill_id>/SKILL.md
```

`generated_skills/<skill_id>/SKILL.md` 始终保存最新一轮结果，`round_*` 目录保存历史轮次。

## Underfitting Guardrails

训练会显式抽取样本中实际存在的结构资产和附带资源资产，避免输出的指引 skill 欠拟合，同时避免把某种具体格式硬编码为默认偏好。

- 结构资产：样本内反复出现的元信息块、结构化块、fenced block、示例型块、列表密度等。
- 附带资源资产：skill 文件夹下的 scripts、assets、evals、templates、配置文件等。
- 资源引用：脚本路径、模板路径、辅助数据路径等。

这些要素会进入 `SkillFamilyProfile`，再进入 `meta_skill.md` 的 `Sample-Derived Structural Assets`、`Companion Asset Rules` 和 `Observed Companion File Types` 部分。对于脚本等附带内容，meta-skill 只描述生成规则、接口、输入输出、验证角色和放置位置，避免把原样本的具体业务功能写死。

拟合强度由样本共性决定，而不是由 agent 固定偏好决定：

- 覆盖率 `>= 0.8` 的结构或附带资源会标记为 `strong family convention`，meta-skill 会更严格拟合其 schema、位置、角色和验证方式。
- 覆盖率 `>= 0.6` 的结构或附带资源会标记为 observed convention，meta-skill 会提示按需考虑。
- 覆盖率较低的资产保持中立，不会强行引入到生成结果中。

Few-shot 使用策略：

- 只针对强共性的特殊约定生成 few-shot 导向。
- few-shot 的填充值必须使用 synthetic placeholders，不能复制训练样本中的真实数据。
- few-shot 用于展示 schema、位置、接口和验证方式，不用于注入样本业务内容。

Companion file 读取策略：

- 只有当附带文件被 `SKILL.md` 明确引用，或定义了必要执行接口时，才做细致读取和训练。
- 未明确关联的 scripts/assets/evals/templates 只记录路径、类型和可能作用范围。
- 脚本相关规则只描述接口、输入输出、验证角色和边界，不描述训练样本中的具体业务实现。

## Next Implementation Targets

- 增加 LLM-as-judge 评估器，并和规则评估器混合。
- 增加 embedding 相似度，替换当前简单词项重合语义损失。
- 增加缓存，按 content hash 复用摘要、需求和评估结果。

## Implemented Evaluation Features

- `SkillProfiler` 会学习 skill family profile，并识别高度模板化 skill。
- `DistillationTrainer` 支持自适应验证策略：高度模板化默认不切验证集，少样本可 leave-one-out，普通样本走 held-out。
- 训练报告包含 train loss、validation loss、generalization gap 和 skill family profile。
- `BaselineRunner` 已支持 direct、fixed-template、nearest-example 三种 baseline。
