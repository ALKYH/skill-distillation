# Skill Distillation Agent PRD

## 1. 背景

当前项目已经具备最小 DeepAgent 框架，能够通过 LLM API 运行工具调用型 Agent。下一阶段目标是在该框架上构建一个“Skill Distillation Agent”：输入一组已有 skill，通过元学习式循环学习这些 skill 的结构、写法和任务适配方式，生成一个更高层的“生成 skill 的 skill”，并用它根据用户需求生成新 skill。

这个系统的核心不是简单复写训练样本，而是学习“如何生成这一类 skill”的方法。它需要能把原始 skill 当作任务分布中的样本，从少量或中等规模样本中归纳出生成策略，并通过生成结果与原始 skill 的对比损失来持续优化。

## 2. 目标

- 输入一组原始 skill 样本，自动分析其结构、语义、触发条件、工作流和资源引用方式。
- 生成一个 meta-skill，也就是“用于生成同类 skill 的 skill”。
- 同时生成一组模拟用户需求，用于描述用户在什么情况下会要求生成这类 skill。
- 使用 meta-skill 和用户需求生成候选 skill。
- 将候选 skill 与原始 skill 对比，计算拟合损失。
- 根据损失反馈优化 meta-skill、需求生成策略和 skill 生成策略。
- 在 LLM 调用、上下文长度、样本选择和文件读写上尽量节省资源。

## 3. 非目标

- 不在第一版中训练或微调底层大模型。
- 不要求生成结果与原始 skill 逐字一致。
- 不直接执行高风险外部操作，例如真实部署、删除文件、修改云资源。
- 不追求一次性覆盖所有 skill 类型，优先支持 Markdown 结构化 skill，例如 `SKILL.md`。

## 4. 用户故事

- 作为框架使用者，我可以输入一批已有 skill，让系统归纳出这类 skill 的生成规则。
- 作为 skill 作者，我可以给出一句自然语言需求，让系统生成符合项目规范的新 skill。
- 作为研究者，我可以查看候选 skill 与原始 skill 的差异、评分和损失来源。
- 作为优化者，我可以基于损失报告迭代 meta-skill，使后续生成更稳定。

## 5. 输入与输出

### 5.1 输入

- `skills_path`: 原始 skill 文件或目录。
- `task_prompt`: 可选，用户希望生成 skill 的需求。
- `max_samples`: 可选，参与本轮训练的 skill 数量。
- `budget`: 可选，LLM 调用次数、token 预算、最大迭代轮数。
- `evaluation_config`: 可选，损失函数权重。

### 5.2 输出

- `meta_skill.md`: 用于生成同类 skill 的 skill。
- `synthetic_requirements.jsonl`: 从原始 skill 反推生成的用户需求。
- `generated_skills/`: 根据需求生成的候选 skill。
- `evaluation_report.json`: 每个候选 skill 的损失、分项评分和差异说明。
- `optimization_trace.jsonl`: 每轮优化记录。

## 6. Agent 架构

### 6.1 SkillIndexer

负责扫描 skill 样本，提取元信息。

- 读取 UTF-8 文件。
- 解析标题、描述、触发条件、工作流、约束、引用资源。
- 为每个 skill 生成摘要和结构化 schema。
- 缓存摘要，避免重复调用 LLM。

### 6.2 RequirementSynthesizer

负责从原始 skill 反推用户需求。

- 输入：skill 摘要和结构化信息。
- 输出：用户可能提出的自然语言需求。
- 需求应保留目标意图，但避免泄漏原始 skill 的完整文本。
- 每个 skill 可生成 1 到 3 条需求，支持中文和英文。

### 6.3 MetaSkillGenerator

负责生成“能生成这类 skill 的 skill”。

- 输入：多个 skill 摘要、结构 schema、代表性片段和需求样本。
- 输出：`meta_skill.md`。
- meta-skill 应描述如何分析用户需求、如何选择结构、如何写触发规则、如何组织步骤、如何处理资源引用。

### 6.4 SkillGenerator

负责根据用户需求和 meta-skill 生成候选 skill。

- 输入：`meta_skill.md` 和用户需求。
- 输出：候选 `SKILL.md`。
- 生成时必须遵守 UTF-8、结构完整性和最小必要上下文原则。

### 6.5 SkillEvaluator

负责比较候选 skill 和原始 skill。

- 计算结构损失、语义损失、触发条件损失、流程损失、约束损失和资源损失。
- 输出可解释报告，而不是只给一个分数。
- 支持 LLM-as-judge 和规则打分混合模式。

### 6.6 Optimizer

负责基于损失报告优化生成策略。

- 调整 meta-skill 中的生成规则。
- 调整 RequirementSynthesizer 的需求生成方式。
- 调整 SkillGenerator 的输出约束。
- 使用小步迭代，避免每轮完全重写。

## 7. 元学习流程

整体流程借鉴 Model-Agnostic Meta-Learning 的思想，但不训练模型参数，而是优化提示、meta-skill 和样本选择策略。

1. 从 skill 集合中采样支持集和查询集。
2. 在支持集上生成或更新 meta-skill。
3. 从查询集 skill 反推用户需求。
4. 用 meta-skill 根据需求生成候选 skill。
5. 将候选 skill 与查询集原始 skill 对比。
6. 计算损失并生成可解释反馈。
7. 根据反馈更新 meta-skill。
8. 重复直到损失收敛或达到预算上限。

## 8. 损失函数方案

总损失定义为加权和：

```text
L_total =
  w_structure * L_structure +
  w_semantic * L_semantic +
  w_trigger * L_trigger +
  w_workflow * L_workflow +
  w_constraints * L_constraints +
  w_resource * L_resource +
  w_style * L_style +
  w_efficiency * L_efficiency
```

### 8.1 结构损失 `L_structure`

衡量候选 skill 是否包含必要结构。

- 是否有清晰标题。
- 是否有适用场景。
- 是否有输入、输出或工作流说明。
- 是否包含必要约束。
- Markdown 层级是否稳定。

建议使用规则打分，范围 `0.0` 到 `1.0`。

### 8.2 语义损失 `L_semantic`

衡量候选 skill 是否覆盖原始 skill 的核心能力。

- 用 embedding 相似度计算整体语义距离。
- 用 LLM 判断是否缺失关键能力。
- 对关键意图进行 checklist 对齐。

建议组合：

```text
L_semantic = 0.5 * (1 - embedding_similarity) + 0.5 * missing_capability_rate
```

### 8.3 触发条件损失 `L_trigger`

衡量候选 skill 的触发条件是否和原始 skill 一致。

- 是否明确什么时候使用该 skill。
- 是否避免过度泛化。
- 是否包含关键触发关键词或任务边界。

### 8.4 工作流损失 `L_workflow`

衡量执行步骤是否完整且顺序合理。

- 步骤数量是否足够。
- 是否保留关键检查点。
- 是否包含失败回退策略。
- 是否符合原始 skill 的操作顺序。

### 8.5 约束损失 `L_constraints`

衡量安全、上下文、编码、工具使用等约束是否保留。

- UTF-8 和中文处理要求。
- 文件读写边界。
- 不应执行的高风险操作。
- 必须优先使用的工具或脚本。

### 8.6 资源损失 `L_resource`

衡量资源引用是否正确。

- 是否保留必要的脚本、模板、引用文件说明。
- 是否避免引用不存在的资源。
- 是否避免把大文件完整塞入上下文。

### 8.7 风格损失 `L_style`

衡量候选 skill 是否符合原始 skill 的表达风格和组织习惯。

- 语气是否一致。
- 指令粒度是否一致。
- 是否符合项目内 skill 写法。

### 8.8 效率损失 `L_efficiency`

衡量生成和评估过程是否资源高效。

```text
L_efficiency = min(1, actual_tokens / token_budget) * 0.5
             + min(1, actual_calls / call_budget) * 0.5
```

当质量足够时，优先选择调用更少、上下文更短的生成策略。

## 9. 优化策略

### 9.1 Prompt-Level Optimization

根据损失报告自动修改 meta-skill 中的规则。

- 如果 `L_structure` 高，强化输出结构模板。
- 如果 `L_semantic` 高，补充能力抽取和 checklist。
- 如果 `L_trigger` 高，增加触发条件分析步骤。
- 如果 `L_resource` 高，增加资源引用校验规则。

### 9.2 Example Selection

使用代表性样本，而不是全量样本。

- 对 skill 摘要做聚类。
- 每簇选 1 到 3 个代表样本。
- 优先选择结构完整、信息密度高、低重复的样本。

### 9.3 Curriculum Loop

从简单 skill 开始拟合，再逐步加入复杂 skill。

- 第一阶段：单文件、无外部资源 skill。
- 第二阶段：含脚本或模板引用的 skill。
- 第三阶段：多文件、多工具、多约束 skill。

### 9.4 Self-Reflection Patch

每轮只让 Optimizer 输出 patch 风格修改建议，避免 meta-skill 大幅漂移。

输出格式：

```json
{
  "reason": "workflow loss is high because generated skills omit fallback steps",
  "patch": "Add a rule requiring fallback behavior in generated workflows."
}
```

## 10. 资源效率设计

- 优先使用规则解析 Markdown，只有语义判断才调用 LLM。
- 对每个 skill 的摘要、schema、embedding 和评估结果做内容哈希缓存。
- 大样本训练时使用 mini-batch，不全量塞入上下文。
- 对长 skill 做分段摘要，再生成整体摘要。
- 评估时先跑规则损失，只有规则损失低于阈值才调用 LLM-as-judge。
- 复用 meta-skill，不在每个需求上重新生成。
- 对失败样本做 hard-example replay，减少无效重复训练。

## 11. MVP 范围

第一版只实现离线训练闭环。

- 支持从目录读取 `SKILL.md`。
- 支持生成结构化 skill 摘要。
- 支持生成 synthetic requirements。
- 支持生成一个 `meta_skill.md`。
- 支持用 meta-skill 生成候选 skill。
- 支持规则损失和 LLM 语义评估。
- 支持输出 JSON 报告。
- 支持预算参数：最大样本数、最大迭代数、最大 LLM 调用数。

## 12. 后续版本

- 增加 embedding 检索和聚类。
- 增加可视化训练曲线。
- 增加 pairwise ranking evaluator。
- 增加自动 PR 或文件补丁生成。
- 增加多模型评估，降低单一 LLM judge 偏差。
- 增加跨语言 skill 生成与对齐。

## 13. 成功指标

- 结构完整率大于 `95%`。
- 关键能力覆盖率大于 `85%`。
- 平均总损失连续 3 轮下降。
- 每个 skill 平均 LLM 调用次数小于预算阈值。
- 中文内容读写无乱码。
- 生成的 skill 能被现有 Agent 框架读取并执行。

## 14. 风险与缓解

- 风险：生成的 meta-skill 过拟合训练样本。
- 缓解：使用支持集和查询集拆分，并引入 held-out skill 评估。

- 风险：LLM-as-judge 评分不稳定。
- 缓解：规则评分优先，LLM judge 使用固定 rubric，并支持多次投票。

- 风险：上下文过长导致成本高。
- 缓解：摘要缓存、样本聚类、mini-batch 和 hard-example replay。

- 风险：中文内容编码异常。
- 缓解：所有读写统一 `encoding="utf-8"`，报告 JSON 使用 `ensure_ascii=False`。

## 15. 建议代码模块

```text
src/deepagent_distill/
  __init__.py
  cli.py
  models.py
  indexing.py
  requirement.py
  meta_skill.py
  generation.py
  evaluation.py
  optimization.py
  cache.py
```

建议 CLI：

```powershell
python -m deepagent_distill train --skills ./skills --out ./runs/skill-distill
python -m deepagent_distill generate --meta ./runs/skill-distill/meta_skill.md --request "帮我生成一个用于分析 PDF 的 skill"
python -m deepagent_distill evaluate --gold ./skills/pdf/SKILL.md --candidate ./runs/generated/pdf/SKILL.md
```

## 16. MVP 验收标准

- 给定不少于 3 个原始 skill，系统能产出 `meta_skill.md`。
- 给定一条中文用户需求，系统能基于 `meta_skill.md` 产出候选 `SKILL.md`。
- 系统能生成对比报告，并至少包含结构、语义、触发条件、工作流、约束、资源和效率损失。
- 总流程可通过一个 CLI 命令执行。
- 运行过程中不依赖非 UTF-8 编码文件。

## 17. 多 Agent 协同训练有效性评估

### 17.1 当前协同设计结论

当前设计中的 `SkillIndexer`、`RequirementSynthesizer`、`MetaSkillGenerator`、`SkillGenerator`、`SkillEvaluator` 和 `Optimizer` 能形成基本闭环，理论上具备协同训练价值。

有效性主要来自三点：

- `SkillIndexer` 把原始 skill 压缩成结构化表示，降低后续 Agent 的上下文成本。
- `RequirementSynthesizer` 把 skill 到需求的反向映射补齐，使系统可以模拟“用户需求 -> skill”的真实生成链路。
- `SkillEvaluator` 和 `Optimizer` 把生成结果转化为可解释损失，让 meta-skill 可以被迭代修正。

但当前方案仍有一个核心风险：多个 Agent 串联后，前序 Agent 的偏差会被后序 Agent 放大。如果没有独立评估和消融实验，系统可能出现“总损失下降，但真实泛化能力没有提升”的假象。

### 17.2 协同链路有效性假设

需要验证以下假设，而不是默认它们成立。

- 假设 1：`SkillIndexer` 的结构化摘要能保留原始 skill 的关键能力。
- 假设 2：`RequirementSynthesizer` 生成的需求能代表真实用户需求。
- 假设 3：`MetaSkillGenerator` 学到的是可迁移的生成策略，而不是训练样本拼接。
- 假设 4：`SkillGenerator` 能稳定遵守 meta-skill，而不是忽略或过度发挥。
- 假设 5：`SkillEvaluator` 的损失与人工质量判断正相关。
- 假设 6：`Optimizer` 的修改能降低 held-out skill 损失，而不只是降低训练集损失。

### 17.3 Agent 级评估指标

每个 Agent 都需要单独评估，否则无法定位协同失败来源。

#### SkillIndexer

- `coverage_rate`: 原始 skill 中关键能力被摘要覆盖的比例。
- `compression_ratio`: 摘要长度与原文长度之比。
- `schema_valid_rate`: 结构化输出能被解析的比例。
- `resource_reference_recall`: 资源、脚本、模板引用的召回率。

建议门槛：

- `coverage_rate >= 0.90`
- `schema_valid_rate >= 0.98`
- `resource_reference_recall >= 0.95`

#### RequirementSynthesizer

- `intent_preservation`: 生成需求是否保留原 skill 的核心目标。
- `leakage_rate`: 是否直接泄漏原 skill 的大段文本。
- `diversity_score`: 同一 skill 的多条需求是否有表达差异。
- `realism_score`: 需求是否像真实用户会提出的问题。

建议门槛：

- `intent_preservation >= 0.85`
- `leakage_rate <= 0.10`

#### MetaSkillGenerator

- `transfer_score`: 在未见过的 skill 类别上生成规则是否仍有效。
- `specificity_score`: 是否足够具体，能指导生成。
- `overfit_score`: 是否包含训练样本专属细节。
- `instruction_followability`: SkillGenerator 是否能稳定遵守。

建议门槛：

- `transfer_score >= 0.75`
- `overfit_score <= 0.20`

#### SkillGenerator

- `valid_markdown_rate`: 生成结果是否是可读 Markdown。
- `required_section_rate`: 必需章节完整率。
- `constraint_follow_rate`: 是否遵守 UTF-8、安全边界、资源引用规则。
- `generation_stability`: 同一需求多次生成的一致性。

建议门槛：

- `required_section_rate >= 0.95`
- `constraint_follow_rate >= 0.95`

#### SkillEvaluator

- `judge_human_correlation`: 自动评分与人工评分相关性。
- `false_positive_rate`: 坏 skill 被评为好的比例。
- `false_negative_rate`: 好 skill 被评为坏的比例。
- `rubric_consistency`: 同一输入重复评估的一致性。

建议门槛：

- `judge_human_correlation >= 0.70`
- `false_positive_rate <= 0.15`

#### Optimizer

- `heldout_loss_delta`: 优化后 held-out 损失下降幅度。
- `train_heldout_gap`: 训练集和 held-out 集损失差距。
- `patch_accept_rate`: 优化 patch 被采用后带来正收益的比例。
- `regression_rate`: 优化后原本表现好的样本变差的比例。

建议门槛：

- `heldout_loss_delta < 0`
- `regression_rate <= 0.20`

### 17.4 系统级有效性指标

多 Agent 协同训练是否有效，最终看系统级指标。

- `L_total_heldout`: held-out skill 的平均总损失。
- `L_total_train`: 训练 skill 的平均总损失。
- `generalization_gap = L_total_heldout - L_total_train`
- `quality_per_call = quality_score / llm_call_count`
- `quality_per_token = quality_score / token_count`
- `convergence_rounds`: 损失进入稳定区间所需轮数。
- `manual_accept_rate`: 人工可接受生成 skill 的比例。

有效训练应同时满足：

- held-out 总损失下降，而不只是训练集损失下降。
- `generalization_gap` 不持续扩大。
- 相同预算下，多 Agent 闭环优于单次生成 baseline。
- 人工接受率和自动评分方向一致。

### 17.5 Baseline 与消融实验

为了证明多 Agent 协同不是“复杂但无收益”，必须设置 baseline。

#### Baseline A：直接生成

只给 LLM 用户需求，不提供 meta-skill，不训练。

用途：衡量系统最低可用线。

#### Baseline B：RAG 生成

检索相似原始 skill 作为上下文，让 LLM 生成新 skill。

用途：判断 meta-skill 是否优于简单示例检索。

#### Baseline C：固定模板生成

使用人工固定模板，不做 Optimizer 迭代。

用途：判断优化循环是否真的有效。

#### Ablation 1：去掉 RequirementSynthesizer

直接使用原始 skill 标题或人工需求生成候选 skill。

观察：需求反推 Agent 是否带来真实收益。

#### Ablation 2：去掉 MetaSkillGenerator

直接用训练样本摘要指导 SkillGenerator。

观察：meta-skill 是否学到了可复用生成策略。

#### Ablation 3：去掉 Optimizer

只生成一次 meta-skill，不迭代优化。

观察：损失反馈闭环是否产生增益。

#### Ablation 4：只用规则评估

禁用 LLM-as-judge。

观察：语义评估是否有必要，或是否可以节省成本。

### 17.6 误差传播分析

多 Agent 协同系统需要记录每一步的中间产物，并支持错误归因。

推荐记录：

```json
{
  "skill_id": "pdf",
  "round": 2,
  "indexer_quality": 0.92,
  "requirement_quality": 0.84,
  "meta_skill_version": "v3",
  "generation_loss": {
    "structure": 0.05,
    "semantic": 0.22,
    "trigger": 0.18,
    "workflow": 0.11,
    "constraints": 0.03,
    "resource": 0.09
  },
  "suspected_bottleneck": "RequirementSynthesizer"
}
```

错误归因规则：

- 如果摘要缺失关键能力，优先修复 `SkillIndexer`。
- 如果需求偏离原意，优先修复 `RequirementSynthesizer`。
- 如果需求正确但生成结构不稳，优先修复 `MetaSkillGenerator` 或 `SkillGenerator`。
- 如果人工认为好但自动损失高，优先修复 `SkillEvaluator`。
- 如果训练集变好但 held-out 变差，优先修复 `Optimizer` 的过拟合控制。

### 17.7 协同训练停止准则

训练不应只按固定轮数结束。建议满足任一条件即停止：

- held-out 总损失连续 3 轮下降小于 `1%`。
- `generalization_gap` 连续 2 轮扩大。
- LLM 调用次数或 token 预算达到上限。
- `regression_rate` 超过 `20%`。
- 人工抽检发现评分与真实质量明显背离。

### 17.8 当前方案有效性评分

按 PRD 当前设计，未实现前的理论评估如下：

```text
闭环完整性：8/10
可优化性：7/10
可解释性：8/10
泛化风险控制：6/10
资源效率：7/10
工程落地难度：中高
总体有效性预期：可行，但必须引入 baseline、held-out 评估和消融实验。
```

主要优点：

- Agent 分工清楚，每个环节都有明确输入输出。
- 损失函数可解释，适合驱动 prompt/meta-skill 级优化。
- 使用支持集和查询集，方向上符合元学习思想。
- 资源效率已有初步设计，包括缓存、mini-batch 和规则优先评估。

主要不足：

- 尚未定义自动评分与人工评分的校准机制。
- `RequirementSynthesizer` 可能制造不真实需求，影响训练信号。
- `Optimizer` 如果只看训练损失，容易让 meta-skill 过拟合。
- 缺少 agent 间接口 schema，后续实现时容易产生格式漂移。
- 缺少 baseline，无法证明多 Agent 协同优于简单 RAG 或直接生成。

### 17.9 下一步建议

优先实现一个小规模评估 harness，而不是直接实现完整训练器。

第一阶段：

- 定义 `SkillRecord`、`RequirementRecord`、`GeneratedSkillRecord`、`EvaluationRecord` schema。
- 实现规则评估器，先覆盖结构、约束、资源和效率损失。
- 用 3 到 5 个 skill 跑 baseline A、B、C。

第二阶段：

- 接入 LLM 生成需求和 meta-skill。
- 加入 held-out 拆分。
- 输出每轮 `optimization_trace.jsonl`。

第三阶段：

- 加入 Optimizer patch 循环。
- 做消融实验。
- 用人工抽检校准 LLM-as-judge。
