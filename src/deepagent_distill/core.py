from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import time
from typing import Any


@dataclass(frozen=True)
class DistillationConfig:
    max_samples: int | None = None
    heldout_ratio: float | None = 0.34
    max_iterations: int = 1
    requirements_per_skill: int = 1
    engine: str = "template"
    max_llm_calls: int = 64
    token_budget: int = 120_000
    stop_loss_delta: float = 0.01
    validation_strategy: str = "auto"
    verbose: bool = False
    progress_every: int = 1


@dataclass
class BudgetTracker:
    max_llm_calls: int
    token_budget: int
    llm_calls: int = 0
    estimated_tokens: int = 0

    def record_text(self, *chunks: str, llm_calls: int = 0) -> None:
        self.llm_calls += llm_calls
        self.estimated_tokens += sum(max(1, len(chunk) // 4) for chunk in chunks if chunk)

    def can_call_llm(self) -> bool:
        return self.llm_calls < self.max_llm_calls and self.estimated_tokens < self.token_budget

    def should_stop(self) -> bool:
        return self.llm_calls >= self.max_llm_calls or self.estimated_tokens >= self.token_budget


@dataclass(frozen=True)
class AgentEvent:
    agent: str
    action: str
    detail: str
    round_index: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass
class RunContext:
    config: DistillationConfig
    budget: BudgetTracker
    events: list[AgentEvent] = field(default_factory=list)
    round_index: int = 0
    reporter: "ProgressReporter | None" = None

    @classmethod
    def create(cls, config: DistillationConfig) -> "RunContext":
        return cls(
            config=config,
            budget=BudgetTracker(max_llm_calls=config.max_llm_calls, token_budget=config.token_budget),
            reporter=ProgressReporter(enabled=config.verbose),
        )

    def emit(self, agent: str, action: str, detail: str, **metadata: Any) -> None:
        self.events.append(
            AgentEvent(
                agent=agent,
                action=action,
                detail=detail,
                round_index=self.round_index,
                metadata=metadata,
            )
        )
        if self.reporter is not None:
            self.reporter.event(agent, action, detail, self.budget, self.round_index, metadata)

    def progress(self, message: str, **metadata: Any) -> None:
        if self.reporter is not None:
            self.reporter.log(message, self.budget, self.round_index, metadata)


class ProgressReporter:
    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled
        self.started_at = time.monotonic()

    def log(
        self,
        message: str,
        budget: BudgetTracker | None = None,
        round_index: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not self.enabled:
            return
        elapsed = time.monotonic() - self.started_at
        parts = [f"[{elapsed:7.1f}s]"]
        if round_index is not None:
            parts.append(f"round={round_index}")
        parts.append(message)
        if budget is not None:
            parts.append(
                f"budget llm_calls={budget.llm_calls}/{budget.max_llm_calls} "
                f"tokens~={budget.estimated_tokens}/{budget.token_budget}"
            )
        if metadata:
            compact = " ".join(f"{key}={value}" for key, value in metadata.items() if value is not None)
            if compact:
                parts.append(compact)
        print(" | ".join(parts), flush=True)

    def event(
        self,
        agent: str,
        action: str,
        detail: str,
        budget: BudgetTracker,
        round_index: int,
        metadata: dict[str, Any],
    ) -> None:
        if not self.enabled:
            return
        self.log(f"{agent}.{action}: {detail}", budget, round_index, metadata)


class DistillAgent:
    name = "distill-agent"

    def emit(self, context: RunContext | None, action: str, detail: str, **metadata: Any) -> None:
        if context is not None:
            context.emit(self.name, action, detail, **metadata)
