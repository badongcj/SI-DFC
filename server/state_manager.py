from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class Barrier:
    request_id: str
    stage: str
    token_index: int
    pending: int
    created_time_ms: float = 0.0
    latest_completion_time_ms: float = 0.0

    def done_one(self, completion_time_ms: float) -> bool:
        self.pending -= 1
        if completion_time_ms > self.latest_completion_time_ms:
            self.latest_completion_time_ms = completion_time_ms
        return self.pending <= 0


@dataclass
class RequestState:
    request_id: str
    prompt: str
    meta: Dict[str, Any]
    max_new_tokens: int
    slo_ms: int
    internal_slo_ms: int
    y_true: str | None = None
    criticality_ref: str | None = None

    submit_time_ms: float = 0.0
    first_token_time_ms: Optional[float] = None
    end_time_ms: Optional[float] = None

    priority_level: int = 1
    priority_score: float = 0.0
    criticality_label: str = "background"
    criticality_prior: float = 0.0
    priority_uncertainty: float = 0.0
    priority_probs: Dict[str, float] = field(default_factory=dict)

    stage: str = "prefill"
    tokens_generated: int = 0

    barrier: Optional[Barrier] = None
    output_queue: Any = None

    input_tokens_est: int = 0
    ttft_target_ms: int = 0
    plant_runtime_ms_ref: int = 0

    semantic_selected_sum: float = 0.0
    semantic_best_sum: float = 0.0
    semantic_count: int = 0
    route_regret_sum: float = 0.0
    route_changed_count: int = 0
    route_blocked_count: int = 0

    def mark_first_token(self, time_ms: float) -> None:
        if self.first_token_time_ms is None:
            self.first_token_time_ms = float(time_ms)

    def mark_done(self, time_ms: float) -> None:
        self.stage = "done"
        self.end_time_ms = float(time_ms)

    def task_quality_score(self) -> float:
        if self.semantic_best_sum <= 1e-9 or self.semantic_count <= 0:
            return 1.0
        return max(0.0, min(1.0, float(self.semantic_selected_sum) / float(self.semantic_best_sum)))


@dataclass
class ExpertWorkItem:
    expert_id: int
    request_id: str
    stage: str
    token_index: int
    remaining_quanta: int

    created_time_ms: float = 0.0
    last_scheduled_time_ms: Optional[float] = None

    priority_level: int = 1
    priority_score: float = 0.0
    criticality_prior: float = 0.0
    priority_uncertainty: float = 0.0
    internal_slo_ms: int = 0
    request_submit_time_ms: float = 0.0
    request_input_tokens_est: int = 0

    def wait_ms(self, now_ms: float) -> float:
        return max(0.0, float(now_ms) - float(self.created_time_ms))

    def time_since_submit_ms(self, now_ms: float) -> float:
        return max(0.0, float(now_ms) - float(self.request_submit_time_ms))
