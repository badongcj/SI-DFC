from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple
import math

from .completion_risk import CompletionRiskConfig, CompletionRiskModel
from .state_manager import ExpertWorkItem


@dataclass
class SchedulerConfig:
    phi_base: float = 1000.0
    gamma: float = 1.0
    delta_ms: float = 10.0
    enable_aging: bool = True
    aging_eta: float = 0.002
    non_preemptive_same_request: bool = True
    neutral_internal_deadline_ms: float = 5000.0
    prefill_bonus: float = 0.0
    first_decode_bonus: float = 0.0
    late_decode_penalty: float = 0.0
    score_margin_for_preempt: float = 0.0
    risk_kappa: float = 5.0
    risk_scale: float = 3000.0
    uncertainty_boost: float = 0.20
    first_token_guard: float = 0.40
    slack_floor_ms: float = 1.0
    preempt_risk_gap: float = 0.02
    preempt_first_token_only: bool = True
    allow_same_level_first_token_preempt: bool = False
    preempt_progress_guard_quanta: int = 1
    dispatch_policy: str = "shared_potential"
    deadline_weight: float = 900.0
    pressure_weight: float = 1400.0
    priority_weight: float = 1.0


class PriorityScheduler:
    def __init__(self, cfg: SchedulerConfig) -> None:
        self.cfg = cfg
        self.risk_model = CompletionRiskModel(
            CompletionRiskConfig(
                kappa=float(cfg.risk_kappa),
                uncertainty_boost=float(cfg.uncertainty_boost),
                first_token_guard=float(cfg.first_token_guard),
                slack_floor_ms=float(cfg.slack_floor_ms),
            )
        )

    @staticmethod
    def is_first_token_stage(item: ExpertWorkItem) -> bool:
        return item.stage == "prefill" or (item.stage == "decode" and int(item.token_index) == 0)

    def _phi(self, prio_level: int, prio_score: float) -> float:
        return self.cfg.phi_base * float(prio_level) + self.cfg.phi_base * 0.1 * float(prio_score)

    def _stage_bonus(self, item: ExpertWorkItem) -> float:
        bonus = 0.0
        if item.stage == "prefill":
            bonus += self.cfg.prefill_bonus * max(1.0, float(item.priority_level))
        elif item.stage == "decode" and item.token_index == 0:
            bonus += self.cfg.first_decode_bonus * max(1.0, float(item.priority_level))
        else:
            bonus -= self.cfg.late_decode_penalty * max(0.0, float(item.priority_level - 1))
        return bonus

    def slack_ms(self, item: ExpertWorkItem, now_ms: float) -> float:
        return self.risk_model.slack_ms(
            submit_time_ms=float(item.request_submit_time_ms),
            internal_slo_ms=float(item.internal_slo_ms),
            now_ms=float(now_ms),
        )

    def completion_potential(self, item: ExpertWorkItem, now_ms: float, remaining_work_ms_est: float) -> float:
        return self.risk_model.potential(
            intent_weight=float(item.criticality_prior if item.criticality_prior > 0 else item.priority_score),
            uncertainty=float(item.priority_uncertainty),
            remaining_work_ms=float(remaining_work_ms_est),
            submit_time_ms=float(item.request_submit_time_ms),
            internal_slo_ms=float(item.internal_slo_ms),
            now_ms=float(now_ms),
            stage=str(item.stage),
            token_index=int(item.token_index),
        ).potential

    def deadline_risk(self, item: ExpertWorkItem, now_ms: float, remaining_work_ms_est: float) -> float:
        # Alias kept for compatibility with existing code paths.
        return self.completion_potential(item=item, now_ms=now_ms, remaining_work_ms_est=remaining_work_ms_est)

    def priority_deadline_score(self, item: ExpertWorkItem, now_ms: float, remaining_work_ms_est: float) -> Tuple[float, float]:
        slack_ms = self.slack_ms(item, now_ms=now_ms)
        linear_pressure = self.risk_model.linear_pressure_score(
            remaining_work_ms=float(remaining_work_ms_est),
            slack_ms=float(slack_ms),
        )
        deadline_urgency = min(4.0, float(self.cfg.neutral_internal_deadline_ms) / max(1.0, float(slack_ms)))
        score = (
            float(self.cfg.priority_weight) * self._phi(item.priority_level, item.priority_score)
            + float(self.cfg.deadline_weight) * deadline_urgency
            + float(self.cfg.pressure_weight) * linear_pressure
            + self._stage_bonus(item)
        )
        if self.cfg.enable_aging:
            score += self.cfg.aging_eta * item.wait_ms(now_ms)
        return float(score), float(linear_pressure)

    def shared_potential_score(self, item: ExpertWorkItem, now_ms: float, remaining_work_ms_est: float) -> Tuple[float, float]:
        potential = self.completion_potential(item=item, now_ms=now_ms, remaining_work_ms_est=remaining_work_ms_est)
        score = self.cfg.risk_scale * potential + self._phi(item.priority_level, item.priority_score) + self._stage_bonus(item)
        if self.cfg.enable_aging:
            score += self.cfg.aging_eta * item.wait_ms(now_ms)
        return float(score), float(potential)

    def score(self, item: ExpertWorkItem, now_ms: float, remaining_work_ms_est: float) -> Tuple[float, float]:
        policy = str(self.cfg.dispatch_policy or "shared_potential")
        if policy == "priority_deadline":
            return self.priority_deadline_score(item=item, now_ms=now_ms, remaining_work_ms_est=remaining_work_ms_est)
        return self.shared_potential_score(item=item, now_ms=now_ms, remaining_work_ms_est=remaining_work_ms_est)

    def choose_best(self, items: Iterable[ExpertWorkItem], remaining_work_ms_by_request: Dict[str, float], now_ms: float) -> Optional[Tuple[ExpertWorkItem, float, float]]:
        best_item: Optional[ExpertWorkItem] = None
        best_score = -math.inf
        best_signal = 0.0
        for item in items:
            rem = float(remaining_work_ms_by_request.get(item.request_id, 1.0))
            sc, signal = self.score(item, now_ms=now_ms, remaining_work_ms_est=rem)
            if sc > best_score:
                best_score = sc
                best_signal = signal
                best_item = item
        if best_item is None:
            return None
        return best_item, float(best_score), float(best_signal)

    def should_preempt(self, current: ExpertWorkItem, candidate: ExpertWorkItem, predicted_ttft_extra_ms: float, current_score: float, candidate_score: float, current_risk: float, candidate_risk: float) -> bool:
        if candidate.request_id == current.request_id and self.cfg.non_preemptive_same_request:
            return False
        if self.cfg.preempt_first_token_only and not self.is_first_token_stage(candidate):
            return False
        if self.is_first_token_stage(current):
            return False
        if int(current.remaining_quanta) <= int(self.cfg.preempt_progress_guard_quanta):
            return False
        if candidate_score <= current_score + float(self.cfg.score_margin_for_preempt):
            return False
        if candidate_risk <= current_risk + float(self.cfg.preempt_risk_gap):
            return False
        if candidate.priority_level < current.priority_level:
            return False
        if candidate.priority_level == current.priority_level and not self.cfg.allow_same_level_first_token_preempt:
            return False
        return float(predicted_ttft_extra_ms) > float(self.cfg.delta_ms)
