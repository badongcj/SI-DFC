from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict


@dataclass
class CompletionRiskConfig:
    """Shared completion-risk potential used by dispatch and rerouting.

    The implementation intentionally mirrors the paper-facing formulation:
    pressure = remaining_work / remaining_slack,
    potential = intent_weight * sigmoid(kappa * (pressure - 1)) * uncertainty_term * stage_guard.

    The same potential is then reused by dispatch scoring and by reroute queue-relief scaling,
    which makes the code path align with the paper's unified-control claim.
    """

    kappa: float = 5.0
    uncertainty_boost: float = 0.20
    first_token_guard: float = 0.40
    slack_floor_ms: float = 1.0
    pressure_clip: float = 8.0
    route_lambda_base: float = 1.0
    route_lambda_scale: float = 1.2


@dataclass
class PotentialSummary:
    slack_ms: float
    pressure: float
    sigmoid_pressure: float
    stage_guard: float
    uncertainty_term: float
    intent_weight: float
    potential: float
    linear_pressure: float


class CompletionRiskModel:
    def __init__(self, cfg: CompletionRiskConfig) -> None:
        self.cfg = cfg

    @staticmethod
    def _sigmoid(x: float) -> float:
        if x >= 0.0:
            z = math.exp(-x)
            return 1.0 / (1.0 + z)
        z = math.exp(x)
        return z / (1.0 + z)

    def slack_ms(self, *, submit_time_ms: float, internal_slo_ms: float, now_ms: float) -> float:
        elapsed_ms = max(0.0, float(now_ms) - float(submit_time_ms))
        return max(float(self.cfg.slack_floor_ms), float(internal_slo_ms) - elapsed_ms)

    def stage_guard(self, *, stage: str, token_index: int) -> float:
        if stage == "prefill":
            return 1.0 + float(self.cfg.first_token_guard)
        if stage == "decode" and int(token_index) == 0:
            return 1.0 + 0.5 * float(self.cfg.first_token_guard)
        return 1.0

    def pressure(self, *, remaining_work_ms: float, slack_ms: float) -> float:
        raw = float(remaining_work_ms) / max(float(self.cfg.slack_floor_ms), float(slack_ms))
        return max(0.0, min(float(self.cfg.pressure_clip), raw))

    def linear_pressure_score(self, *, remaining_work_ms: float, slack_ms: float) -> float:
        p = self.pressure(remaining_work_ms=remaining_work_ms, slack_ms=slack_ms)
        # Priority-deadline decoupled policies use a simpler pressure proxy that does not descend
        # the same bounded potential as the shared controller.
        return max(0.0, min(4.0, p))

    def potential(
        self,
        *,
        intent_weight: float,
        uncertainty: float,
        remaining_work_ms: float,
        submit_time_ms: float,
        internal_slo_ms: float,
        now_ms: float,
        stage: str,
        token_index: int,
    ) -> PotentialSummary:
        slack_ms = self.slack_ms(submit_time_ms=submit_time_ms, internal_slo_ms=internal_slo_ms, now_ms=now_ms)
        pressure = self.pressure(remaining_work_ms=remaining_work_ms, slack_ms=slack_ms)
        sig = self._sigmoid(float(self.cfg.kappa) * (pressure - 1.0))
        guard = self.stage_guard(stage=stage, token_index=token_index)
        unc_term = 1.0 + float(self.cfg.uncertainty_boost) * max(0.0, min(1.0, float(uncertainty)))
        intent = max(0.0, min(1.5, float(intent_weight)))
        potential = intent * sig * unc_term * guard
        return PotentialSummary(
            slack_ms=float(slack_ms),
            pressure=float(pressure),
            sigmoid_pressure=float(sig),
            stage_guard=float(guard),
            uncertainty_term=float(unc_term),
            intent_weight=float(intent),
            potential=max(0.0, min(4.0, float(potential))),
            linear_pressure=float(self.linear_pressure_score(remaining_work_ms=remaining_work_ms, slack_ms=slack_ms)),
        )

    def lambda_scale(self, *, potential: float) -> float:
        return float(self.cfg.route_lambda_base) + float(self.cfg.route_lambda_scale) * max(0.0, float(potential))

    def queue_relief_gain(self, *, potential: float, raw_load: float, candidate_load: float) -> float:
        return max(0.0, float(potential) * (float(raw_load) - float(candidate_load)))

    def explain(self, summary: PotentialSummary) -> Dict[str, float]:
        return {
            "slack_ms": float(summary.slack_ms),
            "pressure": float(summary.pressure),
            "sigmoid_pressure": float(summary.sigmoid_pressure),
            "stage_guard": float(summary.stage_guard),
            "uncertainty_term": float(summary.uncertainty_term),
            "intent_weight": float(summary.intent_weight),
            "potential": float(summary.potential),
            "linear_pressure": float(summary.linear_pressure),
        }
