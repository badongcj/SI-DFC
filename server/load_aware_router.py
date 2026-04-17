from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence


def _stable_u01(seed: str) -> float:
    h = hashlib.md5(seed.encode("utf-8")).hexdigest()
    v = int(h[:8], 16)
    return (v % 10_000_000) / 10_000_000.0


@dataclass
class RoutingDecision:
    experts: List[int]
    raw_scores: List[float]
    adjusted_scores: List[float]
    raw_experts: List[int]
    changed_by_load: bool
    blocked_by_safety: bool = False
    route_regret: float = 0.0
    risk_saved: float = 0.0
    semantic_selected: float = 1.0
    semantic_best: float = 1.0
    semantic_regret: float = 0.0
    safe_pool_size: int = 0
    feasible_count: int = 0
    effective_lambda: float = 0.0
    eval_ns: int = 0


class LoadAwareRouter:
    FAMILY_PREFS = {
        "alarm_triage": [0, 1],
        "operator_guidance": [2, 3],
        "vision_exception": [4, 5],
        "sensor_review": [3, 6],
        "maintenance_rca": [6, 7],
        "shift_report_qa": [5, 7],
    }
    SOURCE_PREFS = {
        "hmi": [0, 2], "scada": [1, 3], "plc": [0, 1], "dcs": [1, 2],
        "kb": [5, 7], "ops": [2, 6], "analytics": [6, 7], "report": [5, 7],
        "vision": [4, 5], "camera": [4, 5], "ocr": [4, 6], "historian": [6, 7],
    }

    def __init__(
        self,
        num_experts: int,
        top_k: int,
        enable_load_aware: bool = True,
        lambda_: float = 1.0,
        seed: int = 42,
        hotspot_experts: Sequence[int] | None = None,
        hotspot_bias: float = 0.35,
        request_affinity_strength: float = 0.25,
        temporal_locality_span: int = 8,
        safe_top_m: int = 2,
        max_reroute_margin: float = 0.18,
        min_risk_gain: float = 0.02,
        risk_lambda_boost: float = 1.2,
        use_safe_guard: bool = True,
        reserve_groups: Mapping[str, Sequence[int]] | None = None,
        enable_static_reserve: bool = False,
        reroute_policy: str = "shared_potential",
    ) -> None:
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.enable_load_aware = bool(enable_load_aware)
        self.lambda_ = float(lambda_)
        self.seed = int(seed)
        self.hotspot_experts = list(hotspot_experts or [0, 1])
        self.hotspot_bias = float(hotspot_bias)
        self.request_affinity_strength = float(request_affinity_strength)
        self.temporal_locality_span = max(1, int(temporal_locality_span))
        self.safe_top_m = max(1, int(safe_top_m))
        self.max_reroute_margin = float(max_reroute_margin)
        self.min_risk_gain = float(min_risk_gain)
        self.risk_lambda_boost = float(risk_lambda_boost)
        self.use_safe_guard = bool(use_safe_guard)
        self.enable_static_reserve = bool(enable_static_reserve)
        self.reroute_policy = str(reroute_policy or "shared_potential")
        reserve_groups = dict(reserve_groups or {})
        self.reserve_groups = {int(k): [int(x) for x in v] for k, v in reserve_groups.items()} if reserve_groups else {}

    def _base_score(self, request_id: str, stage: str, token_index: int, expert_id: int) -> float:
        base = _stable_u01(f"{self.seed}|{request_id}|{stage}|{token_index}|{expert_id}")
        preferred = 0
        if self.hotspot_experts:
            preferred_idx = int(_stable_u01(f"{self.seed}|pref|{request_id}|{stage}|{token_index // self.temporal_locality_span}") * len(self.hotspot_experts)) % len(self.hotspot_experts)
            preferred = int(self.hotspot_experts[preferred_idx])
        if expert_id in self.hotspot_experts:
            base += self.hotspot_bias
        if expert_id == preferred:
            base += self.request_affinity_strength
        if stage == "prefill" and expert_id in self.hotspot_experts:
            base += 0.10
        return base

    def _semantic_score(self, task_family: str, source: str, expert_id: int) -> float:
        family = str(task_family or "unknown")
        source = str(source or "unknown")
        base = 0.80 + 0.20 * _stable_u01(f"semantic|{family}|{source}|{expert_id}|{self.seed}")
        if expert_id in self.FAMILY_PREFS.get(family, []):
            base += 0.15
        if expert_id in self.SOURCE_PREFS.get(source, []):
            base += 0.10
        return float(base)

    def _allowed_experts(self, priority_level: int) -> List[int]:
        if not self.enable_static_reserve or not self.reserve_groups:
            return list(range(self.num_experts))
        xs = self.reserve_groups.get(int(priority_level), None)
        if xs:
            return list(dict.fromkeys([e for e in xs if 0 <= int(e) < self.num_experts]))
        return list(range(self.num_experts))

    def _finish(self, t0_ns: int, decision: RoutingDecision) -> RoutingDecision:
        decision.eval_ns = int(time.perf_counter_ns() - t0_ns)
        return decision

    def route(
        self,
        request_id: str,
        stage: str,
        token_index: int,
        load: Dict[int, float],
        *,
        completion_potential: float = 0.0,
        deadline_risk: float | None = None,
        priority_level: int = 1,
        task_family: str = "unknown",
        source: str = "unknown",
    ) -> RoutingDecision:
        t0_ns = time.perf_counter_ns()
        shared_signal = float(completion_potential if completion_potential > 0 else (deadline_risk or 0.0))
        raw = [self._base_score(request_id=request_id, stage=stage, token_index=token_index, expert_id=e) for e in range(self.num_experts)]
        allowed = self._allowed_experts(priority_level)
        raw_order = sorted(allowed, key=lambda i: raw[i], reverse=True)
        raw_experts = raw_order[: self.top_k] or [0]
        semantic_scores = [self._semantic_score(task_family=task_family, source=source, expert_id=e) for e in range(self.num_experts)]
        semantic_best = max(semantic_scores) if semantic_scores else 1.0

        if not self.enable_load_aware or str(self.reroute_policy) == "none":
            selected = list(raw_experts)
            semantic_selected = max(semantic_scores[selected[0]], 1e-9)
            return self._finish(
                t0_ns,
                RoutingDecision(
                    selected,
                    raw,
                    list(raw),
                    list(raw_experts),
                    False,
                    semantic_selected=semantic_selected,
                    semantic_best=semantic_best,
                    semantic_regret=max(0.0, semantic_best - semantic_selected),
                    safe_pool_size=len(raw_experts),
                    feasible_count=len(raw_experts),
                    effective_lambda=0.0,
                ),
            )

        policy = str(self.reroute_policy or "shared_potential")
        if policy == "load_only":
            eff_lambda = float(self.lambda_)
        else:
            eff_lambda = self.lambda_ * (1.0 + max(0.0, shared_signal) * self.risk_lambda_boost)

        adjusted = [float(raw[e]) - eff_lambda * float(load.get(e, 0.0)) for e in range(self.num_experts)]
        unconstrained_order = sorted(allowed, key=lambda i: adjusted[i], reverse=True)
        unconstrained = unconstrained_order[: self.top_k] or list(raw_experts)

        if not self.use_safe_guard:
            selected = list(unconstrained)
            semantic_selected = max(semantic_scores[selected[0]], 1e-9)
            return self._finish(
                t0_ns,
                RoutingDecision(
                    selected,
                    raw,
                    adjusted,
                    list(raw_experts),
                    selected != raw_experts,
                    False,
                    max(0.0, float(raw[raw_experts[0]] - raw[selected[0]])),
                    max(0.0, (float(load.get(raw_experts[0], 0.0)) - float(load.get(selected[0], 0.0))) * (shared_signal if policy != "load_only" else 1.0)),
                    semantic_selected,
                    semantic_best,
                    max(0.0, semantic_best - semantic_selected),
                    safe_pool_size=len(unconstrained),
                    feasible_count=len(unconstrained),
                    effective_lambda=eff_lambda,
                ),
            )

        raw_best = raw_experts[0]
        raw_best_load = float(load.get(raw_best, 0.0))
        safe_pool = raw_order[: max(self.safe_top_m, self.top_k)]
        feasible = []
        for e in safe_pool:
            margin = float(raw[raw_best] - raw[e])
            load_gain = max(0.0, raw_best_load - float(load.get(e, 0.0)))
            gain = load_gain if policy == "load_only" else shared_signal * load_gain
            if margin <= self.max_reroute_margin and gain >= self.min_risk_gain:
                feasible.append((e, gain, adjusted[e]))

        experts = [int(x[0]) for x in sorted(feasible, key=lambda x: (x[1], x[2]), reverse=True)[: self.top_k]] if feasible else list(raw_experts)
        if len(experts) < self.top_k:
            for e in raw_order:
                if e not in experts:
                    experts.append(e)
                if len(experts) >= self.top_k:
                    break

        selected = experts[0]
        route_regret = max(0.0, float(raw[raw_best] - raw[selected]))
        risk_saved = max(0.0, (raw_best_load - float(load.get(selected, 0.0))) * (shared_signal if policy != "load_only" else 1.0))
        semantic_selected = max(semantic_scores[selected], 1e-9)
        return self._finish(
            t0_ns,
            RoutingDecision(
                list(experts),
                raw,
                adjusted,
                list(raw_experts),
                experts != raw_experts,
                unconstrained != experts,
                route_regret,
                risk_saved,
                semantic_selected,
                semantic_best,
                max(0.0, semantic_best - semantic_selected),
                safe_pool_size=len(safe_pool),
                feasible_count=len(feasible),
                effective_lambda=eff_lambda,
            ),
        )
