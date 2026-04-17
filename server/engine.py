from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

from .load_aware_router import LoadAwareRouter
from .priority_classifier import PriorityClassifier
from .priority_scheduler import PriorityScheduler, SchedulerConfig
from .qllm_adapter import build_backend
from .state_manager import Barrier, ExpertWorkItem, RequestState


def _ceil_div(a: float, b: float) -> int:
    return int(math.ceil(a / b)) if b > 0 else 0


@dataclass
class EngineStats:
    started_at_wall: float
    busy_time_ms_by_expert: Dict[int, float]
    total_scheduled_quanta: int = 0
    completed_requests: int = 0
    completed_tokens: int = 0
    preemption_count: int = 0
    route_decisions: int = 0
    load_changed_routes: int = 0
    safe_guard_blocked_routes: int = 0
    route_regret_sum: float = 0.0
    route_risk_saved_sum: float = 0.0
    semantic_selected_sum: float = 0.0
    semantic_best_sum: float = 0.0
    semantic_count: int = 0
    schedule_eval_ns_total: int = 0
    schedule_eval_calls: int = 0
    schedule_candidates_total: int = 0
    route_eval_ns_total: int = 0
    route_eval_calls: int = 0
    route_safe_pool_total: int = 0
    route_feasible_total: int = 0
    route_effective_lambda_sum: float = 0.0

    def wall_uptime_ms(self) -> float:
        return (time.monotonic() - self.started_at_wall) * 1000.0


class MoEPriorityEngine:
    """Reference MoE serving engine with unified completion-risk control.

    The runtime exposes one shared request-level completion-risk potential and
    reuses it in both dispatch and rerouting. This keeps the implementation
    aligned with the paper-facing claim that semantic admission, deadline-aware
    dispatch, and fidelity-bounded rerouting are coordinated through one common
    control quantity rather than a loose collection of heuristics.
    """

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        self.root_dir = Path(__file__).resolve().parents[1]

        backend_cfg = cfg.get("backend", {"type": "simulator"})
        self.backend = build_backend({"backend": backend_cfg})

        sim_cfg = backend_cfg.get("simulator", {})
        self.num_experts = int(sim_cfg.get("num_experts", 8))
        self.top_k = int(sim_cfg.get("top_k", 2))
        self.quantum_ms = float(sim_cfg.get("quantum_ms", 2.0))
        self.prefill_cost_ms_per_token = float(sim_cfg.get("prefill_cost_ms_per_token", 1.50))
        self.decode_cost_ms_per_token = float(sim_cfg.get("decode_cost_ms_per_token", 12.0))
        self.prefill_non_preemptive_chunk_ms = float(sim_cfg.get("prefill_non_preemptive_chunk_ms", 0.0))
        self.decode_non_preemptive_chunk_ms = float(sim_cfg.get("decode_non_preemptive_chunk_ms", self.decode_cost_ms_per_token))
        self.seed = int(sim_cfg.get("seed", 42))

        sched_raw = cfg.get("scheduler", {}).get("scheduler", cfg.get("scheduler", {}))
        sched_cfg = SchedulerConfig(
            phi_base=float(sched_raw.get("phi_base", 1000.0)),
            gamma=float(sched_raw.get("gamma", 1.0)),
            delta_ms=float(sched_raw.get("delta_ms", 10.0)),
            enable_aging=bool(sched_raw.get("enable_aging", True)),
            aging_eta=float(sched_raw.get("aging_eta", 0.002)),
            non_preemptive_same_request=bool(sched_raw.get("non_preemptive_same_request", True)),
            neutral_internal_deadline_ms=float(sched_raw.get("neutral_internal_deadline_ms", 5000.0)),
            prefill_bonus=float(sched_raw.get("prefill_bonus", 0.0)),
            first_decode_bonus=float(sched_raw.get("first_decode_bonus", 0.0)),
            late_decode_penalty=float(sched_raw.get("late_decode_penalty", 0.0)),
            score_margin_for_preempt=float(sched_raw.get("score_margin_for_preempt", 0.0)),
            risk_kappa=float(sched_raw.get("risk_kappa", 5.0)),
            risk_scale=float(sched_raw.get("risk_scale", 3000.0)),
            uncertainty_boost=float(sched_raw.get("uncertainty_boost", 0.20)),
            first_token_guard=float(sched_raw.get("first_token_guard", 0.40)),
            slack_floor_ms=float(sched_raw.get("slack_floor_ms", 1.0)),
            preempt_risk_gap=float(sched_raw.get("preempt_risk_gap", 0.02)),
            preempt_first_token_only=bool(sched_raw.get("preempt_first_token_only", True)),
            allow_same_level_first_token_preempt=bool(sched_raw.get("allow_same_level_first_token_preempt", False)),
            preempt_progress_guard_quanta=int(sched_raw.get("preempt_progress_guard_quanta", 1)),
            dispatch_policy=str(sched_raw.get("dispatch_policy", "shared_potential")),
            deadline_weight=float(sched_raw.get("deadline_weight", 900.0)),
            pressure_weight=float(sched_raw.get("pressure_weight", 1400.0)),
            priority_weight=float(sched_raw.get("priority_weight", 1.0)),
        )
        self.scheduler = PriorityScheduler(sched_cfg)

        routing_raw = cfg.get("routing", {}).get("routing", cfg.get("routing", {}))
        self.router = LoadAwareRouter(
            num_experts=self.num_experts,
            top_k=self.top_k,
            enable_load_aware=bool(routing_raw.get("enable_load_aware", True)),
            lambda_=float(routing_raw.get("lambda", 1.0)),
            seed=self.seed,
            hotspot_experts=list(routing_raw.get("hotspot_experts", [0, 1])),
            hotspot_bias=float(routing_raw.get("hotspot_bias", 0.35)),
            request_affinity_strength=float(routing_raw.get("request_affinity_strength", 0.25)),
            temporal_locality_span=int(routing_raw.get("temporal_locality_span", 8)),
            safe_top_m=int(routing_raw.get("safe_top_m", 2)),
            max_reroute_margin=float(routing_raw.get("max_reroute_margin", 0.18)),
            min_risk_gain=float(routing_raw.get("min_risk_gain", 0.02)),
            risk_lambda_boost=float(routing_raw.get("risk_lambda_boost", 1.2)),
            use_safe_guard=bool(routing_raw.get("use_safe_guard", True)),
            reserve_groups=dict(routing_raw.get("reserve_groups", {}) or {}),
            enable_static_reserve=bool(routing_raw.get("enable_static_reserve", False)),
            reroute_policy=str(routing_raw.get("reroute_policy", "shared_potential")),
        )

        ablations = cfg.get("ablations", {})
        self.disable_priority_classifier = bool(ablations.get("disable_priority_classifier", False))
        self.disable_preemption = bool(ablations.get("disable_preemption", False))
        self.disable_load_aware_routing = bool(ablations.get("disable_load_aware_routing", False))
        self.variant_name = str(cfg.get("variant_name", "full"))
        self.deadline_only_mode = bool(ablations.get("deadline_only_mode", False)) or self.variant_name == "deadline_only"
        self.static_reserve_mode = bool(ablations.get("static_reserve_mode", False)) or self.variant_name == "static_reserve"
        if self.disable_load_aware_routing:
            self.router.enable_load_aware = False

        workload_cfg = cfg.get("workload", {}).get("workload", cfg.get("workload", {}))
        realtime_keywords = workload_cfg.get("realtime_keywords", [])
        model_path = str(workload_cfg.get("priority_model_path", "")).strip()
        if model_path and not Path(model_path).is_absolute():
            model_path = str((self.root_dir / model_path).resolve())
        self.classifier = PriorityClassifier(
            enabled=(not self.disable_priority_classifier),
            realtime_keywords=list(realtime_keywords),
            threshold_up=float(workload_cfg.get("threshold_up", 0.45)),
            threshold_down=float(workload_cfg.get("threshold_down", 0.30)),
            critical_up=float(workload_cfg.get("critical_up", 0.75)),
            critical_down=float(workload_cfg.get("critical_down", 0.60)),
            ema_alpha=float(workload_cfg.get("ema_alpha", 0.7)),
            model_path=model_path or None,
            uncertainty_lambda=float(workload_cfg.get("uncertainty_lambda", 0.20)),
        )

        self.expert_queues: List[Deque[ExpertWorkItem]] = [deque() for _ in range(self.num_experts)]
        self.requests: Dict[str, RequestState] = {}
        self._remaining_quanta_by_request: Dict[str, int] = {}
        self._expert_time_ms: List[float] = [0.0 for _ in range(self.num_experts)]
        self._current_item_by_expert: List[Optional[ExpertWorkItem]] = [None for _ in range(self.num_experts)]

        self.stats = EngineStats(
            started_at_wall=time.monotonic(),
            busy_time_ms_by_expert={e: 0.0 for e in range(self.num_experts)},
        )

        self._worker_tasks: List[asyncio.Task] = []
        self._expert_events: List[asyncio.Event] = [asyncio.Event() for _ in range(self.num_experts)]
        self._lock = asyncio.Lock()
        self._running = False

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._worker_tasks = [asyncio.create_task(self._expert_worker(e)) for e in range(self.num_experts)]

    async def stop(self) -> None:
        self._running = False
        for ev in self._expert_events:
            ev.set()
        for t in self._worker_tasks:
            t.cancel()
        for t in self._worker_tasks:
            try:
                await t
            except BaseException:
                pass
        self._worker_tasks = []
        await self.backend.close()

    async def reset(self) -> None:
        async with self._lock:
            self.expert_queues = [deque() for _ in range(self.num_experts)]
            self.requests = {}
            self._remaining_quanta_by_request = {}
            self._expert_time_ms = [0.0 for _ in range(self.num_experts)]
            self._current_item_by_expert = [None for _ in range(self.num_experts)]
            self.stats = EngineStats(
                started_at_wall=time.monotonic(),
                busy_time_ms_by_expert={e: 0.0 for e in range(self.num_experts)},
            )
            for ev in self._expert_events:
                ev.clear()

    def _signal_experts(self, experts: List[int]) -> None:
        for e in experts:
            self._expert_events[int(e)].set()

    def _logical_uptime_ms(self) -> float:
        if not self._expert_time_ms:
            return 0.0
        return max(self._expert_time_ms)

    def _load_state(self) -> Dict[int, float]:
        work_quanta = [sum(item.remaining_quanta for item in q) for q in self.expert_queues]
        m = max(work_quanta) if work_quanta else 1
        m = max(1, int(m))
        return {e: float(work_quanta[e]) / float(m) for e in range(self.num_experts)}

    def _add_remaining(self, request_id: str, quanta: int) -> None:
        self._remaining_quanta_by_request[request_id] = int(self._remaining_quanta_by_request.get(request_id, 0) + quanta)

    def _sub_remaining(self, request_id: str, quanta: int) -> None:
        self._remaining_quanta_by_request[request_id] = int(self._remaining_quanta_by_request.get(request_id, 0) - quanta)
        if self._remaining_quanta_by_request.get(request_id, 0) <= 0:
            self._remaining_quanta_by_request.pop(request_id, None)

    def _remaining_work_ms_est(self, request_id: str) -> float:
        q = int(self._remaining_quanta_by_request.get(request_id, 0))
        return float(q) * self.quantum_ms

    def _estimate_request_own_remaining_ms(self, rs: RequestState, stage: str, token_index: int) -> float:
        prefill_unit_ms = max(self.prefill_cost_ms_per_token, self.prefill_non_preemptive_chunk_ms) if self.prefill_non_preemptive_chunk_ms > 0 else self.prefill_cost_ms_per_token
        decode_unit_ms = max(self.decode_cost_ms_per_token, self.decode_non_preemptive_chunk_ms)
        prefill_ms = float(rs.input_tokens_est) * prefill_unit_ms if stage == "prefill" else 0.0
        generated = max(0, int(token_index)) if stage == "decode" else int(rs.tokens_generated)
        decode_left = max(0, int(rs.max_new_tokens) - generated)
        decode_ms = float(decode_left) * decode_unit_ms
        return max(1.0, prefill_ms + decode_ms)

    def _request_completion_potential(self, rs: RequestState, now_ms: float, stage: str, token_index: int) -> float:
        tmp = ExpertWorkItem(
            expert_id=0,
            request_id=rs.request_id,
            stage=stage,
            token_index=int(token_index),
            remaining_quanta=1,
            created_time_ms=float(now_ms),
            priority_level=int(rs.priority_level),
            priority_score=float(rs.priority_score),
            criticality_prior=float(rs.criticality_prior),
            priority_uncertainty=float(rs.priority_uncertainty),
            internal_slo_ms=int(rs.internal_slo_ms),
            request_submit_time_ms=float(rs.submit_time_ms),
            request_input_tokens_est=int(rs.input_tokens_est),
        )
        rem_ms = self._estimate_request_own_remaining_ms(rs, stage=stage, token_index=token_index)
        return self.scheduler.completion_potential(tmp, now_ms=now_ms, remaining_work_ms_est=rem_ms)

    def _request_deadline_risk(self, rs: RequestState, now_ms: float, stage: str, token_index: int) -> float:
        # Alias kept for compatibility with existing scripts and log readers.
        return self._request_completion_potential(rs=rs, now_ms=now_ms, stage=stage, token_index=token_index)

    def _predict_ttft_extra_ms(self, expert_id: int, current: ExpertWorkItem, candidate: ExpertWorkItem) -> float:
        if candidate.request_id == current.request_id:
            return 0.0
        queue = self.expert_queues[expert_id]
        ahead_quanta = float(current.remaining_quanta)
        for item in queue:
            if item is current:
                continue
            if item.created_time_ms > self._expert_time_ms[expert_id] + 1e-9:
                continue
            if item.request_id == candidate.request_id:
                continue
            if item.priority_level >= candidate.priority_level:
                ahead_quanta += min(float(item.remaining_quanta), 2.0)
        if candidate.stage == "prefill" or (candidate.stage == "decode" and candidate.token_index == 0):
            ahead_quanta *= 1.25
        return ahead_quanta * self.quantum_ms

    def _route_experts(self, rs: RequestState, stage: str, token_index: int, ready_time_ms: float) -> List[int]:
        load = self._load_state()
        completion_potential = self._request_completion_potential(rs, now_ms=ready_time_ms, stage=stage, token_index=token_index)
        meta = dict(rs.meta or {})
        route = self.router.route(
            request_id=rs.request_id,
            stage=stage,
            token_index=token_index,
            load=load,
            completion_potential=completion_potential,
            deadline_risk=completion_potential,
            priority_level=rs.priority_level,
            task_family=str(meta.get("task_family", "unknown")),
            source=str(meta.get("source", "unknown")),
        )
        self.stats.route_decisions += 1
        self.stats.route_eval_calls += 1
        self.stats.route_eval_ns_total += int(route.eval_ns)
        self.stats.route_safe_pool_total += int(route.safe_pool_size)
        self.stats.route_feasible_total += int(route.feasible_count)
        self.stats.route_effective_lambda_sum += float(route.effective_lambda)
        if route.changed_by_load:
            self.stats.load_changed_routes += 1
            rs.route_changed_count += 1
        if route.blocked_by_safety:
            self.stats.safe_guard_blocked_routes += 1
            rs.route_blocked_count += 1
        self.stats.route_regret_sum += float(route.route_regret)
        self.stats.route_risk_saved_sum += float(route.risk_saved)
        self.stats.semantic_selected_sum += float(route.semantic_selected)
        self.stats.semantic_best_sum += float(route.semantic_best)
        self.stats.semantic_count += 1
        rs.route_regret_sum += float(route.route_regret)
        rs.semantic_selected_sum += float(route.semantic_selected)
        rs.semantic_best_sum += float(route.semantic_best)
        rs.semantic_count += 1
        return route.experts

    def _make_internal_slo_ms(self, external_slo_ms: int) -> int:
        if self.deadline_only_mode:
            return int(external_slo_ms)
        if self.disable_priority_classifier:
            return int(self.scheduler.cfg.neutral_internal_deadline_ms)
        return int(external_slo_ms)

    async def submit_request(
        self,
        request_id: str,
        prompt: str,
        meta: Dict[str, Any],
        max_new_tokens: int,
        slo_ms: int,
        y_true: Optional[str] = None,
    ) -> RequestState:
        if request_id in self.requests:
            raise ValueError(f"Duplicate request_id: {request_id}")

        await self.start()

        prompt = str(prompt)
        meta = dict(meta or {})
        submit_time_ms = float(meta.get("trace_arrival_ms", self._logical_uptime_ms()))
        input_tokens_est = int(await self.backend.estimate_input_tokens(prompt))
        ttft_target_ms = int(meta.get("ttft_target_ms", 0) or 0)
        plant_runtime_ms_ref = int(meta.get("plant_runtime_ms_ref", 0) or 0)

        if self.disable_priority_classifier:
            priority_level = 1
            priority_score = 0.0
            criticality_label = "background"
            criticality_prior = 1.0 if self.deadline_only_mode else 0.0
            priority_uncertainty = 0.0
            priority_probs = {"background": 1.0, "important": 0.0, "critical": 0.0}
        else:
            dec = self.classifier.predict(
                prompt,
                meta,
                slo_ms=int(slo_ms),
                max_new_tokens=int(max_new_tokens),
                input_tokens_est=int(input_tokens_est),
                ttft_target_ms=int(ttft_target_ms),
                plant_runtime_ms_ref=int(plant_runtime_ms_ref),
            )
            priority_level = int(dec.priority_level)
            priority_score = float(dec.score)
            criticality_label = str(dec.criticality_label)
            criticality_prior = float(dec.criticality_prior)
            priority_uncertainty = float(dec.uncertainty)
            priority_probs = dict(dec.probs or {})

        rs = RequestState(
            request_id=request_id,
            prompt=prompt,
            meta=meta,
            max_new_tokens=int(max_new_tokens),
            slo_ms=int(slo_ms),
            internal_slo_ms=self._make_internal_slo_ms(int(slo_ms)),
            y_true=y_true,
            criticality_ref=str(meta.get("criticality_ref", "") or "") or None,
            submit_time_ms=submit_time_ms,
            priority_level=priority_level,
            priority_score=priority_score,
            criticality_label=criticality_label,
            criticality_prior=criticality_prior,
            priority_uncertainty=priority_uncertainty,
            priority_probs=priority_probs,
            output_queue=asyncio.Queue(),
            input_tokens_est=input_tokens_est,
            ttft_target_ms=ttft_target_ms,
            plant_runtime_ms_ref=plant_runtime_ms_ref,
        )

        async with self._lock:
            self.requests[request_id] = rs
            self._enqueue_prefill(rs, ready_time_ms=submit_time_ms)

        return rs

    def _enqueue_prefill(self, rs: RequestState, ready_time_ms: float) -> None:
        prefill_unit_ms = max(self.prefill_cost_ms_per_token, self.prefill_non_preemptive_chunk_ms) if self.prefill_non_preemptive_chunk_ms > 0 else self.prefill_cost_ms_per_token
        prefill_ms = float(rs.input_tokens_est) * prefill_unit_ms
        total_quanta = max(1, _ceil_div(prefill_ms, self.quantum_ms))
        per = max(1, _ceil_div(total_quanta, self.top_k))

        experts = self._route_experts(rs, stage="prefill", token_index=0, ready_time_ms=ready_time_ms)
        rs.stage = "prefill"
        rs.barrier = Barrier(
            request_id=rs.request_id,
            stage="prefill",
            token_index=-1,
            pending=len(experts),
            created_time_ms=float(ready_time_ms),
        )

        for e in experts:
            item = ExpertWorkItem(
                expert_id=int(e),
                request_id=rs.request_id,
                stage="prefill",
                token_index=-1,
                remaining_quanta=int(per),
                created_time_ms=float(ready_time_ms),
                priority_level=int(rs.priority_level),
                priority_score=float(rs.priority_score),
                criticality_prior=float(rs.criticality_prior),
                priority_uncertainty=float(rs.priority_uncertainty),
                internal_slo_ms=int(rs.internal_slo_ms),
                request_submit_time_ms=float(rs.submit_time_ms),
                request_input_tokens_est=int(rs.input_tokens_est),
            )
            self.expert_queues[e].append(item)
            self._add_remaining(rs.request_id, item.remaining_quanta)
        self._signal_experts(experts)

    def _enqueue_decode_token(self, rs: RequestState, token_index: int, ready_time_ms: float) -> None:
        decode_ms = max(self.decode_cost_ms_per_token, self.decode_non_preemptive_chunk_ms)
        total_quanta = max(1, _ceil_div(decode_ms, self.quantum_ms))
        per = max(1, _ceil_div(total_quanta, self.top_k))

        experts = self._route_experts(rs, stage="decode", token_index=token_index, ready_time_ms=ready_time_ms)
        rs.stage = "decode"
        rs.barrier = Barrier(
            request_id=rs.request_id,
            stage="decode",
            token_index=int(token_index),
            pending=len(experts),
            created_time_ms=float(ready_time_ms),
        )

        for e in experts:
            item = ExpertWorkItem(
                expert_id=int(e),
                request_id=rs.request_id,
                stage="decode",
                token_index=int(token_index),
                remaining_quanta=int(per),
                created_time_ms=float(ready_time_ms),
                priority_level=int(rs.priority_level),
                priority_score=float(rs.priority_score),
                criticality_prior=float(rs.criticality_prior),
                priority_uncertainty=float(rs.priority_uncertainty),
                internal_slo_ms=int(rs.internal_slo_ms),
                request_submit_time_ms=float(rs.submit_time_ms),
                request_input_tokens_est=int(rs.input_tokens_est),
            )
            self.expert_queues[e].append(item)
            self._add_remaining(rs.request_id, item.remaining_quanta)
        self._signal_experts(experts)

    def _on_barrier_complete_locked(self, rs: RequestState, barrier: Barrier) -> Tuple[List[Dict[str, Any]], bool]:
        if barrier.stage == "prefill":
            self._enqueue_decode_token(rs, token_index=0, ready_time_ms=barrier.latest_completion_time_ms)
            return [], False

        events: List[Dict[str, Any]] = []
        token_time_ms = float(barrier.latest_completion_time_ms)
        token_str = f"tok{rs.tokens_generated}"
        rs.tokens_generated += 1
        self.stats.completed_tokens += 1

        if rs.tokens_generated == 1:
            rs.mark_first_token(token_time_ms)

        events.append({
            "event": "token",
            "request_id": rs.request_id,
            "token": token_str,
            "token_index": int(rs.tokens_generated - 1),
            "sim_time_ms": token_time_ms,
        })

        if rs.tokens_generated >= rs.max_new_tokens:
            rs.mark_done(token_time_ms)
            self.stats.completed_requests += 1
            quality_score = rs.task_quality_score()
            semantic_fidelity_avg = float(rs.semantic_selected_sum) / float(rs.semantic_count) if rs.semantic_count > 0 else 1.0
            semantic_best_avg = float(rs.semantic_best_sum) / float(rs.semantic_count) if rs.semantic_count > 0 else 1.0
            semantic_regret_avg = max(0.0, semantic_best_avg - semantic_fidelity_avg)
            events.append({
                "event": "done",
                "request_id": rs.request_id,
                "sim_time_ms": token_time_ms,
                "task_quality_score": quality_score,
                "task_quality_ok": bool(quality_score >= 0.92),
                "semantic_fidelity_avg": semantic_fidelity_avg,
                "semantic_best_avg": semantic_best_avg,
                "semantic_regret_avg": semantic_regret_avg,
                "route_changed_count": int(rs.route_changed_count),
                "route_blocked_count": int(rs.route_blocked_count),
                "route_regret_sum": float(rs.route_regret_sum),
                "criticality_label_pred": str(rs.criticality_label),
                "criticality_ref": str(rs.criticality_ref) if rs.criticality_ref is not None else None,
                "priority_probs": dict(rs.priority_probs or {}),
            })
            return events, True

        self._enqueue_decode_token(rs, token_index=rs.tokens_generated, ready_time_ms=token_time_ms)
        return events, False

    async def _emit_events(self, rs: RequestState, events: List[Dict[str, Any]], request_done: bool) -> None:
        for ev in events:
            await rs.output_queue.put(ev)
        if request_done:
            await rs.output_queue.put(None)

    def _request_remaining_map(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for rid, rs in self.requests.items():
            if rs.stage == "done":
                continue
            stage = rs.stage
            token_index = rs.tokens_generated if stage == "decode" else 0
            out[rid] = self._estimate_request_own_remaining_ms(rs, stage=stage, token_index=token_index)
        return out

    async def _expert_worker(self, expert_id: int) -> None:
        ev = self._expert_events[expert_id]
        while self._running:
            await ev.wait()
            if not self._running:
                break
            emit_rs: Optional[RequestState] = None
            emit_events: List[Dict[str, Any]] = []
            request_done = False

            async with self._lock:
                queue = self.expert_queues[expert_id]
                if not queue:
                    ev.clear()
                    self._current_item_by_expert[expert_id] = None
                else:
                    now_ms = self._expert_time_ms[expert_id]
                    min_ready_ms = min(item.created_time_ms for item in queue)
                    if min_ready_ms > now_ms:
                        now_ms = min_ready_ms
                        self._expert_time_ms[expert_id] = now_ms

                    runnable = [item for item in queue if item.created_time_ms <= now_ms + 1e-9]
                    if not runnable:
                        ev.clear()
                        self._current_item_by_expert[expert_id] = None
                    else:
                        remaining_ms = self._request_remaining_map()
                        schedule_t0 = time.perf_counter_ns()
                        choice = self.scheduler.choose_best(runnable, remaining_ms, now_ms=now_ms)
                        self.stats.schedule_eval_ns_total += int(time.perf_counter_ns() - schedule_t0)
                        self.stats.schedule_eval_calls += 1
                        self.stats.schedule_candidates_total += len(runnable)
                        if choice is None:
                            ev.clear()
                            self._current_item_by_expert[expert_id] = None
                        else:
                            candidate, candidate_score, candidate_risk = choice
                            current = self._current_item_by_expert[expert_id]
                            if current is not None and current not in queue:
                                current = None
                                self._current_item_by_expert[expert_id] = None

                            item = candidate
                            if self.disable_preemption:
                                if current is not None:
                                    item = current
                                self._current_item_by_expert[expert_id] = item
                            else:
                                if current is not None and current is not candidate:
                                    current_score, current_risk = self.scheduler.score(
                                        current,
                                        now_ms=now_ms,
                                        remaining_work_ms_est=remaining_ms.get(current.request_id, self.quantum_ms),
                                    )
                                    predicted = self._predict_ttft_extra_ms(expert_id, current=current, candidate=candidate)
                                    if self.scheduler.should_preempt(
                                        current=current,
                                        candidate=candidate,
                                        predicted_ttft_extra_ms=predicted,
                                        current_score=current_score,
                                        candidate_score=candidate_score,
                                        current_risk=current_risk,
                                        candidate_risk=candidate_risk,
                                    ):
                                        self.stats.preemption_count += 1
                                        item = candidate
                                    else:
                                        item = current
                                self._current_item_by_expert[expert_id] = item

                            start_ms = max(self._expert_time_ms[expert_id], item.created_time_ms)
                            finish_ms = start_ms + self.quantum_ms
                            self._expert_time_ms[expert_id] = finish_ms
                            self.stats.busy_time_ms_by_expert[expert_id] = self.stats.busy_time_ms_by_expert.get(expert_id, 0.0) + self.quantum_ms
                            self.stats.total_scheduled_quanta += 1

                            item.remaining_quanta -= 1
                            item.last_scheduled_time_ms = finish_ms
                            self._sub_remaining(item.request_id, 1)

                            if item.remaining_quanta <= 0:
                                try:
                                    queue.remove(item)
                                except ValueError:
                                    pass
                                if self._current_item_by_expert[expert_id] is item:
                                    self._current_item_by_expert[expert_id] = None
                                rs = self.requests.get(item.request_id)
                                if rs is not None and rs.barrier is not None:
                                    done = rs.barrier.done_one(finish_ms)
                                    if done:
                                        barrier = rs.barrier
                                        rs.barrier = None
                                        emit_rs = rs
                                        emit_events, request_done = self._on_barrier_complete_locked(rs, barrier)
                            else:
                                self._current_item_by_expert[expert_id] = item

                            if not queue:
                                ev.clear()

            if emit_rs is not None and emit_events:
                await self._emit_events(emit_rs, emit_events, request_done)
            await asyncio.sleep(0)

    def get_stats(self) -> Dict[str, Any]:
        route_decisions = float(self.stats.route_decisions)
        mean_route_regret = float(self.stats.route_regret_sum) / route_decisions if route_decisions > 0 else 0.0
        mean_route_risk_saved = float(self.stats.route_risk_saved_sum) / route_decisions if route_decisions > 0 else 0.0
        mean_semantic_fidelity = float(self.stats.semantic_selected_sum) / float(self.stats.semantic_best_sum) if self.stats.semantic_best_sum > 1e-9 else 1.0
        mean_schedule_eval_us = (float(self.stats.schedule_eval_ns_total) / float(self.stats.schedule_eval_calls) / 1000.0) if self.stats.schedule_eval_calls > 0 else 0.0
        mean_route_eval_us = (float(self.stats.route_eval_ns_total) / float(self.stats.route_eval_calls) / 1000.0) if self.stats.route_eval_calls > 0 else 0.0
        mean_dispatch_candidates = float(self.stats.schedule_candidates_total) / float(self.stats.schedule_eval_calls) if self.stats.schedule_eval_calls > 0 else 0.0
        mean_route_safe_pool = float(self.stats.route_safe_pool_total) / float(self.stats.route_eval_calls) if self.stats.route_eval_calls > 0 else 0.0
        mean_route_feasible = float(self.stats.route_feasible_total) / float(self.stats.route_eval_calls) if self.stats.route_eval_calls > 0 else 0.0
        mean_route_effective_lambda = float(self.stats.route_effective_lambda_sum) / float(self.stats.route_eval_calls) if self.stats.route_eval_calls > 0 else 0.0
        effective_reroute_policy = "none" if not self.router.enable_load_aware else str(self.router.reroute_policy)
        return {
            "variant_name": self.variant_name,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "quantum_ms": self.quantum_ms,
            "prefill_non_preemptive_chunk_ms": self.prefill_non_preemptive_chunk_ms,
            "decode_non_preemptive_chunk_ms": self.decode_non_preemptive_chunk_ms,
            "dispatch_policy": str(self.scheduler.cfg.dispatch_policy),
            "reroute_policy": effective_reroute_policy,
            "ablations": {
                "disable_priority_classifier": self.disable_priority_classifier,
                "disable_preemption": self.disable_preemption,
                "disable_load_aware_routing": self.disable_load_aware_routing,
            },
            "wall_uptime_ms": self.stats.wall_uptime_ms(),
            "sim_uptime_ms": self._logical_uptime_ms(),
            "busy_time_ms_by_expert": dict(self.stats.busy_time_ms_by_expert),
            "total_scheduled_quanta": self.stats.total_scheduled_quanta,
            "completed_requests": self.stats.completed_requests,
            "completed_tokens": self.stats.completed_tokens,
            "preemption_count": self.stats.preemption_count,
            "route_decisions": self.stats.route_decisions,
            "load_changed_routes": self.stats.load_changed_routes,
            "safe_guard_blocked_routes": self.stats.safe_guard_blocked_routes,
            "mean_route_regret": mean_route_regret,
            "mean_route_risk_saved": mean_route_risk_saved,
            "mean_semantic_fidelity": mean_semantic_fidelity,
            "mean_schedule_eval_us": mean_schedule_eval_us,
            "mean_route_eval_us": mean_route_eval_us,
            "mean_dispatch_candidates": mean_dispatch_candidates,
            "mean_route_safe_pool": mean_route_safe_pool,
            "mean_route_feasible": mean_route_feasible,
            "mean_route_effective_lambda": mean_route_effective_lambda,
            "queue_lens": {e: len(self.expert_queues[e]) for e in range(self.num_experts)},
            "queue_work_quanta": {e: int(sum(item.remaining_quanta for item in self.expert_queues[e])) for e in range(self.num_experts)},
            "expert_time_ms": {e: self._expert_time_ms[e] for e in range(self.num_experts)},
            "inflight_requests": len([r for r in self.requests.values() if r.stage != "done"]),
        }
