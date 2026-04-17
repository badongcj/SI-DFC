from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .expert_utilization import expert_utilization
from .jcr import job_completion_rate
from .tat import tat_ms
from .throughput import throughput_rps
from .ttft import ttft_ms

KNOWN_VARIANTS = [
    "dense_fcfs",
    "dense_priority",
    "moe_fcfs",
    "moe_priority",
    "moe_loadaware",
    "qllm_like",
    "full",
    "no_prio",
    "no_preempt",
    "no_load",
    "unsafe_route",
]


def _iter_inputs(path: str) -> List[Path]:
    p = Path(path)
    if p.is_dir():
        return sorted([x for x in p.rglob("*.jsonl") if x.is_file()])
    if p.is_file():
        return [p]
    raise FileNotFoundError(path)


def _percentiles(xs: List[float], ps: List[float]) -> Dict[str, float]:
    if not xs:
        return {f"p{int(p)}": float("nan") for p in ps}
    arr = np.asarray(xs, dtype=float)
    return {f"p{int(p)}": float(np.percentile(arr, p)) for p in ps}


def _read_raw(path: Path) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    reqs: List[Dict[str, Any]] = []
    stats: Optional[Dict[str, Any]] = None
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("record_type") == "server_stats":
                stats = obj.get("stats", obj)
            elif obj.get("record_type") == "request":
                reqs.append(obj)
    return reqs, stats


def _variant_from_path(path: Path) -> str:
    parts = [p for p in path.parts if p]
    for name in KNOWN_VARIANTS:
        if name in parts:
            return name
    return path.parent.name


def _pick_variant(reqs: List[Dict[str, Any]], path: Path) -> str:
    for r in reqs:
        v = str(r.get("variant", "")).strip()
        if v:
            return v
    return _variant_from_path(path)


def _time_fields_ms(r: Dict[str, Any]) -> Tuple[float, Optional[float], Optional[float]]:
    sim_submit = r.get("submit_time_ms_sim", None)
    sim_first = r.get("first_token_time_ms_sim", None)
    sim_end = r.get("end_time_ms_sim", None)
    if sim_submit is not None:
        return float(sim_submit), float(sim_first) if sim_first is not None else None, float(sim_end) if sim_end is not None else None
    submit = float(r["submit_time_wall"])
    first = r.get("first_token_time_wall", None)
    end = r.get("end_time_wall", None)
    return submit * 1000.0, float(first) * 1000.0 if first is not None else None, float(end) * 1000.0 if end is not None else None


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


class _PointAccumulator:
    def __init__(self, variant: str, qps: Any) -> None:
        self.variant = variant
        self.qps = qps
        self.files: List[str] = []
        self.n_runs = 0
        self.ttfts_all: List[float] = []
        self.tats_all: List[float] = []
        self.slos_all: List[int] = []
        self.ttfts_hi: List[float] = []
        self.tats_hi: List[float] = []
        self.slos_hi: List[int] = []
        self.ttfts_lo: List[float] = []
        self.tats_lo: List[float] = []
        self.slos_lo: List[int] = []
        self.n_submitted = 0
        self.n_ok = 0
        self.n_first_token = 0
        self.n_completed = 0
        self.completed_in_window = 0
        self.stable_window_ms_total = 0.0
        self.warmup_ms_values: List[int] = []
        self.trace_duration_ms_values: List[int] = []
        self.util_maps: List[Dict[int, float]] = []
        self.util_means: List[float] = []
        self.util_cvs: List[float] = []
        self.preemption_count_total = 0
        self.route_decisions_total = 0
        self.load_changed_routes_total = 0
        self.safe_guard_blocked_routes_total = 0
        self.route_regret_weighted_sum = 0.0
        self.route_risk_saved_weighted_sum = 0.0

    def add_file(self, path: Path, reqs: List[Dict[str, Any]], stats: Optional[Dict[str, Any]]) -> None:
        if not reqs:
            return
        self.files.append(str(path))
        self.n_runs += 1
        warmup_ms = int(reqs[0].get("warmup_ms", 0) or 0)
        duration_ms = int(reqs[0].get("trace_duration_ms", 0) or 0)
        self.warmup_ms_values.append(warmup_ms)
        self.trace_duration_ms_values.append(duration_ms)
        stable_window_ms = float(max(duration_ms - warmup_ms, 1)) if duration_ms > warmup_ms else 1.0
        self.stable_window_ms_total += stable_window_ms
        stable_all = [r for r in reqs if int(r.get("trace_arrival_ms", 0) or 0) >= warmup_ms]
        if not stable_all:
            stable_all = list(reqs)
        stable_ok = [r for r in stable_all if r.get("status") == "ok"]
        self.n_submitted += len(stable_all)
        self.n_ok += len(stable_ok)
        for r in stable_ok:
            submit_ms, first_ms, end_ms = _time_fields_ms(r)
            slo = int(r.get("slo_ms", 0) or 0)
            tt = ttft_ms(submit_ms / 1000.0, first_ms / 1000.0 if first_ms is not None else None)
            ta = tat_ms(submit_ms / 1000.0, end_ms / 1000.0) if end_ms is not None else None
            if first_ms is not None:
                self.n_first_token += 1
            if end_ms is not None:
                self.n_completed += 1
                if warmup_ms <= end_ms <= duration_ms:
                    self.completed_in_window += 1
            if tt is not None:
                self.ttfts_all.append(tt)
            if ta is not None:
                self.tats_all.append(ta)
                self.slos_all.append(slo)
            is_hi = str(r.get("y_true")) == "realtime"
            if is_hi:
                if tt is not None:
                    self.ttfts_hi.append(tt)
                if ta is not None:
                    self.tats_hi.append(ta)
                    self.slos_hi.append(slo)
            else:
                if tt is not None:
                    self.ttfts_lo.append(tt)
                if ta is not None:
                    self.tats_lo.append(ta)
                    self.slos_lo.append(slo)
        if stats is not None:
            util_map, util_mean, util_cv = expert_utilization(stats)
            if util_map:
                self.util_maps.append(util_map)
                self.util_means.append(util_mean)
                self.util_cvs.append(util_cv)
            preempt = int(stats.get("preemption_count", 0) or 0)
            route_decisions = int(stats.get("route_decisions", 0) or 0)
            changed = int(stats.get("load_changed_routes", 0) or 0)
            blocked = int(stats.get("safe_guard_blocked_routes", 0) or 0)
            mean_regret = _safe_float(stats.get("mean_route_regret", 0.0), 0.0)
            mean_saved = _safe_float(stats.get("mean_route_risk_saved", 0.0), 0.0)
            self.preemption_count_total += preempt
            self.route_decisions_total += route_decisions
            self.load_changed_routes_total += changed
            self.safe_guard_blocked_routes_total += blocked
            self.route_regret_weighted_sum += mean_regret * float(route_decisions)
            self.route_risk_saved_weighted_sum += mean_saved * float(route_decisions)

    def finalize(self) -> Dict[str, Any]:
        util_agg: Dict[int, float] = {}
        if self.util_maps:
            keys = sorted({int(k) for mp in self.util_maps for k in mp.keys()})
            for k in keys:
                util_agg[int(k)] = float(np.mean([float(mp.get(k, 0.0)) for mp in self.util_maps]))
        util_mean = float(np.mean(self.util_means)) if self.util_means else 0.0
        util_cv = float(np.mean(self.util_cvs)) if self.util_cvs else 0.0
        rd_total = self.route_decisions_total
        return {
            "n_runs": int(self.n_runs),
            "n_requests": int(self.n_ok),
            "n_submitted": int(self.n_submitted),
            "n_first_token": int(self.n_first_token),
            "n_completed": int(self.n_completed),
            "first_token_coverage": float(self.n_first_token) / float(self.n_submitted) if self.n_submitted > 0 else 0.0,
            "completion_coverage": float(self.n_completed) / float(self.n_submitted) if self.n_submitted > 0 else 0.0,
            "warmup_ms": int(round(np.mean(self.warmup_ms_values))) if self.warmup_ms_values else 0,
            "trace_duration_ms": int(round(np.mean(self.trace_duration_ms_values))) if self.trace_duration_ms_values else 0,
            "stable_window_ms": float(self.stable_window_ms_total),
            "completed_in_window": int(self.completed_in_window),
            "throughput_rps": throughput_rps(self.completed_in_window, self.stable_window_ms_total),
            "jcr_all": job_completion_rate(self.tats_all, self.slos_all),
            "jcr_hi": job_completion_rate(self.tats_hi, self.slos_hi) if self.tats_hi else 0.0,
            "jcr_lo": job_completion_rate(self.tats_lo, self.slos_lo) if self.tats_lo else 0.0,
            "ttft_ms_all": _percentiles(self.ttfts_all, [50, 95, 99]),
            "tat_ms_all": _percentiles(self.tats_all, [50, 95, 99]),
            "ttft_ms_hi": _percentiles(self.ttfts_hi, [50, 95, 99]),
            "tat_ms_hi": _percentiles(self.tats_hi, [50, 95, 99]),
            "ttft_ms_lo": _percentiles(self.ttfts_lo, [50, 95, 99]),
            "tat_ms_lo": _percentiles(self.tats_lo, [50, 95, 99]),
            "expert_utilization": util_agg,
            "expert_util_mean": util_mean,
            "expert_util_cv": util_cv,
            "preemption_count_total": int(self.preemption_count_total),
            "preemption_count": float(self.preemption_count_total) / float(self.n_runs) if self.n_runs > 0 else 0.0,
            "route_decisions": int(rd_total),
            "load_changed_routes": int(self.load_changed_routes_total),
            "load_changed_route_ratio": float(self.load_changed_routes_total) / float(rd_total) if rd_total > 0 else 0.0,
            "safe_guard_blocked_routes": int(self.safe_guard_blocked_routes_total),
            "safe_guard_block_ratio": float(self.safe_guard_blocked_routes_total) / float(rd_total) if rd_total > 0 else 0.0,
            "mean_route_regret": self.route_regret_weighted_sum / float(rd_total) if rd_total > 0 else 0.0,
            "mean_route_risk_saved": self.route_risk_saved_weighted_sum / float(rd_total) if rd_total > 0 else 0.0,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    inputs = _iter_inputs(args.input)
    points: Dict[Tuple[str, str], _PointAccumulator] = {}
    for fp in inputs:
        reqs, stats = _read_raw(fp)
        if not reqs:
            continue
        variant = _pick_variant(reqs, fp)
        qps = reqs[0].get("qps", None)
        key = (variant, str(qps))
        points.setdefault(key, _PointAccumulator(variant, qps)).add_file(fp, reqs, stats)
    out_obj: Dict[str, Any] = {"points": []}
    for key in sorted(points.keys(), key=lambda x: (x[0], float("inf") if x[1] == "None" else float(x[1]))):
        acc = points[key]
        if acc.n_submitted <= 0:
            continue
        out_obj["points"].append({"variant": acc.variant, "qps": acc.qps, "files": acc.files, "summary": acc.finalize()})
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote metrics to {out_path}")


if __name__ == "__main__":
    main()
