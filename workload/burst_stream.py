from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List

from server.config_utils import load_experiment_config
from .mixed_stream import PRIORITY_TO_CRIT, _load_hidden_labels, _load_visible_dataset, _poisson_arrivals, _sample_float_from_range, _sample_from_range, _truncate_prompt


def _build_record(row: Dict[str, Any], hidden: Dict[str, Any], *, request_id: str, arrival_ms: int, duration_s: float, warmup_s: float, seed: int, qps: float, rng: random.Random) -> Dict[str, Any]:
    prompt = _truncate_prompt(str(row.get("prompt", "")), max_chars=3072 * 3)
    y_true = str(hidden.get("y_true", row.get("y_true", "non_realtime")))
    binary_ref = int(hidden.get("binary_ref", 1 if y_true == "realtime" else 0))
    priority_ref = int(hidden.get("priority_ref", 2 if y_true == "realtime" else 1))
    criticality_ref = PRIORITY_TO_CRIT.get(priority_ref, "background")
    is_rt = y_true == "realtime"
    max_new = _sample_from_range(rng, row.get("max_new_tokens_range"), 48 if is_rt else 96, 120 if is_rt else 260)
    slo_ms = _sample_from_range(rng, row.get("slo_ms_range"), 5200 if is_rt else 18000, 5200 if is_rt else 18000)
    ttft_target_ms = _sample_from_range(rng, row.get("ttft_target_ms_range"), 600 if is_rt else 1600, 900 if is_rt else 2500)
    plant_runtime_ms_ref = _sample_from_range(rng, row.get("plant_runtime_ms_range"), 1 if is_rt else 3000, 10 if is_rt else 10000)
    sim_runtime_scale = _sample_float_from_range(rng, row.get("sim_runtime_scale_range"), 0.95 if is_rt else 1.02, 1.08 if is_rt else 1.18)
    meta = dict(row.get("meta", {}) or {})
    meta.setdefault("task_family", row.get("task_family", "unknown"))
    return {
        "request_id": request_id,
        "source_id": row.get("id"),
        "task_family": row.get("task_family", meta.get("task_family", "unknown")),
        "arrival_ms": int(arrival_ms),
        "trace_arrival_ms": int(arrival_ms),
        "trace_duration_ms": int(round(duration_s * 1000.0)),
        "warmup_ms": int(round(warmup_s * 1000.0)),
        "prompt": prompt,
        "max_new_tokens": int(max_new),
        "slo_ms": int(slo_ms),
        "ttft_target_ms": int(ttft_target_ms),
        "plant_runtime_ms_ref": int(plant_runtime_ms_ref),
        "sim_runtime_scale": float(sim_runtime_scale),
        "y_true": y_true,
        "binary_ref": binary_ref,
        "priority_ref": priority_ref,
        "criticality_ref": criticality_ref,
        "meta": meta,
        "qps": qps,
        "seed": seed,
        "input_tokens_est": int(row.get("input_tokens_est", 0) or 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--qps", type=float, default=None)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_experiment_config(args.config)
    paths_cfg = cfg.get("paths", {})
    dataset_path = str(paths_cfg.get("dataset_path", "data/industrial_requests_visible.jsonl"))
    hidden_labels_path = str(paths_cfg.get("hidden_labels_path", "")).strip() or None
    rows = _load_visible_dataset(dataset_path)
    hidden_by_id = _load_hidden_labels(hidden_labels_path)
    load_cfg = cfg.get("load", {})
    burst_cfg = cfg.get("burst", {})
    qps = float(args.qps if args.qps is not None else burst_cfg.get("base_qps", load_cfg.get("qps", load_cfg.get("qps_list", [0.5])[0])))
    duration_s = float(args.duration if args.duration is not None else load_cfg.get("duration_s", 120))
    seed = int(args.seed if args.seed is not None else cfg.get("server", {}).get("seed", 42))
    warmup_s = float(load_cfg.get("warmup_s", 15.0))
    rng = random.Random(seed)
    base_arrivals = _poisson_arrivals(rng, qps=qps, duration_s=duration_s)
    interval_s = float(burst_cfg.get("interval_s", 20.0))
    burst_size = int(burst_cfg.get("size", 6))
    span_ms = int(round(float(burst_cfg.get("span_s", 1.0)) * 1000.0))
    start_s = float(burst_cfg.get("start_s", warmup_s + 5.0))
    critical_rows = [r for r in rows if PRIORITY_TO_CRIT.get(int(hidden_by_id.get(str(r.get("id")), {}).get("priority_ref", 1)), "background") == "critical"] or list(rows)
    out_records: List[Dict[str, Any]] = []
    for i, a_ms in enumerate(base_arrivals):
        row = rows[rng.randrange(0, len(rows))]
        hid = hidden_by_id.get(str(row.get("id")), {})
        rec = _build_record(row, hid, request_id=f"base{i}", arrival_ms=int(a_ms), duration_s=duration_s, warmup_s=warmup_s, seed=seed, qps=qps, rng=rng)
        rec["burst_tag"] = "base"
        out_records.append(rec)
    t = float(start_s); burst_idx = 0
    while t < duration_s:
        base_ms = int(round(t * 1000.0))
        for k in range(burst_size):
            row = critical_rows[(burst_idx * burst_size + k) % len(critical_rows)]
            hid = hidden_by_id.get(str(row.get("id")), {})
            jitter = rng.randint(0, max(1, span_ms))
            rec = _build_record(row, hid, request_id=f"burst{burst_idx}_{k}", arrival_ms=base_ms + jitter, duration_s=duration_s, warmup_s=warmup_s, seed=seed, qps=qps, rng=rng)
            rec["burst_tag"] = "critical_burst"
            out_records.append(rec)
        burst_idx += 1
        t += interval_s
    out_records.sort(key=lambda x: (int(x.get("arrival_ms", 0)), str(x.get("request_id", ""))))
    out_path = Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in out_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote burst trace: {out_path} (base_qps={qps}, duration_s={duration_s}, n={len(out_records)}, bursts={burst_idx})")


if __name__ == "__main__":
    main()
