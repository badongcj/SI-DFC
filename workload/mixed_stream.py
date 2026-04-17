from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Mapping

from server.config_utils import load_experiment_config

PRIORITY_TO_CRIT = {1: "background", 2: "important", 3: "critical"}


def _load_visible_dataset(dataset_path: str) -> List[Dict[str, Any]]:
    p = Path(dataset_path)
    if not p.exists():
        raise FileNotFoundError(f"dataset not found: {dataset_path}")
    rows: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            prompt = str(obj.get("prompt", "")).strip()
            if not prompt:
                continue
            rows.append(obj)
    if not rows:
        raise RuntimeError("empty dataset")
    return rows


def _load_hidden_labels(path: str | None) -> Dict[str, Dict[str, Any]]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            rid = str(obj.get("id", ""))
            if rid:
                out[rid] = obj
    return out


def _poisson_arrivals(rng: random.Random, qps: float, duration_s: float) -> List[int]:
    if qps <= 0:
        return []
    t = 0.0
    out: List[int] = []
    while t < duration_s:
        inter = rng.expovariate(qps)
        t += inter
        if t >= duration_s:
            break
        out.append(int(round(t * 1000.0)))
    return out


def _sample_from_range(rng: random.Random, val: Any, default_lo: int, default_hi: int) -> int:
    if isinstance(val, (list, tuple)) and len(val) == 2:
        lo, hi = int(val[0]), int(val[1])
        if hi < lo:
            lo, hi = hi, lo
        return rng.randint(lo, hi)
    if isinstance(val, int):
        return int(val)
    return rng.randint(default_lo, default_hi)


def _sample_float_from_range(rng: random.Random, val: Any, default_lo: float, default_hi: float) -> float:
    if isinstance(val, (list, tuple)) and len(val) == 2:
        lo, hi = float(val[0]), float(val[1])
        if hi < lo:
            lo, hi = hi, lo
        return rng.uniform(lo, hi)
    if isinstance(val, (float, int)):
        return float(val)
    return rng.uniform(default_lo, default_hi)


def _truncate_prompt(prompt: str, max_chars: int) -> str:
    if max_chars <= 0 or len(prompt) <= max_chars:
        return prompt
    return prompt[:max_chars]


def _build_family_index(rows: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        family = str(row.get("task_family") or row.get("meta", {}).get("task_family") or "unknown")
        out.setdefault(family, []).append(row)
    return out


def _sample_row(
    rng: random.Random,
    rows: List[Dict[str, Any]],
    by_family: Dict[str, List[Dict[str, Any]]],
    family_weights: Mapping[str, Any] | None,
) -> Dict[str, Any]:
    if not family_weights:
        return rows[rng.randrange(0, len(rows))]
    families = []
    weights = []
    for family, family_rows in by_family.items():
        if not family_rows:
            continue
        w = float(family_weights.get(family, 1.0))
        if w <= 0.0:
            continue
        families.append(family)
        weights.append(w)
    if not families:
        return rows[rng.randrange(0, len(rows))]
    chosen_family = rng.choices(families, weights=weights, k=1)[0]
    family_rows = by_family[chosen_family]
    return family_rows[rng.randrange(0, len(family_rows))]


def _scale_int(x: int, scale: float, floor: int = 1) -> int:
    return max(int(floor), int(round(float(x) * float(scale))))


def _scale_float(x: float, scale: float, floor: float = 0.0) -> float:
    return max(float(floor), float(x) * float(scale))


def _class_scale(cfg: Mapping[str, Any], class_name: str, key: str, default: float = 1.0) -> float:
    scoped = cfg.get(class_name, {}) if isinstance(cfg.get(class_name), dict) else {}
    for cand in [key, key.replace("_ms_", "_"), key.replace("_scale", ""), key.replace("_ms_scale", "_scale")]:
        if cand in scoped:
            return float(scoped[cand])
    return float(default)


def _apply_contract_scaling(
    class_name: str,
    max_new: int,
    slo_ms: int,
    ttft_target_ms: int,
    plant_runtime_ms_ref: int,
    sim_runtime_scale: float,
    scaling_cfg: Mapping[str, Any] | None,
) -> tuple[int, int, int, int, float]:
    if not scaling_cfg:
        return max_new, slo_ms, ttft_target_ms, plant_runtime_ms_ref, sim_runtime_scale
    max_new = _scale_int(max_new, _class_scale(scaling_cfg, class_name, "max_new_tokens_scale", 1.0), floor=1)
    slo_ms = _scale_int(slo_ms, _class_scale(scaling_cfg, class_name, "slo_ms_scale", 1.0), floor=1)
    ttft_target_ms = _scale_int(ttft_target_ms, _class_scale(scaling_cfg, class_name, "ttft_target_ms_scale", 1.0), floor=1)
    plant_runtime_ms_ref = _scale_int(plant_runtime_ms_ref, _class_scale(scaling_cfg, class_name, "plant_runtime_ms_scale", 1.0), floor=1)
    sim_runtime_scale = _scale_float(sim_runtime_scale, _class_scale(scaling_cfg, class_name, "sim_runtime_scale", 1.0), floor=1e-6)
    return max_new, slo_ms, ttft_target_ms, plant_runtime_ms_ref, sim_runtime_scale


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
    dataset_path = str(paths_cfg.get("dataset_path", "data/sharegpt.jsonl"))
    hidden_labels_path = str(paths_cfg.get("hidden_labels_path", "")).strip() or None
    rows = _load_visible_dataset(dataset_path)
    hidden_by_id = _load_hidden_labels(hidden_labels_path)
    rows_by_family = _build_family_index(rows)

    load_cfg = cfg.get("load", {})
    task_cfg = cfg.get("task", {})
    workload_cfg = cfg.get("workload", {})

    qps = float(args.qps if args.qps is not None else load_cfg.get("qps", load_cfg.get("qps_list", [1.0])[0]))
    duration_s = float(args.duration if args.duration is not None else load_cfg.get("duration_s", 30))
    seed = int(args.seed if args.seed is not None else cfg.get("server", {}).get("seed", 42))
    warmup_s = float(load_cfg.get("warmup_s", 0.0))
    rng = random.Random(seed)
    arrivals_ms = _poisson_arrivals(rng, qps=qps, duration_s=duration_s)
    if not arrivals_ms:
        raise RuntimeError("no arrivals generated")

    prefer_dataset_labels = bool(task_cfg.get("prefer_dataset_labels", True))
    context_truncate = int(workload_cfg.get("context_truncate", 3072))
    family_sampling_weights = dict(task_cfg.get("family_sampling_weights", {}) or {})
    contract_scaling_by_class = dict(task_cfg.get("contract_scaling_by_class", {}) or {})

    slo_rt = int(task_cfg.get("slo_ms", {}).get("realtime", 800))
    slo_nrt = int(task_cfg.get("slo_ms", {}).get("non_realtime", 5000))
    tok_cfg = task_cfg.get("max_new_tokens", {})
    rt_min = int(tok_cfg.get("realtime_min", 16))
    rt_max = int(tok_cfg.get("realtime_max", 64))
    nrt_min = int(tok_cfg.get("non_realtime_min", 64))
    nrt_max = int(tok_cfg.get("non_realtime_max", 256))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for i, a_ms in enumerate(arrivals_ms):
            row = _sample_row(rng=rng, rows=rows, by_family=rows_by_family, family_weights=family_sampling_weights)
            rid = str(row.get("id", f"sample_{i}"))
            prompt = _truncate_prompt(str(row.get("prompt", "")), max_chars=max(256, context_truncate * 3))
            hidden = hidden_by_id.get(rid, {})
            if prefer_dataset_labels and hidden:
                y_true = str(hidden.get("y_true", row.get("y_true", "non_realtime")))
                binary_ref = int(hidden.get("binary_ref", 1 if y_true == "realtime" else 0))
                priority_ref = int(hidden.get("priority_ref", 2 if y_true == "realtime" else 1))
            else:
                is_rt = rng.random() < 0.68
                y_true = "realtime" if is_rt else "non_realtime"
                binary_ref = 1 if is_rt else 0
                priority_ref = 2 if is_rt else 1
            criticality_ref = PRIORITY_TO_CRIT.get(priority_ref, "background")
            is_rt = y_true == "realtime"
            max_new = _sample_from_range(rng, row.get("max_new_tokens_range"), rt_min if is_rt else nrt_min, rt_max if is_rt else nrt_max)
            slo_ms = _sample_from_range(rng, row.get("slo_ms_range"), slo_rt if is_rt else slo_nrt, slo_rt if is_rt else slo_nrt)
            ttft_target_ms = _sample_from_range(rng, row.get("ttft_target_ms_range"), 600 if is_rt else 1600, 900 if is_rt else 2500)
            plant_runtime_ms_ref = _sample_from_range(rng, row.get("plant_runtime_ms_range"), 1 if is_rt else 3000, 10 if is_rt else 10000)
            sim_runtime_scale = _sample_float_from_range(rng, row.get("sim_runtime_scale_range"), 0.95 if is_rt else 1.02, 1.08 if is_rt else 1.18)
            max_new, slo_ms, ttft_target_ms, plant_runtime_ms_ref, sim_runtime_scale = _apply_contract_scaling(
                class_name=criticality_ref,
                max_new=max_new,
                slo_ms=slo_ms,
                ttft_target_ms=ttft_target_ms,
                plant_runtime_ms_ref=plant_runtime_ms_ref,
                sim_runtime_scale=sim_runtime_scale,
                scaling_cfg=contract_scaling_by_class,
            )
            meta = dict(row.get("meta", {}) or {})
            meta.setdefault("task_family", row.get("task_family", "unknown"))
            if family_sampling_weights:
                meta["family_sampling_weights"] = dict(family_sampling_weights)
            if contract_scaling_by_class:
                meta["contract_scaling_applied"] = criticality_ref
            rec = {
                "request_id": f"req{i}",
                "source_id": rid,
                "task_family": row.get("task_family", meta.get("task_family", "unknown")),
                "arrival_ms": int(a_ms),
                "trace_arrival_ms": int(a_ms),
                "trace_duration_ms": int(round(duration_s * 1000.0)),
                "warmup_ms": int(round(warmup_s * 1000.0)),
                "prompt": prompt,
                "max_new_tokens": int(max_new),
                "slo_ms": int(slo_ms),
                "ttft_target_ms": int(ttft_target_ms),
                "plant_runtime_ms_ref": int(plant_runtime_ms_ref),
                "sim_runtime_scale": float(sim_runtime_scale),
                "y_true": y_true,
                "binary_ref": int(binary_ref),
                "priority_ref": int(priority_ref),
                "criticality_ref": criticality_ref,
                "meta": meta,
                "qps": qps,
                "seed": seed,
                "input_tokens_est": int(row.get("input_tokens_est", 0) or 0),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote trace: {out_path} (qps={qps}, duration_s={duration_s}, n={len(arrivals_ms)})")


if __name__ == "__main__":
    main()
