from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


CLASS_ORDER = ["critical", "important", "background"]


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _stable_request_rows(raw_file: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows = _read_jsonl(raw_file)
    stats: Dict[str, Any] = {}
    reqs: List[Dict[str, Any]] = []
    for obj in rows:
        if obj.get("record_type") == "server_stats":
            stats = dict(obj.get("stats", {}) or {})
            continue
        if obj.get("record_type") != "request":
            continue
        warmup = int(obj.get("warmup_ms", 0) or 0)
        arrival = int(obj.get("trace_arrival_ms", 0) or 0)
        duration = int(obj.get("trace_duration_ms", 0) or 0)
        if arrival < warmup:
            continue
        if duration > 0 and arrival > duration:
            continue
        reqs.append(obj)
    return reqs, stats


def _tat_ms(r: Dict[str, Any]) -> Optional[float]:
    sub = r.get("submit_time_ms_sim")
    end = r.get("end_time_ms_sim")
    if sub is None or end is None:
        return None
    return float(end) - float(sub)


def _ttft_ms(r: Dict[str, Any]) -> Optional[float]:
    sub = r.get("submit_time_ms_sim")
    first = r.get("first_token_time_ms_sim")
    if sub is None or first is None:
        return None
    return float(first) - float(sub)


def _class_key(r: Dict[str, Any]) -> str:
    v = str(r.get("criticality_ref", "background") or "background")
    return v if v in CLASS_ORDER else "background"


def _percentile(xs: List[float], q: float) -> float:
    if not xs:
        return float("nan")
    return float(np.percentile(np.asarray(xs, dtype=float), q))


def summarize_raw_file(raw_file: Path) -> Dict[str, Any]:
    reqs, stats = _stable_request_rows(raw_file)
    if not reqs:
        return {}
    variant = str(reqs[0].get("variant"))
    qps = float(reqs[0].get("qps"))
    seed = int(reqs[0].get("seed"))
    warmup = int(reqs[0].get("warmup_ms", 0) or 0)
    duration = int(reqs[0].get("trace_duration_ms", 0) or 0)
    stable_window_s = max((duration - warmup) / 1000.0, 1e-9)
    out: Dict[str, Any] = {"variant": variant, "qps": qps, "seed": seed, "stable_window_s": stable_window_s}

    completed_in_window = 0
    for cls in CLASS_ORDER:
        rows = [r for r in reqs if _class_key(r) == cls]
        out[f"n_{cls}"] = len(rows)
        ttfts: List[float] = []
        tats: List[float] = []
        ontime = 0
        for r in rows:
            tt = _ttft_ms(r)
            ta = _tat_ms(r)
            slo = r.get("slo_ms")
            end_sim = r.get("end_time_ms_sim")
            if tt is not None:
                ttfts.append(tt)
            if ta is not None:
                tats.append(ta)
                if end_sim is not None and float(end_sim) <= float(duration):
                    completed_in_window += 1
                if slo is not None and ta <= float(slo):
                    ontime += 1
        out[f"jcr_{cls}"] = ontime / len(rows) if rows else float("nan")
        out[f"ttft_{cls}_p50"] = _percentile(ttfts, 50)
        out[f"tat_{cls}_p50"] = _percentile(tats, 50)
    out["throughput_rps"] = completed_in_window / stable_window_s

    route_decisions = int(stats.get("route_decisions", 0) or 0)
    out["mean_route_regret"] = float(stats.get("mean_route_regret", 0.0) or 0.0)
    out["mean_schedule_eval_us"] = float(stats.get("mean_schedule_eval_us", 0.0) or 0.0)
    out["mean_route_eval_us"] = float(stats.get("mean_route_eval_us", 0.0) or 0.0)
    out["mean_dispatch_candidates"] = float(stats.get("mean_dispatch_candidates", 0.0) or 0.0)
    out["mean_route_safe_pool"] = float(stats.get("mean_route_safe_pool", 0.0) or 0.0)
    out["mean_route_feasible"] = float(stats.get("mean_route_feasible", 0.0) or 0.0)
    return out


def scan_suite(results_dir: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for raw in sorted(results_dir.rglob("raw_qps*.jsonl")):
        row = summarize_raw_file(raw)
        if row:
            rows.append(row)
    return pd.DataFrame(rows)


def aggregate_suite(seed_df: pd.DataFrame) -> pd.DataFrame:
    if seed_df.empty:
        return seed_df
    num_cols = [c for c in seed_df.columns if c not in {"variant", "qps", "seed"}]
    rows = []
    for (variant, qps), sub in seed_df.groupby(["variant", "qps"], sort=False):
        row: Dict[str, Any] = {"variant": variant, "qps": float(qps), "n_seeds": int(sub["seed"].nunique())}
        for col in num_cols:
            vals = pd.to_numeric(sub[col], errors="coerce")
            row[col] = float(vals.mean()) if vals.notna().any() else float("nan")
            row[col + "_std"] = float(vals.std(ddof=0)) if vals.notna().any() else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="Suite results directory produced by run_experiment_suite.py")
    ap.add_argument("--seed-csv", default="", help="Optional path for per-seed summary CSV")
    ap.add_argument("--agg-csv", default="", help="Optional path for aggregate summary CSV")
    args = ap.parse_args()

    results_dir = Path(args.results).resolve()
    seed_df = scan_suite(results_dir)
    agg_df = aggregate_suite(seed_df)
    if args.seed_csv:
        Path(args.seed_csv).resolve().parent.mkdir(parents=True, exist_ok=True)
        seed_df.to_csv(Path(args.seed_csv).resolve(), index=False)
    if args.agg_csv:
        Path(args.agg_csv).resolve().parent.mkdir(parents=True, exist_ok=True)
        agg_df.to_csv(Path(args.agg_csv).resolve(), index=False)
    if not args.seed_csv and not args.agg_csv:
        print(seed_df.to_csv(index=False))
        print(agg_df.to_csv(index=False))


if __name__ == "__main__":
    main()
