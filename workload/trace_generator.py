from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx


def _read_trace(path: str) -> List[Dict[str, Any]]:
    p = Path(path); out: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    out.sort(key=lambda x: int(x.get("arrival_ms", 0)))
    return out


async def main_async(args) -> None:
    trace = _read_trace(args.trace)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    base = args.endpoint.rstrip("/")
    gen_url = base + "/generate"
    stats_url = base + "/stats"
    sem = asyncio.Semaphore(int(args.max_in_flight))
    write_lock = asyncio.Lock()
    t0 = time.monotonic(); replay_mode = str(args.replay_mode).lower()
    async with httpx.AsyncClient(timeout=None) as client:
        async def run_one(rec: Dict[str, Any]) -> None:
            await sem.acquire()
            try:
                arrival_ms = int(rec.get("arrival_ms", 0))
                if replay_mode == "wall":
                    target = t0 + arrival_ms / 1000.0
                    now = time.monotonic()
                    if target > now:
                        await asyncio.sleep(target - now)
                payload = {
                    "request_id": str(rec["request_id"]),
                    "prompt": str(rec.get("prompt", "")),
                    "max_new_tokens": int(rec.get("max_new_tokens", 16)),
                    "slo_ms": int(rec.get("slo_ms", 1000)),
                    "meta": {**(rec.get("meta", {}) or {}), "trace_arrival_ms": int(rec.get("trace_arrival_ms", arrival_ms)), "ttft_target_ms": int(rec.get("ttft_target_ms", 0) or 0), "plant_runtime_ms_ref": int(rec.get("plant_runtime_ms_ref", 0) or 0), "sim_runtime_scale": float(rec.get("sim_runtime_scale", 1.0) or 1.0), "input_tokens_est": int(rec.get("input_tokens_est", 0) or 0), "max_new_tokens": int(rec.get("max_new_tokens", 16)), "slo_ms": int(rec.get("slo_ms", 1000)), "criticality_ref": rec.get("criticality_ref")},
                }
                wall_submit_t = time.monotonic(); sim_submit_ms = float(rec.get("trace_arrival_ms", arrival_ms))
                first_tok_wall_t: Optional[float] = None; first_tok_sim_ms: Optional[float] = None
                end_wall_t: Optional[float] = None; end_sim_ms: Optional[float] = None
                status = "ok"; prio_level=None; prio_score=None; crit_label=None; crit_prior=None; prio_uncertainty=None; variant=args.variant; err_msg=None; n_stream_events=0; done_info={}
                try:
                    async with client.stream("POST", gen_url, json=payload) as resp:
                        prio_level = resp.headers.get("X-Priority-Level"); prio_score = resp.headers.get("X-Priority-Score"); crit_label = resp.headers.get("X-Criticality-Label"); crit_prior = resp.headers.get("X-Criticality-Prior"); prio_uncertainty = resp.headers.get("X-Priority-Uncertainty")
                        if not variant: variant = resp.headers.get("X-Variant")
                        if resp.status_code >= 400: status = "error"
                        async for line in resp.aiter_lines():
                            s = str(line).strip()
                            if not s: continue
                            try: obj = json.loads(s)
                            except Exception: continue
                            n_stream_events += 1
                            ev = str(obj.get("event", ""))
                            if ev == "token":
                                if first_tok_wall_t is None:
                                    first_tok_wall_t = time.monotonic(); first_tok_sim_ms = float(obj.get("sim_time_ms", sim_submit_ms))
                                end_wall_t = time.monotonic(); end_sim_ms = float(obj.get("sim_time_ms", sim_submit_ms))
                            elif ev == "done":
                                end_wall_t = time.monotonic(); end_sim_ms = float(obj.get("sim_time_ms", sim_submit_ms)); done_info = dict(obj)
                except Exception as e:
                    status = "error"; err_msg = str(e); end_wall_t = time.monotonic()
                rec_out = {
                    "record_type": "request", "variant": variant, "request_id": payload["request_id"], "source_id": rec.get("source_id"), "task_family": rec.get("task_family") or (rec.get("meta", {}) or {}).get("task_family"), "source": (rec.get("meta", {}) or {}).get("source"), "y_true": rec.get("y_true"), "binary_ref": rec.get("binary_ref"), "priority_ref": rec.get("priority_ref"), "criticality_ref": rec.get("criticality_ref"), "qps": rec.get("qps"), "seed": rec.get("seed"), "slo_ms": payload["slo_ms"], "ttft_target_ms": rec.get("ttft_target_ms"), "plant_runtime_ms_ref": rec.get("plant_runtime_ms_ref"), "sim_runtime_scale": rec.get("sim_runtime_scale"), "trace_arrival_ms": int(rec.get("trace_arrival_ms", arrival_ms)), "trace_duration_ms": int(rec.get("trace_duration_ms", 0)), "warmup_ms": int(rec.get("warmup_ms", 0)), "submit_time_wall": wall_submit_t, "first_token_time_wall": first_tok_wall_t, "end_time_wall": end_wall_t, "submit_time_ms_sim": sim_submit_ms, "first_token_time_ms_sim": first_tok_sim_ms, "end_time_ms_sim": end_sim_ms, "status": status, "priority_level_pred": int(prio_level) if prio_level is not None else None, "priority_score_pred": float(prio_score) if prio_score is not None else None, "criticality_label_pred": str(crit_label) if crit_label is not None else None, "criticality_prior_pred": float(crit_prior) if crit_prior is not None else None, "priority_uncertainty_pred": float(prio_uncertainty) if prio_uncertainty is not None else None, "n_stream_events": n_stream_events, "task_quality_score": done_info.get("task_quality_score"), "task_quality_ok": done_info.get("task_quality_ok"), "semantic_fidelity_avg": done_info.get("semantic_fidelity_avg"), "semantic_best_avg": done_info.get("semantic_best_avg"), "semantic_regret_avg": done_info.get("semantic_regret_avg"), "route_changed_count": done_info.get("route_changed_count"), "route_blocked_count": done_info.get("route_blocked_count"), "route_regret_sum": done_info.get("route_regret_sum"), "error": err_msg,
                }
                async with write_lock:
                    with out_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
            finally:
                sem.release()
        await asyncio.gather(*[asyncio.create_task(run_one(r)) for r in trace])
        try:
            stats = (await client.get(stats_url)).json()
        except Exception as e:
            stats = {"error": str(e)}
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"record_type": "server_stats", "variant": args.variant or stats.get("variant_name"), "timestamp_wall": time.monotonic(), "replay_mode": replay_mode, "stats": stats}, ensure_ascii=False) + "\n")
    print(f"wrote raw results to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--trace", required=True); parser.add_argument("--endpoint", required=True); parser.add_argument("--out", required=True); parser.add_argument("--max-in-flight", type=int, default=256); parser.add_argument("--variant", default=""); parser.add_argument("--replay-mode", default="sim", choices=["sim", "wall"]); args = parser.parse_args(); asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
