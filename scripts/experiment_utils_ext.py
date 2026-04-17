from __future__ import annotations

import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.config_utils import load_experiment_config
from scripts.variant_registry import VARIANT_GROUPS, apply_variant, deepcopy_json, deep_merge, list_variants, validate_variants


__all__ = [
    "ROOT", "deepcopy_json", "deep_merge", "dump_yaml", "wait_health", "post_reset", "run_cmd",
    "apply_variant", "list_variants", "validate_variants", "variant_groups", "make_traces", "run_suite",
]


def variant_groups() -> Dict[str, List[str]]:
    return {k: list(v) for k, v in VARIANT_GROUPS.items()}


def dump_yaml(obj: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(obj, allow_unicode=True, sort_keys=False), encoding="utf-8")


def _find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return int(s.getsockname()[1])


def wait_health(url: str, timeout_s: float = 30.0) -> None:
    t0 = time.time()
    while True:
        try:
            r = httpx.get(url, timeout=1.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        if time.time() - t0 > timeout_s:
            raise RuntimeError(f"server not ready: {url}")
        time.sleep(0.2)


def _fetch_identity(base: str) -> Dict[str, Any]:
    try:
        r = httpx.get(base.rstrip("/") + "/stats", timeout=3.0)
        if r.status_code == 200:
            obj = r.json()
            if isinstance(obj, dict):
                return obj
    except Exception:
        pass
    return {}


def wait_identity(base: str, expected_variant: str, timeout_s: float = 30.0) -> Dict[str, Any]:
    t0 = time.time()
    while True:
        obj = _fetch_identity(base)
        if obj.get("variant_name") == expected_variant:
            return obj
        if time.time() - t0 > timeout_s:
            raise RuntimeError(f"server identity mismatch at {base}: expected {expected_variant}, got {obj.get('variant_name')}")
        time.sleep(0.2)


def wait_down(host: str, port: int, timeout_s: float = 10.0) -> None:
    t0 = time.time()
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.2)
            rc = s.connect_ex((host, int(port)))
        if rc != 0:
            return
        if time.time() - t0 > timeout_s:
            raise RuntimeError(f"server still listening on {host}:{port}")
        time.sleep(0.1)


def post_reset(base: str) -> None:
    try:
        httpx.post(base.rstrip("/") + "/admin/reset", timeout=3.0)
    except Exception:
        pass


def run_cmd(cmd: List[str], cwd: Optional[Path] = None) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(cwd) if cwd else None)


def make_traces(base_cfg: Dict[str, Any], config_path: Path, run_id: str, stream_module: str) -> Path:
    qps_list = [float(x) for x in base_cfg.get("load", {}).get("qps_list", [0.2, 0.5, 0.7])]
    duration_s = float(base_cfg.get("load", {}).get("duration_s", 120))
    seed_list = [int(x) for x in base_cfg.get("load", {}).get("seed_list", [42])]
    traces_root = ROOT / str(base_cfg.get("paths", {}).get("traces_dir", "traces")) / run_id
    traces_root.mkdir(parents=True, exist_ok=True)
    for seed in seed_list:
        seed_dir = traces_root / f"seed{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        for qps in qps_list:
            trace_out = seed_dir / f"trace_qps{qps}.jsonl"
            run_cmd([
                sys.executable, "-m", stream_module, "--config", str(config_path.resolve()), "--qps", str(qps),
                "--duration", str(duration_s), "--seed", str(seed), "--out", str(trace_out),
            ], cwd=ROOT)
    return traces_root


def run_suite(config_path: Path, variants: List[str], run_id: str, stream_module: str = "workload.mixed_stream", endpoint: str = "") -> Path:
    validate_variants(variants)
    base_cfg = load_experiment_config(config_path)
    results_root = ROOT / str(base_cfg.get("paths", {}).get("results_dir", "results")) / run_id
    results_root.mkdir(parents=True, exist_ok=True)
    traces_root = make_traces(base_cfg, config_path=config_path, run_id=run_id, stream_module=stream_module)
    replay_mode = str(base_cfg.get("load", {}).get("replay_mode", "sim"))
    qps_list = [float(x) for x in base_cfg.get("load", {}).get("qps_list", [0.2, 0.5, 0.7])]
    seed_list = [int(x) for x in base_cfg.get("load", {}).get("seed_list", [42])]
    for variant in variants:
        host = "127.0.0.1"
        port = _find_free_port(host)
        base_endpoint = endpoint.strip() or f"http://{host}:{port}"
        cfg = apply_variant(base_cfg, variant)
        server_cfg = dict(cfg.get("server", {}) or {})
        server_cfg["host"] = host
        server_cfg["port"] = int(port)
        cfg["server"] = server_cfg
        variant_cfg_path = results_root / f"config_{variant}.yaml"
        dump_yaml(cfg, variant_cfg_path)
        server_log_path = results_root / f"server_{variant}.log"
        with server_log_path.open("w", encoding="utf-8") as log_f:
            proc = subprocess.Popen([sys.executable, "-m", "server.app", "--config", str(variant_cfg_path)], cwd=str(ROOT), stdout=log_f, stderr=subprocess.STDOUT)
            try:
                wait_health(base_endpoint.rstrip("/") + "/health", timeout_s=30.0)
                ident = wait_identity(base_endpoint, expected_variant=variant, timeout_s=30.0)
                print(f"# ready variant={variant} port={port} dispatch={ident.get('dispatch_policy')} reroute={ident.get('reroute_policy')}", flush=True)
                for seed in seed_list:
                    for qps in qps_list:
                        trace_file = traces_root / f"seed{seed}" / f"trace_qps{qps}.jsonl"
                        out_raw = results_root / variant / f"seed{seed}" / f"raw_qps{qps}.jsonl"
                        out_raw.parent.mkdir(parents=True, exist_ok=True)
                        post_reset(base_endpoint)
                        wait_identity(base_endpoint, expected_variant=variant, timeout_s=10.0)
                        run_cmd([
                            sys.executable, "-m", "workload.trace_generator", "--trace", str(trace_file), "--endpoint", base_endpoint,
                            "--out", str(out_raw), "--max-in-flight", str(int(cfg.get("load", {}).get("max_in_flight", 256))),
                            "--variant", variant, "--replay-mode", replay_mode,
                        ], cwd=ROOT)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill(); proc.wait(timeout=5)
                try:
                    wait_down(host, port, timeout_s=5.0)
                except Exception:
                    pass
                time.sleep(0.3)
    return results_root
