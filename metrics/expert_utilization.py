from __future__ import annotations

from typing import Dict, Tuple
import math


def expert_utilization(stats: Dict) -> Tuple[Dict[int, float], float, float]:
    """从服务端 stats 计算每专家利用率、均值与变异系数。"""
    busy = stats.get("busy_time_ms_by_expert", {}) or {}
    uptime_ms = float(stats.get("sim_uptime_ms", stats.get("uptime_ms", stats.get("wall_uptime_ms", 0.0))))
    if uptime_ms <= 0:
        return {}, 0.0, 0.0

    util = {int(e): float(ms) / uptime_ms for e, ms in busy.items()}
    if not util:
        return {}, 0.0, 0.0
    vals = list(util.values())
    mean = sum(vals) / len(vals)
    var = sum((x - mean) ** 2 for x in vals) / len(vals)
    std = math.sqrt(var)
    cv = std / mean if mean > 1e-12 else 0.0
    return util, mean, cv
