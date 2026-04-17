from __future__ import annotations


def throughput_rps(n_completed: int, window_ms: float) -> float:
    if window_ms <= 0:
        return 0.0
    return float(n_completed) / (float(window_ms) / 1000.0)
