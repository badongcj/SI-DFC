from __future__ import annotations

from typing import Iterable, Optional

def job_completion_rate(tats_ms: Iterable[float], slos_ms: Iterable[int]) -> float:
    total = 0
    ok = 0
    for t, d in zip(tats_ms, slos_ms):
        total += 1
        if t <= float(d):
            ok += 1
    return ok / total if total > 0 else 0.0
