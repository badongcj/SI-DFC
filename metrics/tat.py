from __future__ import annotations

def tat_ms(submit_time: float, end_time: float) -> float:
    return (end_time - submit_time) * 1000.0
