from __future__ import annotations

from typing import Optional


def ttft_ms(submit_time: float, first_token_time: Optional[float]) -> Optional[float]:
    if first_token_time is None:
        return None
    return (first_token_time - submit_time) * 1000.0
