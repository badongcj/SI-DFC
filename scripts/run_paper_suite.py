from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.experiment_utils_ext import ROOT, run_suite

SUITES = {
    "repr": {
        "config": ROOT / "configs/paper_repr.yaml",
        "variants": ["static_reserve", "moe_priority", "moe_loadaware", "edf_laxity_queue", "learned_hybrid_queue", "full"],
    },
    "overload": {
        "config": ROOT / "configs/paper_overload.yaml",
        "variants": ["static_reserve", "moe_priority", "moe_loadaware", "edf_laxity_queue", "learned_hybrid_queue", "full"],
    },
    "matched_pooled": {
        "config": ROOT / "configs/paper_matched_pooled.yaml",
        "variants": ["static_reserve", "moe_priority", "learned_hybrid_queue", "full"],
    },
    "matched_stratified_support": {
        "config": ROOT / "configs/paper_matched_stratified_support.yaml",
        "variants": ["static_reserve", "moe_priority", "learned_hybrid_queue", "full"],
    },
    "borderline": {
        "config": ROOT / "configs/paper_borderline.yaml",
        "variants": ["deadline_only", "risk_order_only", "full"],
    },
    "hotspot": {
        "config": ROOT / "configs/paper_hotspot.yaml",
        "variants": ["moe_loadaware", "no_reroute", "unsafe_route", "full"],
    },
    "load_gradient": {
        "config": ROOT / "configs/paper_load_gradient.yaml",
        "variants": ["static_reserve", "moe_priority", "learned_hybrid_queue", "full"],
    },
    "shift_opsheavy": {
        "config": ROOT / "configs/paper_shift_opsheavy.yaml",
        "variants": ["static_reserve", "moe_priority", "learned_hybrid_queue", "full"],
    },
    "paired_repr": {
        "config": ROOT / "configs/paper_repr.yaml",
        "variants": ["learned_hybrid_queue", "full"],
    },
    "paired_overload": {
        "config": ROOT / "configs/paper_overload.yaml",
        "variants": ["moe_priority", "full"],
    },
    "paired_matched": {
        "config": ROOT / "configs/paper_matched_pooled.yaml",
        "variants": ["moe_priority", "learned_hybrid_queue", "full"],
    },
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=sorted(SUITES))
    ap.add_argument("--endpoint", default="")
    args = ap.parse_args()
    spec = SUITES[args.suite]
    run_suite(Path(spec["config"]), variants=list(spec["variants"]), run_id=args.suite, endpoint=args.endpoint)


if __name__ == "__main__":
    main()
