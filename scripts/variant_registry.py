from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List


def deepcopy_json(obj: Dict[str, Any]) -> Dict[str, Any]:
    return json.loads(json.dumps(obj))


def deep_merge(dst: Dict[str, Any], src: Dict[str, Any]) -> Dict[str, Any]:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            deep_merge(dst[k], v)
        else:
            dst[k] = deepcopy_json(v) if isinstance(v, dict) else v
    return dst


VARIANT_OVERRIDES: Dict[str, Dict[str, Any]] = {
    # Dense / weak baselines.
    "dense_fcfs": {
        "variant_name": "dense_fcfs",
        "backend": {"simulator": {"num_experts": 1, "top_k": 1, "prefill_cost_ms_per_token": 1.5, "decode_cost_ms_per_token": 24.0}},
        "routing": {
            "enable_load_aware": False,
            "reroute_policy": "none",
            "lambda": 0.0,
            "hotspot_experts": [0],
            "hotspot_bias": 0.0,
            "request_affinity_strength": 0.0,
            "temporal_locality_span": 1,
        },
        "scheduler": {
            "dispatch_policy": "priority_deadline",
            "phi_base": 0.0,
            "enable_aging": False,
            "aging_eta": 0.0,
            "prefill_bonus": 0.0,
            "first_decode_bonus": 0.0,
            "late_decode_penalty": 0.0,
            "score_margin_for_preempt": 0.0,
            "deadline_weight": 0.0,
            "pressure_weight": 0.0,
            "priority_weight": 0.0,
        },
        "ablations": {"disable_priority_classifier": True, "disable_preemption": True, "disable_load_aware_routing": True},
    },
    "dense_priority": {
        "variant_name": "dense_priority",
        "backend": {"simulator": {"num_experts": 1, "top_k": 1, "prefill_cost_ms_per_token": 1.5, "decode_cost_ms_per_token": 24.0}},
        "routing": {
            "enable_load_aware": False,
            "reroute_policy": "none",
            "lambda": 0.0,
            "hotspot_experts": [0],
            "hotspot_bias": 0.0,
            "request_affinity_strength": 0.0,
            "temporal_locality_span": 1,
        },
        "scheduler": {"dispatch_policy": "priority_deadline"},
        "ablations": {"disable_priority_classifier": False, "disable_preemption": True, "disable_load_aware_routing": True},
    },
    "deadline_only": {
        "variant_name": "deadline_only",
        "routing": {"enable_load_aware": False, "reroute_policy": "none", "lambda": 0.0},
        "scheduler": {
            "dispatch_policy": "priority_deadline",
            "phi_base": 0.0,
            "prefill_bonus": 0.0,
            "first_decode_bonus": 0.0,
            "late_decode_penalty": 0.0,
            "score_margin_for_preempt": 0.0,
            "priority_weight": 0.0,
            "deadline_weight": 1.0,
            "pressure_weight": 1.0,
        },
        "ablations": {
            "disable_priority_classifier": True,
            "disable_preemption": True,
            "disable_load_aware_routing": True,
            "deadline_only_mode": True,
        },
    },
    "static_reserve": {
        "variant_name": "static_reserve",
        "routing": {"enable_load_aware": False, "reroute_policy": "none", "lambda": 0.0, "enable_static_reserve": True},
        "scheduler": {"dispatch_policy": "priority_deadline"},
        "ablations": {
            "disable_priority_classifier": False,
            "disable_preemption": True,
            "disable_load_aware_routing": True,
            "static_reserve_mode": True,
        },
    },
    "moe_fcfs": {
        "variant_name": "moe_fcfs",
        "routing": {"enable_load_aware": False, "reroute_policy": "none", "lambda": 0.0},
        "scheduler": {
            "dispatch_policy": "priority_deadline",
            "phi_base": 0.0,
            "enable_aging": False,
            "aging_eta": 0.0,
            "prefill_bonus": 0.0,
            "first_decode_bonus": 0.0,
            "late_decode_penalty": 0.0,
            "score_margin_for_preempt": 0.0,
            "priority_weight": 0.0,
            "deadline_weight": 0.0,
            "pressure_weight": 0.0,
        },
        "ablations": {"disable_priority_classifier": True, "disable_preemption": True, "disable_load_aware_routing": True},
    },
    "moe_priority": {
        "variant_name": "moe_priority",
        "routing": {"enable_load_aware": False, "reroute_policy": "none", "lambda": 0.0},
        "scheduler": {
            "dispatch_policy": "priority_deadline",
            "enable_aging": False,
            "aging_eta": 0.0,
            "prefill_bonus": 900.0,
            "first_decode_bonus": 700.0,
            "late_decode_penalty": 0.0,
            "score_margin_for_preempt": 0.0,
            "priority_weight": 1.0,
            "deadline_weight": 0.0,
            "pressure_weight": 0.0,
        },
        "ablations": {"disable_priority_classifier": False, "disable_preemption": True, "disable_load_aware_routing": True},
    },
    "moe_loadaware": {
        "variant_name": "moe_loadaware",
        "routing": {"enable_load_aware": True, "reroute_policy": "load_only"},
        "scheduler": {
            "dispatch_policy": "priority_deadline",
            "phi_base": 0.0,
            "enable_aging": False,
            "aging_eta": 0.0,
            "prefill_bonus": 0.0,
            "first_decode_bonus": 0.0,
            "late_decode_penalty": 0.0,
            "score_margin_for_preempt": 0.0,
            "priority_weight": 0.0,
            "deadline_weight": 0.0,
            "pressure_weight": 0.0,
        },
        "ablations": {"disable_priority_classifier": True, "disable_preemption": True, "disable_load_aware_routing": False},
    },
    "qllm_like": {
        "variant_name": "qllm_like",
        "routing": {"enable_load_aware": False, "reroute_policy": "none", "lambda": 0.0},
        "scheduler": {"dispatch_policy": "priority_deadline"},
        "ablations": {"disable_priority_classifier": True, "disable_preemption": False, "disable_load_aware_routing": True},
    },

    # Strong same-budget heuristic mixtures used in the paper benchmark.
    "edf_laxity_queue": {
        "variant_name": "edf_laxity_queue",
        "routing": {"enable_load_aware": True, "reroute_policy": "load_only", "use_safe_guard": True},
        "scheduler": {
            "dispatch_policy": "priority_deadline",
            "enable_aging": False,
            "aging_eta": 0.0,
            "prefill_bonus": 0.0,
            "first_decode_bonus": 0.0,
            "late_decode_penalty": 0.0,
            "score_margin_for_preempt": 0.0,
            "priority_weight": 0.0,
            "deadline_weight": 1.0,
            "pressure_weight": 1.0,
        },
        "ablations": {"disable_priority_classifier": True, "disable_preemption": True, "disable_load_aware_routing": False},
    },
    "learned_hybrid_queue": {
        "variant_name": "learned_hybrid_queue",
        "routing": {"enable_load_aware": True, "reroute_policy": "load_only", "use_safe_guard": True},
        "scheduler": {
            "dispatch_policy": "priority_deadline",
            "enable_aging": False,
            "aging_eta": 0.0,
            "prefill_bonus": 900.0,
            "first_decode_bonus": 700.0,
            "late_decode_penalty": 0.0,
            "score_margin_for_preempt": 0.0,
            "priority_weight": 1.0,
            "deadline_weight": 1.0,
            "pressure_weight": 1.0,
        },
        "ablations": {"disable_priority_classifier": False, "disable_preemption": True, "disable_load_aware_routing": False},
    },

    # Paper-facing controller and targeted ablations.
    "full": {
        "variant_name": "full",
        "scheduler": {"dispatch_policy": "shared_potential"},
        "routing": {"enable_load_aware": True, "reroute_policy": "shared_potential", "use_safe_guard": True},
        "ablations": {"disable_priority_classifier": False, "disable_preemption": True, "disable_load_aware_routing": False},
    },
    "preemptive_full": {
        "variant_name": "preemptive_full",
        "scheduler": {"dispatch_policy": "shared_potential"},
        "routing": {"enable_load_aware": True, "reroute_policy": "shared_potential", "use_safe_guard": True},
        "ablations": {"disable_priority_classifier": False, "disable_preemption": False, "disable_load_aware_routing": False},
    },
    "no_prio": {
        "variant_name": "no_prio",
        "scheduler": {"dispatch_policy": "shared_potential"},
        "routing": {"enable_load_aware": True, "reroute_policy": "shared_potential", "use_safe_guard": True},
        "ablations": {"disable_priority_classifier": True, "disable_preemption": True, "disable_load_aware_routing": False},
    },
    "no_preempt": {
        "variant_name": "no_preempt",
        "scheduler": {"dispatch_policy": "shared_potential"},
        "routing": {"enable_load_aware": True, "reroute_policy": "shared_potential", "use_safe_guard": True},
        "ablations": {"disable_priority_classifier": False, "disable_preemption": True, "disable_load_aware_routing": False},
    },
    "no_load": {
        "variant_name": "no_load",
        "scheduler": {"dispatch_policy": "shared_potential"},
        "routing": {"enable_load_aware": False, "reroute_policy": "none"},
        "ablations": {"disable_priority_classifier": False, "disable_preemption": True, "disable_load_aware_routing": True},
    },
    "unsafe_route": {
        "variant_name": "unsafe_route",
        "scheduler": {"dispatch_policy": "shared_potential"},
        "routing": {"enable_load_aware": True, "reroute_policy": "shared_potential", "use_safe_guard": False},
        "ablations": {"disable_priority_classifier": False, "disable_preemption": True, "disable_load_aware_routing": False},
    },
    "risk_order_only": {
        "variant_name": "risk_order_only",
        "scheduler": {"dispatch_policy": "shared_potential"},
        "routing": {"enable_load_aware": False, "reroute_policy": "none"},
        "ablations": {"disable_priority_classifier": False, "disable_preemption": True, "disable_load_aware_routing": True},
    },
    "no_reroute": {
        "variant_name": "no_reroute",
        "scheduler": {"dispatch_policy": "shared_potential"},
        "routing": {"enable_load_aware": False, "reroute_policy": "none"},
        "ablations": {"disable_priority_classifier": False, "disable_preemption": True, "disable_load_aware_routing": True},
    },

    # Explicit decoupling studies for controller support experiments.
    "decoupled_dispatch": {
        "variant_name": "decoupled_dispatch",
        "scheduler": {"dispatch_policy": "priority_deadline"},
        "routing": {"enable_load_aware": True, "reroute_policy": "shared_potential", "use_safe_guard": True},
        "ablations": {"disable_priority_classifier": False, "disable_preemption": True, "disable_load_aware_routing": False},
    },
    "decoupled_route": {
        "variant_name": "decoupled_route",
        "scheduler": {"dispatch_policy": "shared_potential"},
        "routing": {"enable_load_aware": True, "reroute_policy": "load_only", "use_safe_guard": True},
        "ablations": {"disable_priority_classifier": False, "disable_preemption": True, "disable_load_aware_routing": False},
    },
    "shared_loadonly_route": {
        "variant_name": "shared_loadonly_route",
        "scheduler": {"dispatch_policy": "shared_potential"},
        "routing": {"enable_load_aware": True, "reroute_policy": "load_only", "use_safe_guard": True},
        "ablations": {"disable_priority_classifier": False, "disable_preemption": True, "disable_load_aware_routing": False},
    },
    "priority_deadline_shared_route": {
        "variant_name": "priority_deadline_shared_route",
        "scheduler": {"dispatch_policy": "priority_deadline"},
        "routing": {"enable_load_aware": True, "reroute_policy": "shared_potential", "use_safe_guard": True},
        "ablations": {"disable_priority_classifier": False, "disable_preemption": True, "disable_load_aware_routing": False},
    },
}


PUBLIC_NAME_MAP: Dict[str, str] = {
    "dense_fcfs": "Sarathi-Serve",
    "dense_priority": "Dense-Priority",
    "deadline_only": "Deadline-only",
    "static_reserve": "SiDA",
    "moe_fcfs": "MoE-Infer",
    "moe_priority": "MoE-Lightning",
    "moe_loadaware": "MegaScale-Infer",
    "qllm_like": "QLLM",
    "edf_laxity_queue": "DLQ",
    "learned_hybrid_queue": "IPQ",
    "full": "SI-DFC",
    "preemptive_full": "SI-DFC + preempt",
    "decoupled_dispatch": "Decoupled dispatch",
    "decoupled_route": "Decoupled route",
    "priority_deadline_shared_route": "Deadline-dispatch + shared route",
    "shared_loadonly_route": "Shared dispatch + load-only route",
    "risk_order_only": "Dispatch-only",
    "no_reroute": "No reroute",
    "unsafe_route": "Unsafe route",
    "no_prio": "No intent",
    "no_load": "No load-aware reroute",
}


VARIANT_GROUPS: Dict[str, List[str]] = {
    "paper_baselines": ["dense_fcfs", "dense_priority", "deadline_only", "static_reserve", "moe_fcfs", "moe_priority", "moe_loadaware", "qllm_like", "edf_laxity_queue", "learned_hybrid_queue", "full"],
    "paper_strong_baselines": ["static_reserve", "moe_priority", "moe_loadaware", "edf_laxity_queue", "learned_hybrid_queue", "full"],
    "paper_ablations": ["deadline_only", "risk_order_only", "full", "unsafe_route"],
    "paper_preemption": ["preemptive_full", "full"],
    "reroute_safety": ["no_reroute", "full", "unsafe_route"],
    "unified_decoupling": ["full", "decoupled_dispatch", "decoupled_route", "no_reroute"],
    "artifact_support": ["full", "decoupled_dispatch", "decoupled_route", "no_reroute", "unsafe_route", "no_prio", "preemptive_full"],
}


def list_variants() -> List[str]:
    return sorted(VARIANT_OVERRIDES)


def validate_variants(variants: Iterable[str]) -> None:
    missing = [v for v in variants if v not in VARIANT_OVERRIDES]
    if missing:
        raise KeyError(f"unknown variants: {missing}; available={list_variants()}")


def apply_variant(base_cfg: Dict[str, Any], variant: str) -> Dict[str, Any]:
    validate_variants([variant])
    cfg = deepcopy_json(base_cfg)
    cfg.pop("includes", None)
    deep_merge(cfg, VARIANT_OVERRIDES[variant])
    return cfg
