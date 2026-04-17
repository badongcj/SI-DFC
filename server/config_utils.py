from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Set

import yaml


def _deep_merge(dst: Dict[str, Any], src: Dict[str, Any]) -> Dict[str, Any]:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_merge(dst[k], v)
        else:
            dst[k] = copy.deepcopy(v)
    return dst


def load_yaml(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _load_recursive(path: Path, stack: Set[Path]) -> Dict[str, Any]:
    path = path.resolve()
    if path in stack:
        cycle = ' -> '.join(str(p) for p in list(stack) + [path])
        raise ValueError(f'cyclic config include detected: {cycle}')
    stack.add(path)
    cfg = load_yaml(path)
    merged: Dict[str, Any] = {}
    includes = cfg.get('includes', {}) or {}
    base_dir = path.parent
    for _, rel in includes.items():
        inc_path = (base_dir / rel).resolve() if not Path(rel).is_absolute() else Path(rel).resolve()
        inc_cfg = _load_recursive(inc_path, stack)
        _deep_merge(merged, inc_cfg)
    cfg.pop('includes', None)
    _deep_merge(merged, cfg)
    stack.remove(path)
    return merged


def load_experiment_config(main_path: str | Path) -> Dict[str, Any]:
    """Load a YAML experiment config with recursive include support.

    Merge order is included configs -> including config, so nearer files override
    inherited defaults. Includes may chain arbitrarily deep. Cycles raise.
    """
    return _load_recursive(Path(main_path), set())
