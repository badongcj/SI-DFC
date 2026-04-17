from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import yaml


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _extract_prompts(obj: Any) -> List[str]:
    prompts: List[str] = []
    if isinstance(obj, list):
        for x in obj:
            prompts.extend(_extract_prompts(x))
        return prompts
    if isinstance(obj, dict):
        # ShareGPT 常见字段
        if "conversations" in obj and isinstance(obj["conversations"], list):
            for turn in obj["conversations"]:
                if isinstance(turn, dict) and str(turn.get("from", "")).lower() in {"human", "user"}:
                    v = str(turn.get("value", "")).strip()
                    if v:
                        prompts.append(v)
        # 兼容其他数据结构
        if "prompt" in obj:
            v = str(obj["prompt"]).strip()
            if v:
                prompts.append(v)
        return prompts
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    cfg = load_yaml(args.config).get("workload", {})
    src = Path(str(cfg.get("sharegpt_source", "")))
    max_samples = int(cfg.get("max_samples", 2000))
    default_pool = list(cfg.get("default_prompt_pool", []))

    prompts: List[str] = []
    if src.exists():
        try:
            raw = json.loads(src.read_text(encoding="utf-8"))
            prompts = _extract_prompts(raw)
        except Exception:
            # jsonl
            prompts = []
            with src.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    prompts.extend(_extract_prompts(obj))

    if not prompts:
        prompts = default_pool

    prompts = [p for p in prompts if p]
    if not prompts:
        raise RuntimeError("No prompts available")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", encoding="utf-8") as f:
        for i, p in enumerate(prompts[:max_samples]):
            rec = {"id": i, "prompt": p}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"wrote {min(len(prompts), max_samples)} prompts to {out}")


if __name__ == "__main__":
    main()
