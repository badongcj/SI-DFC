from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.priority_classifier import PriorityClassifier


CLASS_ORDER = PriorityClassifier.CLASS_ORDER
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_ORDER)}
COST_WEIGHTS = np.array([1.0, 1.8, 3.0], dtype=float)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _midpoint(val: Any, default: int = 0) -> int:
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return int(round((float(val[0]) + float(val[1])) / 2.0))
    if isinstance(val, (int, float)):
        return int(val)
    return int(default)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--visible", default="data/industrial_requests_visible.jsonl")
    parser.add_argument("--hidden", default="data/industrial_labels_hidden.jsonl")
    parser.add_argument("--model", default="artifacts/priority_model_industrial.json")
    parser.add_argument("--out", default="artifacts/priority_eval_runtime.json")
    args = parser.parse_args()

    visible_path = (ROOT / args.visible).resolve() if not Path(args.visible).is_absolute() else Path(args.visible)
    hidden_path = (ROOT / args.hidden).resolve() if not Path(args.hidden).is_absolute() else Path(args.hidden)
    model_path = (ROOT / args.model).resolve() if not Path(args.model).is_absolute() else Path(args.model)
    out_path = (ROOT / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)

    visible = _read_jsonl(visible_path)
    hidden = {str(x.get("id")): x for x in _read_jsonl(hidden_path)}
    clf = PriorityClassifier(enabled=True, model_path=str(model_path))

    y_true: List[int] = []
    y_pred: List[int] = []
    cost_risk = 0.0
    n = 0
    rows: List[Dict[str, Any]] = []

    for row in visible:
        rid = str(row.get("id", ""))
        h = hidden.get(rid)
        if not h:
            continue
        dec = clf.predict(
            prompt=str(row.get("prompt", "")),
            meta=dict(row.get("meta", {}) or {}),
            slo_ms=_midpoint(row.get("slo_ms_range"), 0),
            max_new_tokens=_midpoint(row.get("max_new_tokens_range"), 0),
            input_tokens_est=int(row.get("input_tokens_est", 0) or 0),
            ttft_target_ms=_midpoint(row.get("ttft_target_ms_range"), 0),
            plant_runtime_ms_ref=_midpoint(row.get("plant_runtime_ms_range"), 0),
        )
        yt = CLASS_TO_IDX[str(h.get("criticality_ref", "background"))]
        yp = CLASS_TO_IDX[str(dec.criticality_label)]
        y_true.append(yt)
        y_pred.append(yp)
        cost_risk += float(COST_WEIGHTS[yt] * (1.0 if yt != yp else 0.0))
        n += 1
        if n <= 20:
            rows.append({
                "id": rid,
                "y_true": CLASS_ORDER[yt],
                "y_pred": CLASS_ORDER[yp],
                "priority_level": dec.priority_level,
                "criticality_prior": dec.criticality_prior,
                "uncertainty": dec.uncertainty,
                "probs": dec.probs,
            })

    y_true_np = np.asarray(y_true, dtype=int)
    y_pred_np = np.asarray(y_pred, dtype=int)
    cm = np.zeros((3, 3), dtype=int)
    for yt, yp in zip(y_true_np.tolist(), y_pred_np.tolist()):
        cm[yt, yp] += 1

    per_class: Dict[str, Dict[str, float]] = {}
    macro_f1 = 0.0
    for i, name in enumerate(CLASS_ORDER):
        tp = float(cm[i, i])
        fp = float(cm[:, i].sum() - tp)
        fn = float(cm[i, :].sum() - tp)
        prec = tp / (tp + fp) if tp + fp > 0 else 0.0
        rec = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
        macro_f1 += f1
        per_class[name] = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "support": int(cm[i, :].sum()),
        }
    macro_f1 /= 3.0

    out = {
        "n_samples": int(n),
        "accuracy": float((y_true_np == y_pred_np).mean()) if n > 0 else 0.0,
        "macro_f1": macro_f1,
        "cost_sensitive_risk": float(cost_risk / max(1, n)),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "examples": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote runtime eval to {out_path}")


if __name__ == "__main__":
    main()
