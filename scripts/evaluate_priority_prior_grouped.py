from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, StratifiedShuffleSplit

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


def _ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1); pred = probs.argmax(axis=1); acc = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1); ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf < hi if i < n_bins - 1 else conf <= hi)
        if not np.any(mask): continue
        ece += float(np.abs(acc[mask].mean() - conf[mask].mean()) * mask.mean())
    return float(ece)


def _brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    Y = np.eye(len(CLASS_ORDER))[y_true]
    return float(np.mean(np.sum((probs - Y) ** 2, axis=1)))


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    c = len(CLASS_ORDER); cm = np.zeros((c, c), dtype=int)
    for yt, yp in zip(y_true.tolist(), y_pred.tolist()): cm[int(yt), int(yp)] += 1
    acc = float((y_true == y_pred).mean()) if len(y_true) > 0 else 0.0
    per_class = {}; macro_f1 = 0.0
    for i, name in enumerate(CLASS_ORDER):
        tp = float(cm[i, i]); fp = float(cm[:, i].sum() - tp); fn = float(cm[i, :].sum() - tp)
        prec = tp / (tp + fp) if tp + fp > 0 else 0.0; rec = tp / (tp + fn) if tp + fn > 0 else 0.0; f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
        macro_f1 += f1; per_class[name] = {"precision": prec, "recall": rec, "f1": f1, "support": int(cm[i, :].sum())}
    macro_f1 /= float(c)
    risk = float(np.mean(COST_WEIGHTS[y_true] * (y_true != y_pred).astype(float))) if len(y_true) > 0 else 0.0
    return {"accuracy": acc, "macro_f1": macro_f1, "cost_sensitive_risk": risk, "ece": _ece(y_true, probs), "brier": _brier(y_true, probs), "confusion_matrix": cm.tolist(), "per_class": per_class, "n": int(len(y_true))}


def _join_dataset(visible_path: Path, hidden_path: Path) -> List[Dict[str, Any]]:
    visible = _read_jsonl(visible_path); hidden = {str(x.get("id")): x for x in _read_jsonl(hidden_path)}; rows: List[Dict[str, Any]] = []
    for row in visible:
        rid = str(row.get("id", "")); h = hidden.get(rid)
        if h: rows.append({"visible": row, "hidden": h})
    if not rows: raise RuntimeError("empty joined dataset")
    return rows


def _build_frame(rows: Sequence[Dict[str, Any]]) -> Tuple[pd.DataFrame, np.ndarray]:
    clf = PriorityClassifier(enabled=True); feature_names = clf.feature_names; data = []; y = []
    for obj in rows:
        row = obj["visible"]; hid = obj["hidden"]
        vec = clf.extract_vector(prompt=str(row.get("prompt", "")), meta=dict(row.get("meta", {}) or {}), slo_ms=_midpoint(row.get("slo_ms_range"), 0), max_new_tokens=_midpoint(row.get("max_new_tokens_range"), 0), input_tokens_est=int(row.get("input_tokens_est", 0) or 0), ttft_target_ms=_midpoint(row.get("ttft_target_ms_range"), 0), plant_runtime_ms_ref=_midpoint(row.get("plant_runtime_ms_range"), 0))
        rec = {name: float(v) for name, v in zip(feature_names, vec)}
        rec.update({"id": str(row.get("id", "")), "task_family": str(row.get("task_family", (row.get("meta", {}) or {}).get("task_family", "unknown"))), "source": str((row.get("meta", {}) or {}).get("source", "unknown"))})
        data.append(rec); y.append(CLASS_TO_IDX[str(hid.get("criticality_ref", "background"))])
    return pd.DataFrame(data), np.asarray(y, dtype=int)


def _feature_columns(df: pd.DataFrame, ablation: str) -> List[str]:
    cols = [c for c in df.columns if c not in {"id", "task_family", "source"}]
    if ablation in {"no_source", "no_source_deadline"}: cols = [c for c in cols if not c.startswith("source::")]
    if ablation in {"no_deadline", "no_source_deadline"}: cols = [c for c in cols if c not in {"slo_ms_log", "ttft_target_ms_log"}]
    return cols


def _fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    clf = LogisticRegression(solver="lbfgs", max_iter=2000, C=4.0)
    clf.fit(X_train, y_train, sample_weight=COST_WEIGHTS[y_train])
    part = clf.predict_proba(X_test)
    full = np.zeros((X_test.shape[0], len(CLASS_ORDER)), dtype=float)
    for i, cls in enumerate(clf.classes_.tolist()):
        full[:, int(cls)] = part[:, i]
    row_sum = full.sum(axis=1, keepdims=True)
    full = np.divide(full, np.where(row_sum <= 1e-12, 1.0, row_sum))
    return full


def _aggregate(dicts: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    keys = ["accuracy", "macro_f1", "cost_sensitive_risk", "ece", "brier"]; out: Dict[str, Any] = {}
    for k in keys:
        xs = np.array([float(d[k]) for d in dicts], dtype=float); out[k] = float(xs.mean()); out[k + "_std"] = float(xs.std(ddof=0))
    crit = np.array([float(d["per_class"]["critical"]["recall"]) for d in dicts], dtype=float); out["critical_recall"] = float(crit.mean()); out["critical_recall_std"] = float(crit.std(ddof=0))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--visible", default="data/industrial_requests_visible.jsonl"); parser.add_argument("--hidden", default="data/industrial_labels_hidden.jsonl"); parser.add_argument("--out", default="artifacts/priority_prior_grouped_report.json"); parser.add_argument("--csv", default="artifacts/priority_prior_grouped_summary.csv"); parser.add_argument("--seed", type=int, default=42); args = parser.parse_args()
    visible_path = (ROOT / args.visible).resolve() if not Path(args.visible).is_absolute() else Path(args.visible)
    hidden_path = (ROOT / args.hidden).resolve() if not Path(args.hidden).is_absolute() else Path(args.hidden)
    rows = _join_dataset(visible_path, hidden_path); df, y = _build_frame(rows)
    result: Dict[str, Any] = {"dataset": {"n": int(len(df)), "families": sorted(df["task_family"].unique().tolist()), "sources": sorted(df["source"].unique().tolist())}, "evaluations": {}}
    summary_rows = []
    cols = _feature_columns(df, "none"); sss = StratifiedShuffleSplit(n_splits=5, test_size=0.2, random_state=int(args.seed)); rand_metrics = []
    for tr, te in sss.split(df[cols].values, y):
        probs = _fit_predict(df.iloc[tr][cols].values, y[tr], df.iloc[te][cols].values); pred = probs.argmax(axis=1); rand_metrics.append(_metrics(y[te], pred, probs))
    result["evaluations"]["random_split"] = _aggregate(rand_metrics); summary_rows.append({"protocol": "random_split", "ablation": "none", **result["evaluations"]["random_split"]})
    for group_name, ablations in {"family_loo": ["none", "no_source", "no_deadline", "no_source_deadline"], "source_loo": ["none"]}.items():
        group_values = df["task_family"].values if group_name == "family_loo" else df["source"].values; logo = LeaveOneGroupOut(); result["evaluations"][group_name] = {}
        for ablation in ablations:
            cols = _feature_columns(df, ablation); fold_reports = []; fold_rows = []
            for fold_idx, (tr, te) in enumerate(logo.split(df[cols].values, y, group_values)):
                probs = _fit_predict(df.iloc[tr][cols].values, y[tr], df.iloc[te][cols].values); pred = probs.argmax(axis=1); met = _metrics(y[te], pred, probs); held = str(group_values[te[0]]) if len(te) else "unknown"; fold_reports.append(met); fold_rows.append({"protocol": group_name, "ablation": ablation, "fold": int(fold_idx), "held_out_group": held, "accuracy": met["accuracy"], "macro_f1": met["macro_f1"], "critical_recall": met["per_class"]["critical"]["recall"], "cost_sensitive_risk": met["cost_sensitive_risk"], "ece": met["ece"], "brier": met["brier"]})
            agg = _aggregate(fold_reports); agg["folds"] = fold_rows; result["evaluations"][group_name][ablation] = agg; summary_rows.append({"protocol": group_name, "ablation": ablation, **agg})
    out_path = (ROOT / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True); out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path = (ROOT / args.csv).resolve() if not Path(args.csv).is_absolute() else Path(args.csv); pd.DataFrame(summary_rows).to_csv(csv_path, index=False)
    print(f"wrote grouped prior report to {out_path}"); print(f"wrote grouped prior csv to {csv_path}")


if __name__ == "__main__":
    main()
