from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _load_dataset(visible_path: Path, hidden_path: Path) -> List[Dict[str, Any]]:
    visible = _read_jsonl(visible_path)
    hidden = {str(x.get("id")): x for x in _read_jsonl(hidden_path)}
    rows: List[Dict[str, Any]] = []
    for row in visible:
        rid = str(row.get("id", ""))
        h = hidden.get(rid)
        if not h:
            continue
        rows.append({"visible": row, "hidden": h})
    if not rows:
        raise RuntimeError("empty joined dataset")
    return rows


def _midpoint(val: Any, default: int = 0) -> int:
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return int(round((float(val[0]) + float(val[1])) / 2.0))
    if isinstance(val, (int, float)):
        return int(val)
    return int(default)


def _build_matrix(rows: Sequence[Dict[str, Any]], clf: PriorityClassifier) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    xs: List[List[float]] = []
    ys: List[int] = []
    ids: List[str] = []
    for obj in rows:
        row = obj["visible"]
        hid = obj["hidden"]
        feat = clf.extract_vector(
            prompt=str(row.get("prompt", "")),
            meta=dict(row.get("meta", {}) or {}),
            slo_ms=_midpoint(row.get("slo_ms_range"), 0),
            max_new_tokens=_midpoint(row.get("max_new_tokens_range"), 0),
            input_tokens_est=int(row.get("input_tokens_est", 0) or 0),
            ttft_target_ms=_midpoint(row.get("ttft_target_ms_range"), 0),
            plant_runtime_ms_ref=_midpoint(row.get("plant_runtime_ms_range"), 0),
        )
        xs.append(feat)
        ys.append(CLASS_TO_IDX[str(hid.get("criticality_ref", "background"))])
        ids.append(str(row.get("id", "")))
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=int), ids


def _normalize_fit(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return (X - mean) / std, mean, std


def _normalize_apply(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (X - mean) / std


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _train_softmax(X: np.ndarray, y: np.ndarray, *, lr: float, epochs: int, reg: float) -> Tuple[np.ndarray, np.ndarray]:
    n, d = X.shape
    c = len(CLASS_ORDER)
    W = np.zeros((c, d), dtype=float)
    b = np.zeros(c, dtype=float)
    Y = np.eye(c, dtype=float)[y]
    for _ in range(epochs):
        logits = X @ W.T + b[None, :]
        P = _softmax_np(logits)
        sample_w = COST_WEIGHTS[y][:, None]
        grad_W = ((sample_w * (P - Y)).T @ X) / float(n) + reg * W
        grad_b = (sample_w * (P - Y)).mean(axis=0)
        W -= lr * grad_W
        b -= lr * grad_b
    return W, b


def _predict_proba(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _softmax_np(X @ W.T + b[None, :])


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    c = len(CLASS_ORDER)
    cm = np.zeros((c, c), dtype=int)
    for yt, yp in zip(y_true.tolist(), y_pred.tolist()):
        cm[int(yt), int(yp)] += 1
    acc = float((y_true == y_pred).mean()) if len(y_true) > 0 else 0.0
    per_class = {}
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
    macro_f1 /= float(c)
    risk = float(np.mean(COST_WEIGHTS[y_true] * (y_true != y_pred).astype(float))) if len(y_true) > 0 else 0.0
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "cost_sensitive_risk": risk,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--visible", default="data/industrial_requests_visible.jsonl")
    parser.add_argument("--hidden", default="data/industrial_labels_hidden.jsonl")
    parser.add_argument("--out", default="artifacts/priority_model_industrial.json")
    parser.add_argument("--report", default="artifacts/priority_model_report.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--lr", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=1200)
    parser.add_argument("--reg", type=float, default=1e-4)
    parser.add_argument("--fit-all", action="store_true")
    args = parser.parse_args()

    visible_path = (ROOT / args.visible).resolve() if not Path(args.visible).is_absolute() else Path(args.visible)
    hidden_path = (ROOT / args.hidden).resolve() if not Path(args.hidden).is_absolute() else Path(args.hidden)
    out_path = (ROOT / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    report_path = (ROOT / args.report).resolve() if not Path(args.report).is_absolute() else Path(args.report)

    rows = _load_dataset(visible_path, hidden_path)
    clf = PriorityClassifier(enabled=True)
    X, y, ids = _build_matrix(rows, clf)
    rng = np.random.default_rng(int(args.seed))
    idx = np.arange(len(y))
    rng.shuffle(idx)

    n_train = int(round(len(idx) * float(args.train_ratio)))
    n_train = max(1, min(len(idx) - 1, n_train))
    tr = idx[:n_train]
    te = idx[n_train:]

    Xtr, mean, std = _normalize_fit(X[tr])
    Xte = _normalize_apply(X[te], mean, std)
    W, b = _train_softmax(Xtr, y[tr], lr=float(args.lr), epochs=int(args.epochs), reg=float(args.reg))

    Pte = _predict_proba(Xte, W, b)
    yhat_te = Pte.argmax(axis=1)
    eval_report = _metrics(y[te], yhat_te)
    eval_report.update({"n_train": int(len(tr)), "n_test": int(len(te))})

    if args.fit_all:
        Xall, mean_all, std_all = _normalize_fit(X)
        W, b = _train_softmax(Xall, y, lr=float(args.lr), epochs=int(args.epochs), reg=float(args.reg))
        mean = mean_all
        std = std_all

    out_obj = {
        "classes": CLASS_ORDER,
        "feature_names": clf.feature_names,
        "feature_mean": mean.tolist(),
        "feature_std": std.tolist(),
        "weights": W.tolist(),
        "bias": b.tolist(),
        "thresholds": {
            "prio2_up": 0.45,
            "prio2_down": 0.30,
            "prio3_up": 0.75,
            "prio3_down": 0.60,
        },
        "criticality_values": PriorityClassifier.PRIOR_VALUES,
        "uncertainty_lambda": 0.20,
        "metadata": {
            "seed": int(args.seed),
            "train_ratio": float(args.train_ratio),
            "fit_all": bool(args.fit_all),
            "visible_path": str(visible_path),
            "hidden_path": str(hidden_path),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(eval_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote model to {out_path}")
    print(f"wrote report to {report_path}")


if __name__ == "__main__":
    main()
