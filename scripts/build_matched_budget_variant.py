from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

CONTRACT_FIELDS = [
    "max_new_tokens_range",
    "slo_ms_range",
    "ttft_target_ms_range",
    "plant_runtime_ms_range",
    "sim_runtime_scale_range",
]

CRIT_TO_NUM = {"background": 0, "important": 1, "critical": 2}


def midpoint(value: Any) -> float:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (float(value[0]) + float(value[1])) / 2.0
    return float(value)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def compute_spread(rows: List[Dict[str, Any]], labels: Dict[str, str]) -> Dict[str, float]:
    stats = defaultdict(lambda: defaultdict(list))
    for row in rows:
        crit = labels[row["id"]]
        stats[crit]["output_budget_mid_tokens"].append(midpoint(row["max_new_tokens_range"]))
        stats[crit]["deadline_mid_ms"].append(midpoint(row["slo_ms_range"]))
        stats[crit]["ttft_target_mid_ms"].append(midpoint(row["ttft_target_ms_range"]))
    means = {crit: {k: statistics.mean(v) for k, v in d.items()} for crit, d in stats.items() if d}
    return {
        key: max(means[c][key] for c in means) - min(means[c][key] for c in means)
        for key in ["output_budget_mid_tokens", "deadline_mid_ms", "ttft_target_mid_ms"]
    }


def compute_correlation_rows(rows: List[Dict[str, Any]], labels: Dict[str, str], setting: str) -> List[Dict[str, Any]]:
    df = pd.DataFrame(
        {
            "criticality_ref": [labels[row["id"]] for row in rows],
            "output_budget_mid_tokens": [midpoint(row["max_new_tokens_range"]) for row in rows],
            "deadline_mid_ms": [midpoint(row["slo_ms_range"]) for row in rows],
            "ttft_target_mid_ms": [midpoint(row["ttft_target_ms_range"]) for row in rows],
            "input_tokens_est": [float(row.get("input_tokens_est", 0) or 0) for row in rows],
            "prompt_char_len": [float(len(str(row.get("prompt", "")))) for row in rows],
        }
    )
    df["criticality_num"] = df["criticality_ref"].map(CRIT_TO_NUM).astype(float)
    out: List[Dict[str, Any]] = []
    for feature in ["output_budget_mid_tokens", "deadline_mid_ms", "ttft_target_mid_ms", "input_tokens_est", "prompt_char_len"]:
        rho = float(df["criticality_num"].corr(df[feature], method="spearman"))
        out.append({"setting": setting, "feature": feature, "spearman_rho": rho})
    return out


def _pooled_permutation(rows: List[Dict[str, Any]], seed: int) -> List[Dict[str, Any]]:
    contracts = [{field: row[field] for field in CONTRACT_FIELDS} for row in rows]
    rng = random.Random(seed)
    rng.shuffle(contracts)
    out_rows = []
    for row, contract in zip(rows, contracts):
        updated = dict(row)
        updated.update(contract)
        out_rows.append(updated)
    return out_rows


def _input_stratified_permutation(rows: List[Dict[str, Any]], seed: int, num_bins: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    df = pd.DataFrame(
        {
            "idx": list(range(len(rows))),
            "input_tokens_est": [float(row.get("input_tokens_est", 0) or 0) for row in rows],
        }
    )
    try:
        bins = pd.qcut(df["input_tokens_est"], q=max(1, int(num_bins)), labels=False, duplicates="drop")
    except Exception:
        bins = pd.Series([0 for _ in range(len(rows))])
    df["bin"] = bins.fillna(0).astype(int)

    out_rows = [dict(row) for row in rows]
    for _, sub in df.groupby("bin", sort=True):
        idxs = [int(x) for x in sub["idx"].tolist()]
        contracts = [{field: rows[i][field] for field in CONTRACT_FIELDS} for i in idxs]
        rng.shuffle(contracts)
        for i, contract in zip(idxs, contracts):
            out_rows[i].update(contract)
    return out_rows


def write_summary_csv(path: Path, orig_spread: Dict[str, float], matched_spread: Dict[str, float], matched_label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "setting",
                "max_classwise_spread_output_budget_mid_tokens",
                "max_classwise_spread_deadline_mid_ms",
                "max_classwise_spread_ttft_target_mid_ms",
            ]
        )
        writer.writerow(
            [
                "deployment_faithful",
                f"{orig_spread['output_budget_mid_tokens']:.1f}",
                f"{orig_spread['deadline_mid_ms']:.1f}",
                f"{orig_spread['ttft_target_mid_ms']:.1f}",
            ]
        )
        writer.writerow(
            [
                matched_label,
                f"{matched_spread['output_budget_mid_tokens']:.1f}",
                f"{matched_spread['deadline_mid_ms']:.1f}",
                f"{matched_spread['ttft_target_mid_ms']:.1f}",
            ]
        )


def write_correlation_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["setting", "feature", "spearman_rho"])
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "setting": row["setting"],
                "feature": row["feature"],
                "spearman_rho": f"{float(row['spearman_rho']):.3f}",
            })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Visible industrial request JSONL")
    parser.add_argument("--labels", required=True, help="Hidden label JSONL")
    parser.add_argument("--output", required=True, help="Output JSONL for matched-budget variant")
    parser.add_argument("--summary_csv", required=True, help="Spread summary CSV path")
    parser.add_argument("--correlation_csv", required=True, help="Correlation summary CSV path")
    parser.add_argument("--mode", choices=["pooled", "input_stratified"], default="pooled")
    parser.add_argument("--num_bins", type=int, default=5, help="Number of input-token bins for input_stratified mode")
    parser.add_argument("--seed", type=int, default=20260324)
    args = parser.parse_args()

    rows = load_jsonl(Path(args.input))
    labels = {obj["id"]: obj["criticality_ref"] for obj in load_jsonl(Path(args.labels))}

    if args.mode == "pooled":
        out_rows = _pooled_permutation(rows, seed=int(args.seed))
        matched_label = "matched_budget_pooled"
    else:
        out_rows = _input_stratified_permutation(rows, seed=int(args.seed), num_bins=int(args.num_bins))
        matched_label = f"matched_budget_input{int(args.num_bins)}"

    save_jsonl(Path(args.output), out_rows)

    orig_spread = compute_spread(rows, labels)
    matched_spread = compute_spread(out_rows, labels)
    write_summary_csv(Path(args.summary_csv), orig_spread=orig_spread, matched_spread=matched_spread, matched_label=matched_label)

    corr_rows = compute_correlation_rows(rows, labels, "deployment_faithful")
    corr_rows.extend(compute_correlation_rows(out_rows, labels, matched_label))
    write_correlation_csv(Path(args.correlation_csv), corr_rows)

    print(f"wrote matched-budget dataset: {args.output}")
    print(f"mode={args.mode}, seed={args.seed}")
    print(f"spread summary: {args.summary_csv}")
    print(f"correlation summary: {args.correlation_csv}")


if __name__ == "__main__":
    main()
