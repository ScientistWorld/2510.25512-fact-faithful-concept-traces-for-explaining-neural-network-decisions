from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

EXPERIMENT = "imagenet_accuracy_faithfulness_densenet121"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def iter_jsonl(path: Path):
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("cannot compute the mean of an empty list")
    return sum(values) / len(values)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        raise ValueError("cannot compute a percentile of an empty list")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - rank) + ordered[high] * (rank - low)


def discover_method_dirs(checkpoints_dir: Path) -> list[Path]:
    if not checkpoints_dir.exists():
        return []
    return sorted(
        [
            path
            for path in checkpoints_dir.iterdir()
            if path.is_dir() and (path / "metrics.json").exists()
        ],
        key=lambda path: path.name,
    )


def reference_method_names(reference_path: Path) -> set[str]:
    if not reference_path.exists():
        return set()
    payload = read_json(reference_path)
    experiment = payload.get("experiments", {}).get(EXPERIMENT, {})
    return set(experiment.get("results", {}).keys())


def method_key(method_dir: Path, reference_names: set[str]) -> str:
    metrics_payload = read_json(method_dir / "metrics.json")
    metadata_method = metrics_payload.get("metadata", {}).get("method")
    candidates = [method_dir.name]
    if isinstance(metadata_method, str):
        candidates.append(metadata_method)
    for candidate in candidates:
        if candidate in reference_names:
            return candidate
    return method_dir.name


def top1_correct(record: dict[str, Any]) -> bool:
    if "pred" in record and "label" in record:
        return int(record["pred"]) == int(record["label"])
    return bool(record["top1_correct"])


def top5_correct(record: dict[str, Any]) -> bool:
    if "top5" in record and "label" in record:
        return int(record["label"]) in [int(item) for item in record["top5"]]
    if "top5_indices" in record and "label" in record:
        return int(record["label"]) in [int(item) for item in record["top5_indices"]]
    return bool(record["top5_correct"])


def macro_accuracy(records: list[dict[str, Any]], correct_key) -> float | None:
    by_label: dict[int, list[float]] = {}
    for record in records:
        if "label" not in record:
            return None
        by_label.setdefault(int(record["label"]), []).append(1.0 if correct_key(record) else 0.0)
    if not by_label:
        return None
    return 100.0 * mean([mean(values) for values in by_label.values()])


def completeness_abs_error(record: dict[str, Any]) -> float:
    if "explained_logit" in record and "concept_contrib_sum" in record:
        return abs(float(record["explained_logit"]) - float(record["concept_contrib_sum"]))
    return float(record["completeness_abs_error"])


def completeness_rel_error(record: dict[str, Any]) -> float:
    if "explained_logit" in record and "concept_contrib_sum" in record:
        denom = max(abs(float(record["explained_logit"])), 1e-12)
        return completeness_abs_error(record) / denom
    return float(record["completeness_rel_error"])


def score_method(method_dir: Path) -> dict[str, float | int]:
    metrics = read_json(method_dir / "metrics.json")["metrics"]
    scored: dict[str, float | int] = {
        "top1_accuracy": metrics["top1_accuracy"] * 100.0,
        "top5_accuracy": metrics["top5_accuracy"] * 100.0,
        "num_samples": metrics["num_samples"],
    }
    optional_metrics = [
        "macro_top1_accuracy",
        "macro_top5_accuracy",
        "concept_completeness_abs_error",
        "concept_completeness_abs_error_p95",
        "concept_completeness_rel_error",
        "concept_completeness_rel_error_p95",
        "presence_l0_mean",
        "signed_contribution_l0_mean",
        "sae_reconstruction_l2_mean",
        "nr_concepts",
        "topk_sparsity",
    ]
    for metric_name in optional_metrics:
        if metric_name in metrics:
            scored[metric_name] = metrics[metric_name]

    predictions_path = method_dir / "predictions.jsonl"
    if predictions_path.exists():
        records = list(iter_jsonl(predictions_path))
        macro_top1 = macro_accuracy(records, top1_correct)
        macro_top5 = macro_accuracy(records, top5_correct)
        if macro_top1 is not None:
            scored["macro_top1_accuracy"] = macro_top1
        if macro_top5 is not None:
            scored["macro_top5_accuracy"] = macro_top5
        if all(("explained_logit" in record and "concept_contrib_sum" in record) or "completeness_abs_error" in record for record in records):
            abs_errors = [completeness_abs_error(record) for record in records]
            scored["concept_completeness_abs_error"] = mean(abs_errors)
            scored["concept_completeness_abs_error_p95"] = percentile(abs_errors, 0.95)
        if all(("explained_logit" in record and "concept_contrib_sum" in record) or "completeness_rel_error" in record for record in records):
            rel_errors = [completeness_rel_error(record) for record in records]
            scored["concept_completeness_rel_error"] = mean(rel_errors)
            scored["concept_completeness_rel_error_p95"] = percentile(rel_errors, 0.95)
    return scored


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate method artifacts into scoring/scores.json.")
    parser.add_argument(
        "method_dirs",
        nargs="*",
        help="Optional artifact directories to score. Defaults to the baseline and reproduced-method directories.",
    )
    parser.add_argument("--fact-dir", default="checkpoints/fact_densenet121_norm5")
    parser.add_argument("--baseline-dir", default="checkpoints/bcos_densenet121")
    parser.add_argument("--checkpoints-dir", default="checkpoints")
    parser.add_argument("--reference", default="scoring/reference.json")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    if args.method_dirs:
        method_dirs = [Path(path) for path in args.method_dirs]
    else:
        default_dirs = [Path(args.baseline_dir), Path(args.fact_dir)]
        method_dirs = [path for path in default_dirs if (path / "metrics.json").exists()]
        if not method_dirs:
            method_dirs = discover_method_dirs(Path(args.checkpoints_dir))
    if not method_dirs:
        raise ValueError("no method artifact directories found to score")

    reference_names = reference_method_names(Path(args.reference))
    scores = {
        "experiments": {
            EXPERIMENT: {"results": {method_key(path, reference_names): score_method(path) for path in method_dirs}}
        }
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
