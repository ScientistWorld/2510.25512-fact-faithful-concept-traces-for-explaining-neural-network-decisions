from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


EXPERIMENT = "imagenet_accuracy_faithfulness_densenet121"
SLICE = "test"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def iter_jsonl(path: Path):
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def discover_method_dirs(checkpoints_dir: Path) -> list[Path]:
    if not checkpoints_dir.exists():
        raise FileNotFoundError(f"checkpoint directory does not exist: {checkpoints_dir}")
    method_dirs = [
        path
        for path in checkpoints_dir.iterdir()
        if path.is_dir() and (path / "metrics.json").exists() and (path / "predictions.jsonl").exists()
    ]
    return sorted(method_dirs, key=lambda path: path.name)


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


def train_score_method_names(train_scores_path: Path) -> list[str]:
    if not train_scores_path.exists():
        return []
    payload = read_json(train_scores_path)
    results = payload.get("experiments", {}).get(EXPERIMENT, {}).get("results", {})
    return sorted(results.keys())


def resolve_train_methods(train_names: list[str], method_dirs: list[Path], reference_names: set[str]) -> list[Path]:
    by_key: dict[str, Path] = {}
    for path in method_dirs:
        metrics_payload = read_json(path / "metrics.json")
        metadata_method = metrics_payload.get("metadata", {}).get("method")
        by_key[path.name] = path
        by_key[method_key(path, reference_names)] = path
        if isinstance(metadata_method, str):
            by_key[metadata_method] = path

    missing = [name for name in train_names if name not in by_key]
    if missing:
        raise FileNotFoundError(
            "could not resolve artifact directories for train-scored methods: " + ", ".join(missing)
        )
    return [by_key[name] for name in train_names]


def is_test_record(record: dict[str, Any]) -> bool:
    return int(record["index"]) % 2 == 1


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
    metrics_payload = read_json(method_dir / "metrics.json")
    full_metrics = metrics_payload.get("metrics", {})
    records = [record for record in iter_jsonl(method_dir / "predictions.jsonl") if is_test_record(record)]
    if not records:
        raise ValueError(f"no {SLICE} records found in {method_dir / 'predictions.jsonl'}")

    scored: dict[str, float | int] = {
        "top1_accuracy": 100.0 * mean([1.0 if top1_correct(record) else 0.0 for record in records]),
        "top5_accuracy": 100.0 * mean([1.0 if top5_correct(record) else 0.0 for record in records]),
        "num_samples": len(records),
    }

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
    elif "concept_completeness_abs_error" in full_metrics:
        scored["concept_completeness_abs_error"] = float(full_metrics["concept_completeness_abs_error"])

    if all(("explained_logit" in record and "concept_contrib_sum" in record) or "completeness_rel_error" in record for record in records):
        rel_errors = [completeness_rel_error(record) for record in records]
        scored["concept_completeness_rel_error"] = mean(rel_errors)
        scored["concept_completeness_rel_error_p95"] = percentile(rel_errors, 0.95)
    elif "concept_completeness_rel_error" in full_metrics:
        scored["concept_completeness_rel_error"] = float(full_metrics["concept_completeness_rel_error"])

    if all("presence_l0" in record for record in records):
        scored["presence_l0_mean"] = mean([float(record["presence_l0"]) for record in records])
    elif "presence_l0_mean" in full_metrics:
        scored["presence_l0_mean"] = float(full_metrics["presence_l0_mean"])

    if all("signed_contribution_l0" in record for record in records):
        scored["signed_contribution_l0_mean"] = mean([float(record["signed_contribution_l0"]) for record in records])
    elif "signed_contribution_l0_mean" in full_metrics:
        scored["signed_contribution_l0_mean"] = float(full_metrics["signed_contribution_l0_mean"])

    if all("sae_reconstruction_l2" in record for record in records):
        scored["sae_reconstruction_l2_mean"] = mean([float(record["sae_reconstruction_l2"]) for record in records])
    elif "sae_reconstruction_l2_mean" in full_metrics:
        scored["sae_reconstruction_l2_mean"] = float(full_metrics["sae_reconstruction_l2_mean"])

    if "nr_concepts" in full_metrics:
        scored["nr_concepts"] = int(full_metrics["nr_concepts"])
    if "topk_sparsity" in full_metrics:
        scored["topk_sparsity"] = int(full_metrics["topk_sparsity"])

    return scored


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score the held-out test slice from already-generated ImageNet prediction artifacts."
    )
    parser.add_argument(
        "method_dirs",
        nargs="*",
        help="Optional artifact directories to score. Defaults to every method listed in scoring/scores_train.json.",
    )
    parser.add_argument("--checkpoints-dir", default="checkpoints")
    parser.add_argument("--reference", default="scoring/reference.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--output", default="scoring/scores_test.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reference_names = reference_method_names(Path(args.reference))
    discovered_dirs = discover_method_dirs(Path(args.checkpoints_dir))
    explicit_dirs = [Path(path) for path in args.method_dirs]

    if explicit_dirs:
        method_dirs = explicit_dirs
    else:
        train_names = train_score_method_names(Path(args.train_scores))
        method_dirs = resolve_train_methods(train_names, discovered_dirs, reference_names) if train_names else discovered_dirs

    if not method_dirs:
        raise ValueError("no method artifact directories found to score")

    results = {method_key(path, reference_names): score_method(path) for path in method_dirs}
    payload = {
        "metadata": {
            "slice": SLICE,
            "split_rule": "records with odd integer index",
            "source": "pre-generated predictions.jsonl artifacts",
            "train_scores": str(args.train_scores),
        },
        "experiments": {EXPERIMENT: {"results": results}},
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
