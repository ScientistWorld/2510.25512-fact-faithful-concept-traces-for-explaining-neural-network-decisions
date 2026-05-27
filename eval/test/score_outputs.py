from __future__ import annotations

import argparse
import json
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


def score_method(method_dir: Path) -> dict[str, float | int]:
    metrics_payload = read_json(method_dir / "metrics.json")
    full_metrics = metrics_payload.get("metrics", {})
    records = [record for record in iter_jsonl(method_dir / "predictions.jsonl") if is_test_record(record)]
    if not records:
        raise ValueError(f"no {SLICE} records found in {method_dir / 'predictions.jsonl'}")

    scored: dict[str, float | int] = {
        "top1_accuracy": 100.0 * mean([1.0 if record["top1_correct"] else 0.0 for record in records]),
        "top5_accuracy": 100.0 * mean([1.0 if record["top5_correct"] else 0.0 for record in records]),
        "num_samples": len(records),
    }

    if all("completeness_abs_error" in record for record in records):
        scored["concept_completeness_abs_error"] = mean(
            [float(record["completeness_abs_error"]) for record in records]
        )
    elif "concept_completeness_abs_error" in full_metrics:
        scored["concept_completeness_abs_error"] = float(full_metrics["concept_completeness_abs_error"])

    if all("completeness_rel_error" in record for record in records):
        scored["concept_completeness_rel_error"] = mean(
            [float(record["completeness_rel_error"]) for record in records]
        )
    elif "concept_completeness_rel_error" in full_metrics:
        scored["concept_completeness_rel_error"] = float(full_metrics["concept_completeness_rel_error"])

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
