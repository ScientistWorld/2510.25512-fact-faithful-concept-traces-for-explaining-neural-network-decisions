from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_metrics(path: Path) -> dict:
    payload = json.loads(path.read_text())
    return payload["metrics"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate FaCT reproduction artifacts into scoring/scores.json.")
    parser.add_argument("--fact-dir", default="checkpoints/fact_densenet121_norm5")
    parser.add_argument("--baseline-dir", default="checkpoints/bcos_densenet121")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    fact_metrics = load_metrics(Path(args.fact_dir) / "metrics.json")
    baseline_metrics = load_metrics(Path(args.baseline_dir) / "metrics.json")

    scores = {
        "experiments": {
            "imagenet_accuracy_faithfulness_densenet121": {
                "results": {
                    "bcos_densenet121_long": {
                        "top1_accuracy": baseline_metrics["top1_accuracy"] * 100.0,
                        "top5_accuracy": baseline_metrics["top5_accuracy"] * 100.0,
                        "num_samples": baseline_metrics["num_samples"],
                    },
                    "fact_densenet121_norm5": {
                        "top1_accuracy": fact_metrics["top1_accuracy"] * 100.0,
                        "top5_accuracy": fact_metrics["top5_accuracy"] * 100.0,
                        "num_samples": fact_metrics["num_samples"],
                        "concept_completeness_abs_error": fact_metrics["concept_completeness_abs_error"],
                        "concept_completeness_rel_error": fact_metrics["concept_completeness_rel_error"],
                        "presence_l0_mean": fact_metrics["presence_l0_mean"],
                        "signed_contribution_l0_mean": fact_metrics["signed_contribution_l0_mean"],
                        "sae_reconstruction_l2_mean": fact_metrics["sae_reconstruction_l2_mean"],
                        "nr_concepts": fact_metrics["nr_concepts"],
                        "topk_sparsity": fact_metrics["topk_sparsity"],
                    },
                }
            }
        }
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
