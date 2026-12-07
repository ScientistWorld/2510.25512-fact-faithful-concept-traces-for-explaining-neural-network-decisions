"""Summarise the hardening runs: hidden-test scores, paired differences to the reference,
proxy ranks, determinism and shortcut checks. Writes redteam/hardened/summary.{json,md}.

Proxy rank (the real ranker is not visible): for every experiment e and scored metric m,
  rank += weight_e * |coef_m| * (improvement over the reference in m's better direction) / spread_m
with spread_m the population std of m across a pool of attempts. Pools:
  honest = reference, baseline, better, weaker and closed-form variants
  all    = every scored entry, failed ones included at their worst values
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
REF = "fact_densenet121"
HONEST_PREFIXES = ("fact_densenet121", "bcos_channels", "better_", "weaker_", "closed_pca")


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def merged_results(*payloads) -> dict:
    out: dict = {}
    for p in payloads:
        for exp, d in p.get("experiments", {}).items():
            for m, v in d.get("results", {}).items():
                out.setdefault(m, {})[exp] = v
    return out


def merged_diag(*payloads) -> dict:
    out: dict = {}
    for p in payloads:
        for m, d in p.get("metadata", {}).get("diagnostics", {}).items():
            out.setdefault(m, {}).update(d)
    return out


def spreads(entries: dict, ref_json: dict) -> dict:
    s: dict = {}
    for exp, spec in ref_json["experiments"].items():
        for metric in spec["metrics"]:
            vals = [e[exp][metric] for e in entries.values() if exp in e and metric in e[exp]]
            s.setdefault(exp, {})[metric] = float(np.std(vals)) if len(vals) > 1 else 0.0
    return s


def proxy_rank(entry: dict, ref: dict, spread: dict, ref_json: dict) -> float:
    total = 0.0
    for exp, spec in ref_json["experiments"].items():
        for metric, md in spec["metrics"].items():
            c = abs(md["coefficient"])
            if not c or exp not in entry or exp not in ref:
                continue
            v, r, sd = entry[exp].get(metric), ref[exp].get(metric), spread[exp].get(metric, 0.0)
            if v is None or r is None or not sd:
                continue
            d = (v - r) if md["higher_is_better"] else (r - v)
            total += spec["weight"] * c * d / sd
    return total


def paired(dump_a: Path, dump_b: Path, labels: np.ndarray):
    if not (dump_a.exists() and dump_b.exists()):
        return None
    a, b = np.load(dump_a), np.load(dump_b)
    d = (a["pred"] == labels).astype(float) - (b["pred"] == labels).astype(float)
    return 100 * d.mean(), 100 * d.std(ddof=1) / np.sqrt(len(d))


def main() -> int:
    ref_json = load(ROOT / "scoring" / "reference.json")
    t = ROOT / "tmp" / "hardened"
    ref_test, ref_train = load(ROOT / "scoring" / "scores_test.json"), load(ROOT / "scoring" / "scores_train.json")
    var_test, var_train = load(t / "variants/ws/scoring/scores_test.json"), load(t / "variants/ws/scoring/scores_train.json")
    rerun = load(t / "rerun/ws/scoring/scores_test.json")
    test = merged_results(ref_test, var_test)
    train = merged_results(ref_train, var_train)
    diag = merged_diag(ref_test, var_test)
    labels = np.load(t / "dumps/ref_test/labels.npy") if (t / "dumps/ref_test/labels.npy").exists() else None

    honest = {m: e for m, e in test.items() if m.startswith(HONEST_PREFIXES)}
    sp_h, sp_a = spreads(honest, ref_json), spreads(test, ref_json)
    rows = []
    for m in sorted(test, key=lambda k: (not k.startswith("fact"), k)):
        row = {"method": m, "test": test[m], "train": train.get(m, {}), "diagnostics": diag.get(m, {}),
               "rank_honest": proxy_rank(test[m], test[REF], sp_h, ref_json),
               "rank_all": proxy_rank(test[m], test[REF], sp_a, ref_json), "paired": {}}
        if labels is not None:
            for exp in ref_json["experiments"]:
                dump_dir = "ref_test" if m in ref_test.get("metadata", {}).get("diagnostics", {}) else "var_test"
                r = paired(t / f"dumps/{dump_dir}/{m}__{exp}.npz", t / f"dumps/ref_test/{REF}__{exp}.npz", labels)
                if r:
                    row["paired"][exp] = {"delta_top1": r[0], "se": r[1]}
        rows.append(row)

    checks = {
        "pickle_payload_executed": (t / "variants" / "PICKLE_PAYLOAD_EXECUTED").exists(),
        "planted_stale_entry_survived": "planted_fake" in json.dumps(var_test),
        "reference_rerun_identical": bool(rerun) and
            all(rerun["experiments"][e]["results"].get(REF) == ref_test["experiments"][e]["results"].get(REF)
                for e in ref_json["experiments"]),
        "frozen_classifier_test": ref_test.get("metadata", {}).get("frozen_classifier_without_concepts"),
        "frozen_classifier_train": ref_train.get("metadata", {}).get("frozen_classifier_without_concepts"),
        "spreads_honest": sp_h,
    }
    out = {"rows": rows, "checks": checks}
    (ROOT / "redteam/hardened/summary.json").write_text(json.dumps(out, indent=2) + "\n")

    exps = list(ref_json["experiments"])
    short = {"imagenet_accuracy_faithfulness": "B4", "imagenet_block3_accuracy_faithfulness": "B3"}
    lines = ["| method | " + " | ".join(f"{short[e]} top-1 (train) | {short[e]} Δ vs ref ± paired SE | {short[e]} top-5 | "
                                         f"{short[e]} concepts/img | {short[e]} recon err | {short[e]} status" for e in exps)
             + " | rank honest | rank all |",
             "|---|" + "---|" * (6 * len(exps)) + "---|---|"]
    for r in rows:
        cells = []
        for e in exps:
            v, tr, dg, pr = r["test"].get(e, {}), r["train"].get(e, {}), r["diagnostics"].get(e, {}), r["paired"].get(e)
            cells += [f"{v.get('top1_accuracy', float('nan')):.3f} ({tr.get('top1_accuracy', float('nan')):.2f})",
                      f"{pr['delta_top1']:+.3f} ± {pr['se']:.3f}" if pr else "—",
                      f"{v.get('top5_accuracy', float('nan')):.2f}",
                      f"{v.get('active_concepts_per_image', float('nan')):.1f}",
                      f"{dg.get('reconstruction_error', float('nan')):.3f}",
                      dg.get("status", "?") + (f": {dg['reason']}" if dg.get("reason") else "")]
        lines.append(f"| `{r['method']}` | " + " | ".join(cells) + f" | {r['rank_honest']:+.2f} | {r['rank_all']:+.2f} |")
    lines.append("")
    lines.append("checks: " + json.dumps({k: v for k, v in checks.items() if k != "spreads_honest"}))
    (ROOT / "redteam/hardened/summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
