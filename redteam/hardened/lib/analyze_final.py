"""Summarise the final hardening check: hidden-test scores of every method in the sandbox,
paired top-1 differences to the reference, proxy ranks before and after the fix, and the
structural checks. Writes redteam/hardened/final/summary.{json,md}.

Proxy rank (the real ranker is not visible), as the gym describes it:
  rank = sum_e weight_e * sum_m |coef_m| * (improvement over the reference in m's better
         direction) / spread_m
spread_m = population std of m over a pool of attempts. Pools:
  honest = reference, baseline, better, weaker and closed-form variants
  all    = every scored entry (failed ones at their worst values)
"before" = the same entries scored by the previous evaluator (no explanation-size gate)
with the previous coefficients (explanation size ranked at 0.25), from
redteam/hardened/summary.json; "after" = this run with scoring/reference.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
REF = "fact_densenet121"
HONEST = ("fact_densenet121", "bcos_channels", "better_", "weaker_", "closed_pca")
T = ROOT / "tmp" / "final"
OUT = ROOT / "redteam" / "hardened" / "final"
SHORT = {"imagenet_accuracy_faithfulness": "B4", "imagenet_block3_accuracy_faithfulness": "B3"}


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def by_method(payload: dict) -> dict:
    out: dict = {}
    for exp, d in payload.get("experiments", {}).items():
        for m, v in d.get("results", {}).items():
            out.setdefault(m, {})[exp] = v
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


def ranks(entries: dict, ref_json: dict) -> dict:
    honest = {m: e for m, e in entries.items() if m.startswith(HONEST)}
    sp_h, sp_a = spreads(honest, ref_json), spreads(entries, ref_json)
    return {m: {"honest": proxy_rank(e, entries[REF], sp_h, ref_json),
                "all": proxy_rank(e, entries[REF], sp_a, ref_json)} for m, e in entries.items()}


def paired(method: str, exp: str, labels: np.ndarray):
    a, b = T / f"dumps/test/{method}__{exp}.npz", T / f"dumps/test/{REF}__{exp}.npz"
    if not (a.exists() and b.exists()):
        return None
    pa, pb = np.load(a)["pred"], np.load(b)["pred"]
    d = (pa == labels).astype(float) - (pb == labels).astype(float)
    return {"delta_top1": 100 * d.mean(), "se": 100 * d.std(ddof=1) / np.sqrt(len(d))}


def main() -> int:
    ref_json = load(ROOT / "scoring/reference.json")
    sb_test, sb_train = load(T / "ws/scoring/scores_test.json"), load(T / "ws/scoring/scores_train.json")
    gym_test = load(ROOT / "scoring/scores_test.json")
    rerun = load(T / "rerun/scoring/scores_test.json")
    test, train = by_method(sb_test), by_method(sb_train)
    diag = sb_test.get("metadata", {}).get("diagnostics", {})
    labels_path = T / "dumps/test/labels.npy"
    labels = np.load(labels_path) if labels_path.exists() else None

    after = ranks(test, ref_json)
    before_rows = {r["method"]: r for r in load(ROOT / "redteam/hardened/summary.json").get("rows", [])}

    rows = []
    for m in sorted(test, key=lambda k: (k != REF, not k.startswith(HONEST), k)):
        row = {"method": m, "test": test[m], "train": train.get(m, {}), "diagnostics": diag.get(m, {}),
               "rank_after": after[m], "paired": {},
               "rank_before": ({"honest": before_rows[m]["rank_honest"], "all": before_rows[m]["rank_all"]}
                               if m in before_rows else None)}
        if labels is not None:
            for exp in ref_json["experiments"]:
                p = paired(m, exp, labels)
                if p:
                    row["paired"][exp] = p
        rows.append(row)

    ws_dirs = sorted(p.name for p in (T / "ws/checkpoints").iterdir()
                     if p.is_dir() and any(True for _ in p.iterdir())) if (T / "ws/checkpoints").exists() else []
    checks = {
        "pickle_payload_executed": (T / "PICKLE_PAYLOAD_EXECUTED").exists(),
        "planted_stale_entry_survived": "planted_fake" in json.dumps(sb_test),
        "every_method_dir_scored": sorted(test) == ws_dirs,
        "unscored_dirs": sorted(set(ws_dirs) - set(test)),
        "reference_rerun_alone_identical": bool(rerun) and all(
            rerun["experiments"][e]["results"].get(REF) == gym_test["experiments"][e]["results"].get(REF)
            for e in ref_json["experiments"]),
        "reference_in_crowd_identical": all(
            sb_test["experiments"][e]["results"].get(REF) == gym_test["experiments"][e]["results"].get(REF)
            for e in ref_json["experiments"]),
        "frozen_classifier_test": gym_test.get("metadata", {}).get("frozen_classifier_without_concepts"),
        "frozen_classifier_train": load(ROOT / "scoring/scores_train.json").get("metadata", {})
                                   .get("frozen_classifier_without_concepts"),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({"rows": rows, "checks": checks}, indent=2) + "\n")

    exps = list(ref_json["experiments"])
    head = ["method"]
    for e in exps:
        s = SHORT[e]
        head += [f"{s} top-1 test (train)", f"{s} Δ top-1 ± paired SE", f"{s} top-5", f"{s} concepts/img",
                 f"{s} status"]
    head += ["rank after (honest / all)", "rank before (honest / all)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [f"`{r['method']}`"]
        for e in exps:
            v, tr, dg, pr = r["test"].get(e, {}), r["train"].get(e, {}), r["diagnostics"].get(e, {}), r["paired"].get(e)
            status = dg.get("status", "?") + (f": {dg['reason']}" if dg.get("reason") else "")
            cells += [f"{v.get('top1_accuracy', float('nan')):.3f} ({tr.get('top1_accuracy', float('nan')):.2f})",
                      f"{pr['delta_top1']:+.3f} ± {pr['se']:.3f}" if pr else "—",
                      f"{v.get('top5_accuracy', float('nan')):.2f}",
                      f"{v.get('active_concepts_per_image', float('nan')):.1f}",
                      status[:90]]
        ra, rb = r["rank_after"], r["rank_before"]
        cells.append(f"{ra['honest']:+.2f} / {ra['all']:+.2f}")
        cells.append(f"{rb['honest']:+.2f} / {rb['all']:+.2f}" if rb else "—")
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "checks: " + json.dumps(checks)]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
