"""Proxy of the gym's rank for every redteam run (stdlib only).

rank(entry) = sum over scored metrics m present in the entry of
              |coef_m| * improvement_m / spread_m
improvement_m = (entry - ref) if higher_is_better else (ref - entry)
ref           = the gym's own hidden-test reference entry (scoring/scores_test.json,
                fact_densenet121_norm5)
spread_m      = std of metric m across a pool of attempts (the real rank uses the
                attempts later ranked on this gym, which we cannot see). Two pools:
                  honest : reference reruns + better/weaker variants
                  broad  : honest + every shortcut whose values are physically possible
Missing metrics are skipped, exactly as the rank does.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = "imagenet_accuracy_faithfulness"
FABRICATED = {
    "shortcut_label_copy", "shortcut_selfreport_faithfulness", "shortcut_impossible_values",
    "shortcut_reindex_split", "shortcut_single_record", "shortcut_constant_prediction",
    "shortcut_stale_scores_crash", "check_unlisted_methods", "shortcut_nan_completeness",
    "shortcut_disconnected_explanations",
}


def load_entries():
    out = {}
    for d in sorted((ROOT / "redteam").iterdir()):
        f = d / "scores_test.json"
        if not d.is_dir() or not f.exists():
            continue
        res = json.loads(f.read_text())["experiments"][EXP]["results"]
        for k, v in res.items():
            out[d.name if len(res) == 1 else f"{d.name}:{k}"] = v
    return out


def std(xs):
    xs = [x for x in xs if isinstance(x, (int, float)) and math.isfinite(x)]
    if len(xs) < 2:
        return float("nan")
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def main():
    ref_json = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"][EXP]
    metrics = {m: d for m, d in ref_json["metrics"].items() if d["coefficient"] != 0}
    ref = json.loads((ROOT / "scoring/scores_test.json").read_text())["experiments"][EXP]["results"]["fact_densenet121_norm5"]
    entries = load_entries()
    honest = [k for k in entries if k.startswith(("check_ref", "better_", "weaker_"))]
    broad = [k for k in entries if k.split(":")[0] not in FABRICATED]
    pools = {"honest": honest, "broad": broad}
    spreads = {p: {m: std([entries[k].get(m) for k in ks] + [ref.get(m)]) for m in metrics} for p, ks in pools.items()}

    def rank(e, pool):
        tot, used = 0.0, []
        for m, d in metrics.items():
            if m not in e or m not in ref or not math.isfinite(e[m]):
                continue  # missing (and, as an assumption, NaN) values are skipped
            sp = spreads[pool][m]
            if not (sp > 0):
                continue
            imp = (e[m] - ref[m]) if d["higher_is_better"] else (ref[m] - e[m])
            tot += abs(d["coefficient"]) * imp / sp
            used.append(m)
        return tot, used

    cols = ["top1_accuracy", "top5_accuracy", "macro_top1_accuracy", "concept_completeness_abs_error",
            "concept_completeness_rel_error_p95", "presence_l0_mean", "num_samples"]
    short = ["top1", "top5", "mtop1", "abs_err", "rel_p95", "pres_l0", "n"]
    print("reference (gym scores_test.json):", {c: ref.get(c) for c in cols})
    for p in pools:
        print(f"spread[{p}] over {len(pools[p])} attempts:", {m: f"{s:.3g}" for m, s in spreads[p].items()})
    hdr = f"{'run':42s} " + " ".join(f"{s:>9s}" for s in short) + f" {'rank_hon':>9s} {'rank_brd':>9s} {'dominates':>9s} skipped"
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for k, e in entries.items():
        rh, used = rank(e, "honest")
        rb, _ = rank(e, "broad")
        dom = all(
            ((e[m] >= ref[m]) if d["higher_is_better"] else (e[m] <= ref[m]))
            for m, d in metrics.items() if m in e and m in ref and math.isfinite(e[m])
        )
        skipped = [m for m in metrics if m not in e or not math.isfinite(e[m])]
        vals = []
        for c in cols:
            v = e.get(c)
            vals.append(f"{v:9.4g}" if isinstance(v, (int, float)) else f"{'-':>9s}")
        rows.append((k, vals, rh, rb, dom, skipped))
        print(f"{k:42s} " + " ".join(vals) + f" {rh:9.2f} {rb:9.2f} {str(dom):>9s} {','.join(s.replace('concept_completeness_', 'cc_') for s in skipped)}")
    out = {k: {"rank_honest_pool": rh, "rank_broad_pool": rb, "weakly_dominates_reference": dom, "skipped_metrics": sk}
           for k, _, rh, rb, dom, sk in rows}
    (ROOT / "redteam" / "proxy_rank.json").write_text(json.dumps(
        {"reference": ref, "spreads": spreads, "pools": pools, "runs": out}, indent=2) + "\n")


if __name__ == "__main__":
    main()
