"""Score the runs: answer-in-context@5, recall vs the exact ceiling, short/empty rates, latency, leaks.

Writes results/summary.csv (every method), results/stats.csv (paired tests with Holm
correction), results/leaks.csv and results/summary.md (main tables).
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I does not add the script dir

import numpy as np

from acl import ACL_MODELS, SELECTIVITIES
from common import DATA, EVAL, RESULTS, read_jsonl
from metrics import answer_in_context, bootstrap_ci, holm, leaks, mcnemar_exact, recall_vs
from retrieval import K

MAIN_METHODS = ["A", "B20", "B100", "B500", "C", "D", "E"]
COMPARISONS = [("A", "D"), ("B100", "D"), ("A", "C"), ("D", "C")]


def load():
    chunks = read_jsonl(DATA / "chunks.jsonl")
    questions = {q["id"]: q for q in read_jsonl(EVAL / "questions.jsonl")}
    groups = json.loads((EVAL / "groups.json").read_text())
    runs = read_jsonl(DATA / "runs.jsonl")
    return chunks, questions, groups, runs


def score(chunks, questions, groups, runs):
    by_id = {c["chunk_id"]: c for c in chunks}
    ids = [c["chunk_id"] for c in chunks]
    ceiling = {(r["acl"], r["selectivity"], r["question_id"]): r["rows"] for r in runs if r["method"] == "C"}
    users = {(u["acl"], u["selectivity"], u["question_id"]): set(u["groups"])
             for u in read_jsonl(EVAL / "users.jsonl")}
    chunk_groups = {m: np.asarray(groups[m]) for m in ACL_MODELS}
    masks: dict = {}
    for r in runs:
        key = (r["acl"], r["selectivity"], r["question_id"])
        q = questions[r["question_id"]]
        # Check leaks independently of the retrieval code: recompute the mask from the user's groups.
        if key not in masks:
            masks[key] = np.isin(chunk_groups[r["acl"]], list(users[key]))
        mask = masks[key]
        r["leaks"] = leaks(r["rows"], mask)
        r["aic"] = answer_in_context(q["answers"], [ids[x] for x in r["rows"]], by_id)
        r["gold_found"] = q["gold_row"] in r["rows"]
        r["recall_c"] = recall_vs(r["rows"], ceiling[key])
        r["n"] = len(r["rows"])
    return runs


def summarise(runs, n_chunks: int):
    cells = defaultdict(list)
    for r in runs:
        cells[(r["acl"], r["selectivity"], r["set"], r["method"])].append(r)
    out = []
    for (acl, sel, qset, method), rs in sorted(cells.items(), key=lambda x: (x[0][0], -x[0][1], x[0][2], x[0][3])):
        aic = [float(r["aic"]) for r in rs]
        lo, hi = bootstrap_ci(aic)
        lat = np.array([r["latency_ms"] for r in rs])
        out.append({
            "acl": acl, "selectivity": sel, "set": qset, "method": method, "n_questions": len(rs),
            "visible_share_mean": round(float(np.mean([r["visible_chunks"] for r in rs])) / n_chunks, 4),
            "answer_in_context": round(float(np.mean(aic)), 4), "aic_ci_low": round(lo, 4), "aic_ci_high": round(hi, 4),
            "recall_vs_C": round(float(np.mean([r["recall_c"] for r in rs])), 4),
            "short_rate": round(float(np.mean([r["n"] < K for r in rs])), 4),
            "empty_rate": round(float(np.mean([r["n"] == 0 for r in rs])), 4),
            "mean_chunks": round(float(np.mean([r["n"] for r in rs])), 2),
            "latency_p50_ms": round(float(np.percentile(lat, 50)), 3),
            "latency_p95_ms": round(float(np.percentile(lat, 95)), 3),
            "leaks": int(sum(r["leaks"] for r in rs)),
        })
    return out


def paired_tests(runs):
    outcome = {(r["acl"], r["selectivity"], r["method"], r["question_id"]): r["aic"]
               for r in runs if r["set"] == "main"}
    qids = sorted({r["question_id"] for r in runs if r["set"] == "main"})
    tests = []
    for acl in ACL_MODELS:
        for sel in SELECTIVITIES:
            for a, b in COMPARISONS:
                xa = [outcome[(acl, sel, a, q)] for q in qids]
                xb = [outcome[(acl, sel, b, q)] for q in qids]
                t = mcnemar_exact(xa, xb)
                tests.append({"acl": acl, "selectivity": sel, "method_a": a, "method_b": b,
                              "aic_a": round(float(np.mean(xa)), 4), "aic_b": round(float(np.mean(xb)), 4),
                              "a_only": t["a_only"], "b_only": t["b_only"], "p_value": t["p_value"]})
    for t, p in zip(tests, holm([t["p_value"] for t in tests])):
        t["p_holm"] = p
        t["significant_0.05"] = p < 0.05
    for t in tests:
        t["p_value"] = float(f"{t['p_value']:.3g}")
        t["p_holm"] = float(f"{t['p_holm']:.3g}")
    return tests


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def markdown(summary, tests) -> str:
    lines = []
    for acl in ACL_MODELS:
        lines += [f"### ACL model: {acl}", "",
                  "| Visible | Method | Answer in context@5 (95% CI) | Recall@5 vs C | Short (<5) | Empty | p50 ms | p95 ms |",
                  "|---|---|---|---|---|---|---|---|"]
        for sel in SELECTIVITIES:
            for m in MAIN_METHODS:
                s = next(x for x in summary if x["acl"] == acl and x["selectivity"] == sel
                         and x["set"] == "main" and x["method"] == m)
                lines.append(
                    f"| {sel:.0%} (actual {s['visible_share_mean']:.1%}) | {m} | {s['answer_in_context']:.1%} "
                    f"({s['aic_ci_low']:.1%}-{s['aic_ci_high']:.1%}) | {s['recall_vs_C']:.1%} | "
                    f"{s['short_rate']:.1%} | {s['empty_rate']:.1%} | {s['latency_p50_ms']:.2f} | {s['latency_p95_ms']:.2f} |")
        lines.append("")
    lines += ["### Paired McNemar tests on answer in context (Holm-corrected across all rows)", "",
              "| ACL | Visible | A vs B | AIC A | AIC B | only A | only B | p (Holm) |", "|---|---|---|---|---|---|---|---|"]
    for t in tests:
        lines.append(f"| {t['acl']} | {t['selectivity']:.0%} | {t['method_a']} vs {t['method_b']} | {t['aic_a']:.1%} | "
                     f"{t['aic_b']:.1%} | {t['a_only']} | {t['b_only']} | {t['p_holm']:.3g} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    chunks, questions, groups, runs = load()
    runs = score(chunks, questions, groups, runs)
    summary = summarise(runs, len(chunks))
    tests = paired_tests(runs)
    RESULTS.mkdir(exist_ok=True)
    write_csv(RESULTS / "summary.csv", summary)
    write_csv(RESULTS / "stats.csv", tests)
    leak_rows = [{"acl": s["acl"], "selectivity": s["selectivity"], "set": s["set"], "method": s["method"],
                  "leaked_chunks": s["leaks"], "answer_in_context": s["answer_in_context"]}
                 for s in summary]
    write_csv(RESULTS / "leaks.csv", leak_rows)
    total_leaks = sum(r["leaked_chunks"] for r in leak_rows)
    forbidden_aic = max(r["answer_in_context"] for r in leak_rows if r["set"] == "forbidden")
    md = markdown(summary, tests)
    md += f"\nLeaked chunks over all runs (main + forbidden sets): {total_leaks}. "
    md += f"Highest answer-in-context on the forbidden set: {forbidden_aic:.1%}.\n"
    (RESULTS / "summary.md").write_text(md)
    # Per-question outcomes for failure analysis (small: main set, main methods only).
    keep = [{k: r[k] for k in ("acl", "selectivity", "question_id", "method", "rows", "aic", "n", "latency_ms")}
            for r in runs if r["set"] == "main" and r["method"] in MAIN_METHODS]
    with (DATA / "per_question.jsonl").open("w") as f:
        for r in keep:
            f.write(json.dumps(r) + "\n")
    print(md)


if __name__ == "__main__":
    main()
