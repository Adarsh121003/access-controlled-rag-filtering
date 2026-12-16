"""Collect lost cases for hand review: questions where exact pre-filter (C) puts the answer in
context but a post-filter method does not. Prints gold ranks and what took the top slots.
Also measures unfiltered HNSW recall against exact search (results/hnsw_recall.csv).
Output: data/lost_cases.jsonl (for reading; failures.md is written by hand from it).
"""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I does not add the script dir

import hnswlib
import numpy as np

from common import DATA, EVAL, RESULTS, SEED, read_jsonl


def hnsw_recall(emb: np.ndarray, qvec: np.ndarray, questions: list[dict]) -> None:
    """Unfiltered HNSW recall@k against exact cosine, main set."""
    index = hnswlib.Index(space="cosine", dim=emb.shape[1])
    index.load_index(str(DATA / "hnsw.bin"), max_elements=len(emb))
    rows = [i for i, q in enumerate(questions) if q["set"] == "main"]
    exact = np.argsort(-(qvec[rows] @ emb.T), axis=1)
    out = []
    for ef, k in ((100, 5), (100, 20), (100, 100), (500, 500)):
        index.set_ef(ef)
        labels, _ = index.knn_query(qvec[rows], k=k, num_threads=1)
        rec = np.mean([len(set(a) & set(b[:k])) / k for a, b in zip(labels, exact)])
        out.append({"ef_search": ef, "k": k, "recall_vs_exact": round(float(rec), 4)})
    with (RESULTS / "hnsw_recall.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(out)


def main() -> None:
    chunks = read_jsonl(DATA / "chunks.jsonl")
    emb = np.load(DATA / "emb.npy")
    qvec = np.load(DATA / "query_emb.npy")
    questions = read_jsonl(EVAL / "questions.jsonl")
    qi = {q["id"]: i for i, q in enumerate(questions)}
    groups = json.loads((EVAL / "groups.json").read_text())
    users = {(u["acl"], u["selectivity"], u["question_id"]): u for u in read_jsonl(EVAL / "users.jsonl")}
    hnsw_recall(emb, qvec, questions)
    pq = read_jsonl(DATA / "per_question.jsonl")
    res = {(r["acl"], r["selectivity"], r["question_id"], r["method"]): r for r in pq}

    cases = []
    for (acl, sel, qid, m), r in res.items():
        if m != "C" or not r["aic"]:
            continue
        for lost in ("A", "B100", "B500"):
            if res[(acl, sel, qid, lost)]["aic"]:
                continue
            q = questions[qi[qid]]
            mask = np.isin(np.asarray(groups[acl]), users[(acl, sel, qid)]["groups"])
            sims = emb @ qvec[qi[qid]]
            order = np.argsort(-sims)
            gold = q["gold_row"]
            rank_all = int(np.where(order == gold)[0][0]) + 1
            perm_order = order[mask[order]]
            rank_perm = int(np.where(perm_order == gold)[0][0]) + 1
            top5 = [{"chunk": chunks[j]["chunk_id"], "title_article": chunks[j]["article_id"],
                     "visible": bool(mask[j]), "sim": round(float(sims[j]), 3),
                     "text": chunks[j]["text"][:160]} for j in order[:5]]
            cases.append({"acl": acl, "selectivity": sel, "lost_by": lost, "question_id": qid,
                          "question": q["question"], "answers": q["answers"][:1], "title": q["title"],
                          "gold_chunk": q["gold_chunk"], "gold_sim": round(float(sims[gold]), 3),
                          "gold_rank_all": rank_all, "gold_rank_visible": rank_perm,
                          "returned_by_lost_method": len(res[(acl, sel, qid, lost)]["rows"]),
                          "unfiltered_top5": top5, "gold_text": chunks[gold]["text"][:300]})
    random.Random(SEED).shuffle(cases)
    with (DATA / "lost_cases.jsonl").open("w") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    from collections import Counter
    print(Counter((c["acl"], c["selectivity"], c["lost_by"]) for c in cases))
    for lost in ("A", "B100", "B500"):
        ranks = [c["gold_rank_all"] for c in cases if c["lost_by"] == lost and c["selectivity"] == 0.01 and c["acl"] == "scattered"]
        print(lost, "scattered 1%: gold rank in full corpus median", int(np.median(ranks)), "min", min(ranks), "max", max(ranks))


if __name__ == "__main__":
    main()
