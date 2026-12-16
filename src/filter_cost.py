"""How much of the graph does the in-graph filter (method D) walk?

Counts how many times hnswlib calls the permission filter per query (each call is one
candidate chunk the search looked at), for every ACL model and selectivity, on the main
set. Also measures the fixed cost of the Python callback with an always-true filter.
Writes results/filter_calls.csv.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I does not add the script dir

import hnswlib
import numpy as np

from acl import ACL_MODELS, SELECTIVITIES
from common import DATA, EVAL, RESULTS, read_jsonl
from retrieval import K, User
from run import EF


def main() -> None:
    emb = np.load(DATA / "emb.npy")
    qvec = np.load(DATA / "query_emb.npy")
    questions = read_jsonl(EVAL / "questions.jsonl")
    q_row = {q["id"]: i for i, q in enumerate(questions)}
    main_ids = {q["id"] for q in questions if q["set"] == "main"}
    groups = json.loads((EVAL / "groups.json").read_text())
    users = read_jsonl(EVAL / "users.jsonl")
    index = hnswlib.Index(space="cosine", dim=emb.shape[1])
    index.load_index(str(DATA / "hnsw.bin"), max_elements=len(emb))
    index.set_ef(EF)

    rows = []
    for model in ACL_MODELS:
        chunk_groups = np.asarray(groups[model], dtype=np.int32)
        for sel in SELECTIVITIES:
            calls = []
            for u in users:
                if u["acl"] != model or u["selectivity"] != sel or u["question_id"] not in main_ids:
                    continue
                user = User.from_groups(u["groups"], chunk_groups)
                allowed, n = user.allowed, [0]

                def check(label: int) -> bool:
                    n[0] += 1
                    return allowed[label]

                i = q_row[u["question_id"]]
                index.knn_query(qvec[i : i + 1], k=K, num_threads=1, filter=check)
                calls.append(n[0])
            c = np.asarray(calls)
            rows.append({"acl": model, "selectivity": sel, "n_queries": len(c),
                         "filter_calls_p50": int(np.median(c)), "filter_calls_p95": int(np.percentile(c, 95)),
                         "share_of_corpus_p50": round(float(np.median(c)) / len(emb), 4)})

    all_true = [True] * len(emb)
    timing = {}
    for name, kwargs in (("no_filter", {}), ("always_true_filter", {"filter": all_true.__getitem__})):
        for i in range(20):
            index.knn_query(qvec[i : i + 1], k=K, num_threads=1, **kwargs)
        t0 = time.perf_counter()
        for i in range(len(qvec)):
            index.knn_query(qvec[i : i + 1], k=K, num_threads=1, **kwargs)
        timing[name] = (time.perf_counter() - t0) / len(qvec) * 1000
    for r in rows:
        r["no_filter_ms_mean"] = round(timing["no_filter"], 3)
        r["always_true_filter_ms_mean"] = round(timing["always_true_filter"], 3)

    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "filter_calls.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
