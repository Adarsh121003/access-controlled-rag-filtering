"""Run every retrieval method for every test question, ACL model and selectivity level.

Search runs single-threaded (BLAS and hnswlib). Timed: the search call only, with the method order shuffled per query (seed 42). Not timed:
query embedding and resolving the user's groups into a permission mask (same for all
methods). A warm-up pass runs before timing.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import hashlib
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I does not add the script dir

import hnswlib
import numpy as np
from tqdm import tqdm

from acl import ACL_MODELS, SELECTIVITIES
from common import DATA, EVAL, RESULTS, SEED, environment, read_jsonl
from embed import embed_queries
from retrieval import (HNSW_EF_CONSTRUCTION, HNSW_M, HNSW_SEED, K, GroupIndexes, User, build_hnsw,
                       in_graph_filter, post_filter, pre_filter_exact)

EF = 100                       # ef_search for the main table
EF_SWEEP = (20, 50, 200, 400)  # extra ef_search values for A and D
OVERFETCH = (20, 100, 500)
WARMUP = 20


def methods(emb, index, per_group):
    m = {
        "A": lambda q, u: post_filter(index, q, u, fetch=K, ef=EF),
        **{f"B{n}": (lambda n: lambda q, u: post_filter(index, q, u, fetch=n, ef=EF))(n) for n in OVERFETCH},
        "C": lambda q, u: pre_filter_exact(emb, q, u),
        "D": lambda q, u: in_graph_filter(index, q, u, ef=EF),
        "E": lambda q, u: per_group.search(q, u, ef=EF),
    }
    for ef in EF_SWEEP:
        m[f"A_ef{ef}"] = (lambda ef: lambda q, u: post_filter(index, q, u, fetch=K, ef=ef))(ef)
        m[f"D_ef{ef}"] = (lambda ef: lambda q, u: in_graph_filter(index, q, u, ef=ef))(ef)
    return m


def load_index(emb: np.ndarray) -> tuple[hnswlib.Index, float]:
    key = hashlib.sha256(emb.tobytes()).hexdigest()[:16] + f"_M{HNSW_M}_efc{HNSW_EF_CONSTRUCTION}_s{HNSW_SEED}"
    path, meta = DATA / "hnsw.bin", DATA / "hnsw.json"
    if path.exists() and meta.exists() and json.loads(meta.read_text())["key"] == key:
        index = hnswlib.Index(space="cosine", dim=emb.shape[1])
        index.load_index(str(path), max_elements=len(emb))
        return index, json.loads(meta.read_text())["build_seconds"]
    t0 = time.time()
    index = build_hnsw(emb)
    secs = round(time.time() - t0, 1)
    index.save_index(str(path))
    meta.write_text(json.dumps({"key": key, "build_seconds": secs}))
    return index, secs


def query_vectors(questions: list[dict]) -> np.ndarray:
    texts = [q["question"] for q in questions]
    key = hashlib.sha256("\n".join(texts).encode()).hexdigest()[:16]
    path, meta = DATA / "query_emb.npy", DATA / "query_emb.json"
    if path.exists() and meta.exists() and json.loads(meta.read_text())["key"] == key:
        return np.load(path)
    v = embed_queries(texts)
    np.save(path, v)
    meta.write_text(json.dumps({"key": key}))
    return v


def main() -> None:
    chunks = read_jsonl(DATA / "chunks.jsonl")
    emb = np.load(DATA / "emb.npy")
    assert len(emb) == len(chunks)
    questions = read_jsonl(EVAL / "questions.jsonl")
    qvec = query_vectors(questions)
    q_row = {q["id"]: i for i, q in enumerate(questions)}
    q_set = {q["id"]: q["set"] for q in questions}
    groups = json.loads((EVAL / "groups.json").read_text())
    users = read_jsonl(EVAL / "users.jsonl")

    index, build_secs = load_index(emb)
    rows_out = []
    rng = random.Random(SEED)
    for model in ACL_MODELS:
        chunk_groups = np.asarray(groups[model], dtype=np.int32)
        per_group = GroupIndexes(emb, chunk_groups)
        ms = methods(emb, index, per_group)
        for sel in SELECTIVITIES:
            batch = [u for u in users if u["acl"] == model and u["selectivity"] == sel]
            resolved = [User.from_groups(u["groups"], chunk_groups) for u in batch]
            for u, user in zip(batch[:WARMUP], resolved[:WARMUP]):
                q = qvec[q_row[u["question_id"]] : q_row[u["question_id"]] + 1]
                for fn in ms.values():
                    fn(q, user)
            for u, user in tqdm(list(zip(batch, resolved)), desc=f"{model} {sel:.0%}"):
                i = q_row[u["question_id"]]
                q = qvec[i : i + 1]
                # Shuffle the method order per query so no method always pays the cold-cache cost.
                order = list(ms.items())
                rng.shuffle(order)
                for name, fn in order:
                    t0 = time.perf_counter_ns()
                    found = fn(q, user)
                    ms_taken = (time.perf_counter_ns() - t0) / 1e6
                    rows_out.append({
                        "acl": model, "selectivity": sel, "set": q_set[u["question_id"]],
                        "question_id": u["question_id"], "method": name, "rows": found,
                        "latency_ms": round(ms_taken, 4), "visible_chunks": u["visible_chunks"],
                    })

    RESULTS.mkdir(exist_ok=True)
    with (DATA / "runs.jsonl").open("w") as f:
        for r in rows_out:
            f.write(json.dumps(r) + "\n")
    env = environment()
    env.update({
        "n_chunks": len(chunks), "dim": int(emb.shape[1]), "k": K,
        "hnsw": {"M": HNSW_M, "ef_construction": HNSW_EF_CONSTRUCTION, "seed": HNSW_SEED,
                 "build_seconds": build_secs, "space": "cosine"},
        "ef_search_main": EF, "ef_search_sweep": list(EF_SWEEP), "overfetch_n": list(OVERFETCH),
        "search_threads": 1, "warmup_queries": WARMUP, "method_order": "shuffled per query, seed 42",
        "timed": "search call only; query embedding and permission-mask building excluded",
        "embedding_seconds": json.loads((DATA / "emb.json").read_text()),
    })
    (RESULTS / "environment.json").write_text(json.dumps(env, indent=2))
    print(f"wrote {len(rows_out)} runs")


if __name__ == "__main__":
    main()
