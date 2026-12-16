"""Simulated permissions (ACL) and the test sets.

Two ACL models, both with G = 100 groups:
- clustered: each article belongs to one group; its chunks inherit the group
  (permissions follow documents, as with folder or site permissions).
- scattered: each chunk gets its own random group (permissions spread across topics).

Each test question gets its own simulated user per ACL model and selectivity level.
The user holds the gold chunk's group (main set) or explicitly not (forbidden set), plus
random other groups until the visible share of chunks reaches the target.
"""

from __future__ import annotations

import bisect
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I does not add the script dir

import numpy as np

from common import DATA, EVAL, SEED, normalize_answer, read_jsonl, write_jsonl
from data import load_corpus

N_GROUPS = 100
SELECTIVITIES = (0.5, 0.1, 0.01)
ACL_MODELS = ("clustered", "scattered")
N_MAIN = 300
N_FORBIDDEN = 100


def assign_groups(chunks: list[dict], n_groups: int = N_GROUPS, seed: int = SEED) -> dict[str, np.ndarray]:
    """Return a group id per chunk for each ACL model."""
    rng = np.random.default_rng(seed)
    n_articles = max(c["article_id"] for c in chunks) + 1
    article_group = rng.integers(0, n_groups, size=n_articles)
    clustered = np.array([article_group[c["article_id"]] for c in chunks], dtype=np.int32)
    scattered = rng.integers(0, n_groups, size=len(chunks)).astype(np.int32)
    return {"clustered": clustered, "scattered": scattered}


def make_user(group_sizes: np.ndarray, target: float, must: int | None, never: int | None,
              rng: random.Random) -> list[int]:
    """Pick groups until the visible chunk share reaches `target`.

    `must` is always included, `never` is always excluded. The last group is kept only if
    that brings the share closer to the target.
    """
    total = int(group_sizes.sum())
    goal = target * total
    chosen = [must] if must is not None else []
    seen = sum(int(group_sizes[g]) for g in chosen)
    pool = [g for g in range(len(group_sizes)) if g != must and g != never and group_sizes[g] > 0]
    rng.shuffle(pool)
    for g in pool:
        if seen >= goal:
            break
        nxt = seen + int(group_sizes[g])
        if nxt > goal and abs(nxt - goal) > abs(seen - goal) and chosen:
            break
        chosen.append(g)
        seen = nxt
    return sorted(chosen)


def chunk_at(starts: list[int], offset: int) -> int:
    """Index (within one article) of the chunk whose span holds `offset`."""
    return max(bisect.bisect_right(starts, offset) - 1, 0)


def eligible_questions(df, articles: list[dict], chunks: list[dict], need: int, seed: int = SEED) -> list[dict]:
    """Shuffle all questions (seed) and keep the first `need` whose answer is in exactly one chunk.

    That chunk must be the one holding the answer start (the gold chunk), so a context
    contains the answer if and only if it contains the gold chunk.
    """
    norm_chunks = [normalize_answer(c["text"]) for c in chunks]
    row_of = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    by_art: dict[int, list[dict]] = defaultdict(list)
    for c in chunks:
        by_art[c["article_id"]].append(c)
    starts = {a: [c["start"] for c in cs] for a, cs in by_art.items()}
    art_by_key = {(a["split"], a["title"]): a for a in articles}

    order = list(range(len(df)))
    random.Random(seed).shuffle(order)
    out, tried = [], 0
    for i in order:
        if len(out) == need:
            break
        tried += 1
        row = df.iloc[i]
        art = art_by_key[(row.split, row.title)]
        golds = [str(t) for t in row.answers["text"]]
        norm_golds = [g for g in {normalize_answer(g) for g in golds} if g]
        if not norm_golds:
            continue
        start = art["para_offsets"][art["para_index"][row.context]] + int(row.answers["answer_start"][0])
        gold = by_art[art["article_id"]][chunk_at(starts[art["article_id"]], start)]
        hits = {j for j, t in enumerate(norm_chunks) if any(g in t for g in norm_golds)}
        if hits != {row_of[gold["chunk_id"]]}:
            continue
        out.append({
            "id": row.id, "split": row.split, "question": row.question, "answers": golds,
            "title": row.title, "article_id": art["article_id"], "answer_start": start,
            "gold_chunk": gold["chunk_id"], "gold_row": row_of[gold["chunk_id"]],
        })
    print(f"eligible questions: kept {len(out)} of {tried} tried")
    return out


def main() -> None:
    df, articles = load_corpus()
    chunks = read_jsonl(DATA / "chunks.jsonl")
    groups = assign_groups(chunks)
    questions = eligible_questions(df, articles, chunks, N_MAIN + N_FORBIDDEN)
    for i, q in enumerate(questions):
        q["set"] = "main" if i < N_MAIN else "forbidden"
    write_jsonl(EVAL / "questions.jsonl", questions)

    EVAL.mkdir(exist_ok=True)
    (EVAL / "groups.json").write_text(json.dumps(
        {"n_groups": N_GROUPS, "seed": SEED, **{m: g.tolist() for m, g in groups.items()}}))

    users = []
    rng = random.Random(SEED)
    for model in ACL_MODELS:
        g = groups[model]
        sizes = np.bincount(g, minlength=N_GROUPS)
        for sel in SELECTIVITIES:
            for q in questions:
                gold_group = int(g[q["gold_row"]])
                main = q["set"] == "main"
                chosen = make_user(sizes, sel, gold_group if main else None,
                                   None if main else gold_group, rng)
                visible = int(sizes[chosen].sum())
                users.append({
                    "question_id": q["id"], "acl": model, "selectivity": sel, "groups": chosen,
                    "visible_chunks": visible, "visible_share": round(visible / len(chunks), 5),
                })
    write_jsonl(EVAL / "users.jsonl", users)
    for model in ACL_MODELS:
        for sel in SELECTIVITIES:
            sh = [u["visible_share"] for u in users if u["acl"] == model and u["selectivity"] == sel]
            print(f"{model:9s} target {sel:5.0%}: visible share mean {np.mean(sh):.2%}, "
                  f"min {min(sh):.2%}, max {max(sh):.2%}")


if __name__ == "__main__":
    main()
