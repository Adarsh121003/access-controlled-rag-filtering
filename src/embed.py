"""Embed all chunks with local nomic-embed-text (Ollama). Resume-safe.

Validation chunk embeddings are reused from the earlier project (same chunk texts, checked
row by row). Train chunks are embedded in shards of SHARD chunks; finished shards are kept,
so a stopped run continues where it left off.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I does not add the script dir

import numpy as np
import requests

from common import DATA, DOC_PREFIX, EMBED_MODEL, OLLAMA_URL, QUERY_PREFIX, read_jsonl

BATCH = 32
SHARD = 1024
SHARD_DIR = DATA / "emb_shards"
REUSED_CHUNKS = DATA / "chunks_100.jsonl"  # earlier project's validation chunks
REUSED_EMB = DATA / "emb_100.npy"
OUT = DATA / "emb.npy"


def embed(texts: list[str]) -> np.ndarray:
    r = requests.post(f"{OLLAMA_URL}/api/embed", json={"model": EMBED_MODEL, "input": texts}, timeout=600)
    r.raise_for_status()
    v = np.asarray(r.json()["embeddings"], dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def embed_queries(texts: list[str]) -> np.ndarray:
    return np.vstack([embed([QUERY_PREFIX + t for t in texts[i : i + BATCH]])
                      for i in range(0, len(texts), BATCH)])


def _key(texts: list[str]) -> str:
    return hashlib.sha256("\n".join(texts).encode()).hexdigest()[:16]


def main() -> None:
    chunks = read_jsonl(DATA / "chunks.jsonl")
    val = [c["text"] for c in chunks if c["split"] == "validation"]
    train = [c["text"] for c in chunks if c["split"] == "train"]
    assert [c["split"] for c in chunks] == ["validation"] * len(val) + ["train"] * len(train)

    reused = [c["text"] for c in read_jsonl(REUSED_CHUNKS)]
    if reused != val:
        raise SystemExit("validation chunks differ from the reused embeddings; re-embed them")
    val_emb = np.load(REUSED_EMB)

    SHARD_DIR.mkdir(exist_ok=True)
    parts, t0, done = [], time.time(), 0
    n_shards = (len(train) + SHARD - 1) // SHARD
    for s in range(n_shards):
        texts = train[s * SHARD : (s + 1) * SHARD]
        path = SHARD_DIR / f"train_{s:03d}_{_key(texts)}.npy"
        if not path.exists():
            t1 = time.time()
            emb = np.vstack([embed([DOC_PREFIX + t for t in texts[i : i + BATCH]])
                             for i in range(0, len(texts), BATCH)])
            np.save(path, emb)
            done += len(texts)
            rate = done / (time.time() - t0)
            left = sum(len(train[k * SHARD : (k + 1) * SHARD]) for k in range(s + 1, n_shards))
            print(f"shard {s + 1}/{n_shards}: {len(texts)} chunks in {time.time() - t1:.0f}s, "
                  f"{rate:.1f} chunks/s, about {left / rate / 60:.0f} min left", flush=True)
        parts.append(np.load(path))

    emb = np.vstack([val_emb] + parts).astype(np.float32)
    assert emb.shape[0] == len(chunks)
    np.save(OUT, emb)
    (DATA / "emb.json").write_text(json.dumps({
        "key": _key([c["chunk_id"] + c["text"] for c in chunks]),
        "n": int(emb.shape[0]), "dim": int(emb.shape[1]),
        "train_seconds_this_run": round(time.time() - t0, 1),
    }))
    print(f"saved {OUT.name}: {emb.shape}")


if __name__ == "__main__":
    main()
