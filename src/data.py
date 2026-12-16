"""Build the corpus: SQuAD v1.1 train + validation, one document per article, ~100-word chunks.

Validation chunks are built exactly as in the earlier adjacent-chunks project, so their
embeddings can be reused. Article ids: validation articles first (0-47), then train articles.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I does not add the script dir

import pandas as pd
import requests

from chunking import chunk_spans
from common import DATA, count_tokens, write_jsonl

BASE_URL = "https://huggingface.co/datasets/rajpurkar/squad/resolve/main/plain_text/"
SPLITS = {
    "validation": ("validation-00000-of-00001.parquet", DATA / "squad_v1.1_validation.parquet"),
    "train": ("train-00000-of-00001.parquet", DATA / "squad_v1.1_train.parquet"),
}
MAX_WORDS, MIN_WORDS = 100, 60
CHUNKS_FILE = DATA / "chunks.jsonl"


def load_split(split: str) -> pd.DataFrame:
    remote, local = SPLITS[split]
    DATA.mkdir(exist_ok=True)
    if not local.exists():
        r = requests.get(BASE_URL + remote, timeout=300)
        r.raise_for_status()
        local.write_bytes(r.content)
    df = pd.read_parquet(local)
    df["split"] = split
    return df


def build_articles(df: pd.DataFrame, first_id: int) -> list[dict]:
    """One document per article: unique paragraphs joined by blank lines, in dataset order."""
    articles: dict[str, dict] = {}
    for row in df.itertuples(index=False):
        art = articles.setdefault(row.title, {"title": row.title, "paragraphs": [], "index": {}})
        if row.context not in art["index"]:
            art["index"][row.context] = len(art["paragraphs"])
            art["paragraphs"].append(row.context)
    out = []
    for i, art in enumerate(articles.values()):
        offsets, pos = [], 0
        for p in art["paragraphs"]:
            offsets.append(pos)
            pos += len(p) + 2
        out.append(
            {
                "article_id": first_id + i,
                "split": df["split"].iloc[0],
                "title": art["title"],
                "text": "\n\n".join(art["paragraphs"]),
                "para_offsets": offsets,
                "para_index": art["index"],
            }
        )
    return out


def build_chunks(articles: list[dict]) -> list[dict]:
    chunks = []
    for art in articles:
        for idx, sp in enumerate(chunk_spans(art["text"], MAX_WORDS, MIN_WORDS)):
            text = art["text"][sp.start : sp.end]
            chunks.append(
                {
                    "chunk_id": f"a{art['article_id']:03d}_c{idx:03d}",
                    "article_id": art["article_id"],
                    "split": art["split"],
                    "idx": idx,
                    "start": sp.start,
                    "end": sp.end,
                    "n_words": len(text.split()),
                    "n_tokens": count_tokens(text),
                    "text": text,
                }
            )
    return chunks


def load_corpus() -> tuple[pd.DataFrame, list[dict]]:
    val, train = load_split("validation"), load_split("train")
    articles = build_articles(val, 0)
    articles += build_articles(train, len(articles))
    return pd.concat([val, train], ignore_index=True), articles


def main() -> None:
    _, articles = load_corpus()
    chunks = build_chunks(articles)
    write_jsonl(CHUNKS_FILE, chunks)
    n_val = sum(c["split"] == "validation" for c in chunks)
    print(f"articles: {len(articles)}, chunks: {len(chunks)} (validation {n_val}, "
          f"train {len(chunks) - n_val}), mean words "
          f"{sum(c['n_words'] for c in chunks) / len(chunks):.1f}")


if __name__ == "__main__":
    main()
