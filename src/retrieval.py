"""Permission-aware retrieval methods. Every method returns at most K permitted chunk rows.

A  post-filter:            HNSW top-K, then drop chunks the user may not see.
B  post-filter, over-fetch: HNSW top-N, drop non-permitted, keep the first K.
C  pre-filter, exact:       brute-force cosine over only the permitted chunks (ceiling).
D  in-graph filter:         hnswlib search with the permission check inside the graph walk.
E  per-group index:         one HNSW index per group; query the user's groups and merge.
"""

from __future__ import annotations

from dataclasses import dataclass

import hnswlib
import numpy as np

K = 5
HNSW_M = 16
HNSW_EF_CONSTRUCTION = 200
HNSW_SEED = 42
GATHER_LIMIT = 0.3  # method C: share of the corpus below which permitted rows are gathered


def build_hnsw(emb: np.ndarray, labels: np.ndarray | None = None, threads: int = -1) -> hnswlib.Index:
    """Cosine HNSW index. Labels default to row numbers."""
    index = hnswlib.Index(space="cosine", dim=emb.shape[1])
    index.init_index(max_elements=len(emb), M=HNSW_M, ef_construction=HNSW_EF_CONSTRUCTION,
                     random_seed=HNSW_SEED)
    index.add_items(emb, labels if labels is not None else np.arange(len(emb)), num_threads=threads)
    return index


@dataclass
class User:
    """One simulated user's permissions, resolved once before search (not timed)."""

    groups: list[int]
    mask: np.ndarray          # bool per chunk row
    rows: np.ndarray          # permitted chunk rows (sorted)
    allowed: list[bool]       # same as mask, as a Python list for the hnswlib filter callback

    @classmethod
    def from_groups(cls, groups: list[int], chunk_groups: np.ndarray) -> "User":
        mask = np.isin(chunk_groups, groups)
        return cls(groups=list(groups), mask=mask, rows=np.flatnonzero(mask), allowed=mask.tolist())


def post_filter(index: hnswlib.Index, q: np.ndarray, user: User, fetch: int, ef: int, k: int = K) -> list[int]:
    """Methods A (fetch = k) and B (fetch = N > k)."""
    fetch = min(fetch, index.get_current_count())
    index.set_ef(max(ef, fetch))
    labels, _ = index.knn_query(q, k=fetch, num_threads=1)
    return [int(r) for r in labels[0] if user.mask[r]][:k]


def pre_filter_exact(emb: np.ndarray, q: np.ndarray, user: User, k: int = K) -> list[int]:
    """Method C: exact cosine over the permitted rows only (vectors are unit length).

    For a small permitted set, gather those rows and score them. For a large one, scoring
    the whole matrix and then picking the permitted rows is cheaper than copying them.
    """
    rows = user.rows
    if len(rows) == 0:
        return []
    if len(rows) < GATHER_LIMIT * len(emb):
        sims = emb[rows] @ q[0]
    else:
        sims = (emb @ q[0])[rows]
    kk = min(k, len(rows))
    top = np.argpartition(-sims, kk - 1)[:kk]
    top = top[np.argsort(-sims[top], kind="stable")]
    return [int(rows[i]) for i in top]


def in_graph_filter(index: hnswlib.Index, q: np.ndarray, user: User, ef: int, k: int = K) -> list[int]:
    """Method D: hnswlib checks the filter while it walks the graph.

    hnswlib raises if it finds fewer than k permitted items; then fall back to smaller k
    so a short result is reported as short, not as an error.
    """
    index.set_ef(max(ef, k))
    kk = min(k, len(user.rows))
    while kk > 0:
        try:
            labels, _ = index.knn_query(q, k=kk, num_threads=1, filter=user.allowed.__getitem__)
            return [int(r) for r in labels[0]]
        except RuntimeError:
            kk -= 1
    return []


class GroupIndexes:
    """Method E: one HNSW index per group, labelled with global chunk rows."""

    def __init__(self, emb: np.ndarray, chunk_groups: np.ndarray):
        self.emb = emb
        self.indexes: dict[int, hnswlib.Index] = {}
        self.sizes: dict[int, int] = {}
        for g in np.unique(chunk_groups):
            rows = np.flatnonzero(chunk_groups == g)
            self.indexes[int(g)] = build_hnsw(emb[rows], rows)
            self.sizes[int(g)] = len(rows)

    def search(self, q: np.ndarray, user: User, ef: int, k: int = K) -> list[int]:
        found: list[tuple[float, int]] = []
        for g in user.groups:
            index = self.indexes.get(g)
            if index is None:
                continue
            kk = min(k, self.sizes[g])
            index.set_ef(max(ef, kk))
            labels, dists = index.knn_query(q, k=kk, num_threads=1)
            found.extend(zip(dists[0].tolist(), labels[0].tolist()))
        found.sort()
        return [int(r) for _, r in found[:k]]
