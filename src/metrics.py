"""Answer-in-context, recall against the exact ceiling, bootstrap intervals, McNemar and Holm."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
from scipy.stats import binomtest

from common import SEED, normalize_answer


def context_runs(ids: Sequence[str], chunks: Mapping[str, dict]) -> list[str]:
    """Join retrieved chunks that are neighbours in the same article, in document order."""
    items = sorted((chunks[i]["article_id"], chunks[i]["idx"], chunks[i]["text"]) for i in set(ids))
    runs: list[str] = []
    prev = None
    for art, idx, text in items:
        if prev is not None and prev == (art, idx - 1):
            runs[-1] += " " + text
        else:
            runs.append(text)
        prev = (art, idx)
    return runs


def answer_in_context(answers: Sequence[str], ids: Sequence[str], chunks: Mapping[str, dict]) -> bool:
    golds = [g for g in (normalize_answer(a) for a in answers) if g]
    runs = [normalize_answer(r) for r in context_runs(ids, chunks)]
    return any(g in r for g in golds for r in runs)


def recall_vs(found: Sequence[int], ceiling: Sequence[int]) -> float:
    """Share of the exact pre-filter top-k that the method also returned."""
    if not ceiling:
        return 1.0
    return len(set(found) & set(ceiling)) / len(ceiling)


def leaks(found: Sequence[int], mask: np.ndarray) -> int:
    """Number of returned chunks the user may not see."""
    return sum(1 for r in found if not mask[r])


def bootstrap_ci(values: Sequence[float], n: int = 1000, seed: int = SEED) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> dict:
    """Exact two-sided McNemar test on paired outcomes."""
    a_only = sum(1 for x, y in zip(a, b) if x and not y)
    b_only = sum(1 for x, y in zip(a, b) if y and not x)
    n = a_only + b_only
    p = 1.0 if n == 0 else binomtest(a_only, n, 0.5).pvalue
    return {"a_only": a_only, "b_only": b_only, "p_value": float(p)}


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted
