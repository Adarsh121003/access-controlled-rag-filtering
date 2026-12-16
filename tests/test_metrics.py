import numpy as np

from acl import make_user
from metrics import answer_in_context, holm, leaks, mcnemar_exact, recall_vs

CHUNKS = {
    "a_c0": {"article_id": 0, "idx": 0, "text": "The tower was built in"},
    "a_c1": {"article_id": 0, "idx": 1, "text": "1889 by Gustave Eiffel."},
    "b_c0": {"article_id": 1, "idx": 0, "text": "Paris is the capital of France."},
}


def test_answer_in_context_uses_squad_normalisation():
    assert answer_in_context(["the CAPITAL"], ["b_c0"], CHUNKS)
    assert not answer_in_context(["Berlin"], ["b_c0"], CHUNKS)


def test_answer_split_over_neighbours_needs_both():
    assert answer_in_context(["built in 1889"], ["a_c1", "a_c0"], CHUNKS)
    assert not answer_in_context(["built in 1889"], ["a_c0", "b_c0"], CHUNKS)


def test_empty_context_has_no_answer():
    assert not answer_in_context(["Paris"], [], CHUNKS)


def test_recall_vs_ceiling():
    assert recall_vs([1, 2, 3], [1, 2, 3, 4, 5]) == 0.6
    assert recall_vs([], []) == 1.0


def test_leaks_counts_forbidden_rows():
    mask = np.array([True, False, True, False])
    assert leaks([0, 2], mask) == 0
    assert leaks([0, 1, 3], mask) == 2


def test_mcnemar_counts_discordant_pairs():
    r = mcnemar_exact([True, True, False, False], [True, False, True, True])
    assert (r["a_only"], r["b_only"]) == (1, 2)
    assert mcnemar_exact([True], [True])["p_value"] == 1.0


def test_holm_adjustment():
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert holm([0.5, 0.9]) == [1.0, 1.0]


def test_make_user_keeps_must_and_skips_never():
    import random

    sizes = np.array([10] * 10)
    u = make_user(sizes, 0.3, must=4, never=None, rng=random.Random(0))
    assert 4 in u and len(u) == 3
    u = make_user(sizes, 0.3, must=None, never=4, rng=random.Random(0))
    assert 4 not in u and len(u) == 3
