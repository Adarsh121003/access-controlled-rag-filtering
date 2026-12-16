import numpy as np
import pytest

from retrieval import GroupIndexes, User, build_hnsw, in_graph_filter, post_filter, pre_filter_exact


@pytest.fixture(scope="module")
def corpus():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(2000, 32)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    groups = rng.integers(0, 20, size=2000).astype(np.int32)
    return emb, groups, build_hnsw(emb, threads=1)


def _query(emb, row):
    return emb[row : row + 1]


@pytest.mark.parametrize("n_groups", [1, 2, 10])
def test_no_method_returns_forbidden_chunks(corpus, n_groups):
    emb, groups, index = corpus
    per_group = GroupIndexes(emb, groups)
    user = User.from_groups(list(range(n_groups)), groups)
    for row in range(0, 2000, 97):
        q = _query(emb, row)
        for found in (
            post_filter(index, q, user, fetch=5, ef=50),
            post_filter(index, q, user, fetch=100, ef=50),
            pre_filter_exact(emb, q, user),
            in_graph_filter(index, q, user, ef=50),
            per_group.search(q, user, ef=50),
        ):
            assert all(user.mask[r] for r in found)
            assert len(found) <= 5


def test_pre_filter_matches_brute_force(corpus):
    emb, groups, _ = corpus
    user = User.from_groups([3, 7], groups)
    q = _query(emb, 11)
    sims = emb @ q[0]
    sims[~user.mask] = -np.inf
    assert pre_filter_exact(emb, q, user) == [int(i) for i in np.argsort(-sims)[:5]]


def test_post_filter_can_return_short_or_empty(corpus):
    emb, groups, index = corpus
    q = _query(emb, 0)
    other = [g for g in range(20) if g != groups[0]][:1]
    user = User.from_groups(other, groups)
    found = post_filter(index, q, user, fetch=5, ef=50)
    assert len(found) < 5
    assert 0 not in found


def test_permitted_self_match_is_found_first(corpus):
    emb, groups, index = corpus
    q = _query(emb, 42)
    user = User.from_groups([int(groups[42])], groups)
    assert pre_filter_exact(emb, q, user)[0] == 42
    assert in_graph_filter(index, q, user, ef=50)[0] == 42
    assert GroupIndexes(emb, groups).search(q, user, ef=50)[0] == 42


def test_in_graph_filter_returns_all_when_fewer_than_k_permitted(corpus):
    emb, _, index = corpus
    groups = np.full(2000, 1, dtype=np.int32)
    groups[[5, 500, 1500]] = 0
    user = User.from_groups([0], groups)
    found = in_graph_filter(index, _query(emb, 5), user, ef=50)
    assert sorted(found) == [5, 500, 1500]


def test_empty_permissions_return_nothing(corpus):
    emb, groups, index = corpus
    user = User.from_groups([999], groups)
    q = _query(emb, 1)
    assert pre_filter_exact(emb, q, user) == []
    assert in_graph_filter(index, q, user, ef=50) == []
    assert post_filter(index, q, user, fetch=50, ef=50) == []
