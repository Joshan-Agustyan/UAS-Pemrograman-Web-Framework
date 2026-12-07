import numpy as np
import pytest

from app.ml.evaluation import (build_user_splits, mae, ndcg_at_k, precision_at_k, recall_at_k,
                               rmse, sample_negatives, split_ratings_per_user)


def test_rating_metrics():
    assert rmse([3, 4], [3, 2]) == pytest.approx(np.sqrt(2.0))
    assert mae([3, 4], [3, 2]) == pytest.approx(1.0)


def test_ranking_metrics_known_values():
    rel = [1, 0, 1, 0, 0]
    assert precision_at_k(rel, 5) == pytest.approx(0.4)
    assert recall_at_k(rel, 5, n_relevant=4) == pytest.approx(0.5)
    expected = (1 + 1 / np.log2(4)) / (1 + 1 / np.log2(3))   # DCG / IDCG untuk 2 item relevan
    assert ndcg_at_k(rel, 5, n_relevant=2) == pytest.approx(expected)
    assert ndcg_at_k([1, 1, 0], 3, n_relevant=2) == pytest.approx(1.0)   # urutan ideal
    assert ndcg_at_k([0, 0, 0], 3, n_relevant=0) == 0.0


def _toy_ratings():
    rng = np.random.default_rng(1)
    users, items = [], []
    for u in range(30):
        n = 25 if u < 25 else 5            # 5 pengguna terakhir terlalu sedikit untuk di-split
        users += [u] * n
        items += list(rng.choice(100, size=n, replace=False))
    ratings = rng.integers(1, 6, size=len(users)).astype(float)
    return np.array(users), np.array(items), ratings


def test_split_is_per_user_disjoint_and_keeps_train():
    u, i, r = _toy_ratings()
    part = split_ratings_per_user(u, i, r, 0.2, 0.1, 10, seed=42)
    assert set(np.unique(part)) <= {0, 1, 2}
    for user in range(30):
        p = part[u == user]
        if user < 25:
            assert (p == 2).sum() == 5 and (p == 1).sum() == 2 and (p == 0).sum() == 18
        else:
            assert (p == 0).all()          # pengguna kecil: seluruhnya train
    assert np.array_equal(part, split_ratings_per_user(u, i, r, 0.2, 0.1, 10, seed=42))  # reproducible


def test_user_splits_have_no_overlap_between_parts():
    u, i, r = _toy_ratings()
    part = split_ratings_per_user(u, i, r, 0.2, 0.1, 10, seed=3)
    for s in build_user_splits(u, i, r, part, np.arange(25)):
        tr, va, te = set(s.train_items), set(s.val_items), set(s.test_items)
        assert not (tr & va) and not (tr & te) and not (va & te)
        assert len(tr | va | te) == 25 and s.rated == tr | va | te


def test_negative_sampling_excludes_rated_items():
    rng = np.random.default_rng(0)
    rated = set(range(0, 50))
    neg = sample_negatives(rng, 100, rated, 30)
    assert len(neg) == 30 and len(set(neg)) == 30 and not (set(neg.tolist()) & rated)
    assert len(sample_negatives(rng, 100, set(range(95)), 30)) == 5   # kandidat terbatas
