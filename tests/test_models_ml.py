import numpy as np
import pytest

from app.ml.collaborative import fit_cf, fold_in_user, predict_ratings
from app.ml.config import CollaborativeConfig, ContentConfig
from app.ml.content_based import build_tfidf, build_user_profile, content_scores, predict_ratings_knn


def _cluster_ratings(seed=0, n_users=80, n_items=20):
    rng = np.random.default_rng(seed)
    u, i, r = [], [], []
    for user in range(n_users):
        group = user % 2
        for item in rng.choice(n_items, size=10, replace=False):
            same = (item < n_items // 2) == (group == 0)
            u.append(user); i.append(int(item)); r.append(5 if same else 1)
    return np.array(u), np.array(i), np.array(r, dtype=float)


def test_cf_fold_in_new_user_prefers_same_cluster():
    u, i, r = _cluster_ratings()
    model = fit_cf(u, i, r, 80, 20, CollaborativeConfig(n_components=4, random_state=42))
    assert model.item_factors.shape == (20, 4)
    # pengguna baru menyukai item 0-4 (cluster pertama) dan tidak menyukai item 15-17
    b, p = fold_in_user(model, [0, 1, 2, 15, 16, 17], [5, 5, 5, 1, 1, 1])
    pred = predict_ratings(model, b, p)
    assert pred[3:10].mean() > pred[10:20].mean()
    assert pred.min() >= 1.0 and pred.max() <= 5.0


def test_cf_is_reproducible_with_same_seed():
    u, i, r = _cluster_ratings()
    cfg = CollaborativeConfig(n_components=4, random_state=7)
    a, b = fit_cf(u, i, r, 80, 20, cfg), fit_cf(u, i, r, 80, 20, cfg)
    assert np.allclose(a.item_factors, b.item_factors)


def test_content_profile_positive_and_negative_ratings():
    texts = ["dragon magic fantasy", "dragon fantasy quest", "space robot science", "robot science fiction"]
    _, tfidf = build_tfidf(texts, ContentConfig(min_df=1, max_df=1.0))
    pos = build_user_profile(tfidf, [0], [5])                  # suka buku fantasy
    neg = build_user_profile(tfidf, [0], [1])                  # tidak suka buku fantasy
    s_pos, s_neg = content_scores(tfidf, pos), content_scores(tfidf, neg)
    assert s_pos[1] > s_pos[2] and s_neg[1] < s_neg[2]         # rating rendah = preferensi negatif
    assert build_user_profile(tfidf, [0, 1], [3, 3]) is None   # semua netral -> tidak informatif


def test_content_knn_prediction_uses_similar_books():
    texts = ["dragon magic fantasy", "dragon fantasy quest", "space robot science", "robot science fiction"]
    _, tfidf = build_tfidf(texts, ContentConfig(min_df=1, max_df=1.0))
    pred = predict_ratings_knn(tfidf, [0, 2], [5, 1], [1, 3], k=5)
    assert pred[0] > 3.0 > pred[1]    # buku 1 mirip buku 0 (rating 5), buku 3 mirip buku 2 (rating 1)
