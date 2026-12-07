import json
import tempfile

import pytest

from app.ml.inference import ModelNotAvailableError, NotEnoughRatingsError, Recommender
from tests.helpers import FANTASY, trained_model_dir


def test_missing_model_gives_clear_error():
    with pytest.raises(ModelNotAvailableError) as exc:
        Recommender.load(tempfile.mkdtemp())
    assert "python -m app.ml.train" in str(exc.value)


def test_artifacts_saved_with_expected_files():
    d = trained_model_dir()
    for name in ("bookwise_model.joblib", "evaluation.json", "training_metadata.json", "dataset_stats.json"):
        assert (d / name).is_file(), name


def test_recommendations_follow_taste_and_exclude_rated():
    rec = Recommender.load(trained_model_dir())
    liked = {1: 5, 2: 5, 3: 4, 40: 1}          # suka fantasy (1-30), tidak suka science (31-60)
    result = rec.recommend(liked, top_n=8)
    ids = [x.book_id for x in result.items]
    assert len(ids) == 8 and not set(ids) & set(liked)
    assert sum(b in FANTASY for b in ids) >= 7
    scores = [x.hybrid_score for x in result.items]
    assert scores == sorted(scores, reverse=True)
    for x in result.items:
        assert 0 <= x.collaborative_score <= 1 and 0 <= x.content_score <= 1 and 0 <= x.hybrid_score <= 1
        assert x.reasons
    assert [x.rank for x in result.items] == list(range(1, 9))


def test_weight_is_configurable_and_default_comes_from_artifact():
    rec = Recommender.load(trained_model_dir())
    ratings = {1: 5, 2: 5, 3: 5}
    assert rec.recommend(ratings, 3).cf_weight == rec.default_cf_weight
    assert rec.recommend(ratings, 3, cf_weight=1.0).effective_cf_weight == 1.0
    assert rec.recommend(ratings, 3, cf_weight=0.0).cf_weight == 0.0
    with pytest.raises(ValueError):
        rec.recommend(ratings, 3, cf_weight=1.5)


def test_cold_start_requires_minimum_ratings():
    rec = Recommender.load(trained_model_dir())
    with pytest.raises(NotEnoughRatingsError):
        rec.recommend({1: 5, 2: 4}, top_n=5)
    result = rec.recommend({1: 5, 2: 4, 9999: 5, 3: 5}, top_n=3)   # 9999 tidak ada di katalog
    assert result.ignored_book_ids == [9999] and result.n_ratings_used == 3


def test_evaluation_json_contains_real_computed_metrics():
    d = trained_model_dir()
    ev = json.loads((d / "evaluation.json").read_text(encoding="utf-8"))
    assert set(ev["test"]) >= {"baseline", "collaborative", "content_based", "hybrid"}
    for row in ev["test"].values():
        for key in ("rmse", "mae", "precision@10", "recall@10", "ndcg@10"):
            assert key in row and row[key] >= 0
    assert ev["best"]["cf_weight"] in [r["cf_weight"] for r in ev["weight_search"]]
    assert len(ev["weight_search"]) == 11 and ev["protocol"]["limitations"]
    # model kolaboratif harus lebih baik dari popularitas pada data bercluster ini
    assert ev["test"]["collaborative"]["ndcg@10"] > ev["test"]["baseline"]["ndcg@10"]
