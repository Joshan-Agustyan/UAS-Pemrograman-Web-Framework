import numpy as np
import pytest

from app.ml.hybrid import blend_ratings, combine_scores, minmax, top_n_indices, validate_weight


def test_minmax_range_and_constant():
    out = minmax([2.0, 4.0, 6.0])
    assert out.min() == 0.0 and out.max() == 1.0 and out[1] == pytest.approx(0.5)
    assert list(minmax([3.0, 3.0])) == [0.0, 0.0]


def test_combine_scores_weighted_sum():
    cf, cb = [1.0, 2.0, 3.0], [0.0, 0.5, 0.2]
    b = combine_scores(cf, cb, 0.7)
    assert b.hybrid == pytest.approx(0.7 * minmax(cf) + 0.3 * minmax(cb))
    assert b.hybrid.min() >= 0 and b.hybrid.max() <= 1 and b.effective_cf_weight == 0.7


def test_weight_extremes_follow_single_model():
    cf, cb = np.array([1.0, 5.0, 3.0]), np.array([9.0, 1.0, 4.0])
    assert combine_scores(cf, cb, 1.0).hybrid == pytest.approx(minmax(cf))
    assert combine_scores(cf, cb, 0.0).hybrid == pytest.approx(minmax(cb))


def test_missing_content_profile_falls_back_to_cf():
    b = combine_scores([1.0, 2.0, 3.0], None, 0.3)
    assert b.hybrid == pytest.approx(minmax([1.0, 2.0, 3.0])) and b.effective_cf_weight == 1.0


def test_invalid_weight_rejected():
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError):
            validate_weight(bad)


def test_top_n_excludes_rated_and_sorts():
    scores = np.array([0.1, 0.9, 0.5, 0.7, 0.3])
    assert list(top_n_indices(scores, 3, exclude={1})) == [3, 2, 4]
    assert len(top_n_indices(scores, 10)) == 5


def test_blend_ratings():
    assert blend_ratings([4.0, 2.0], [2.0, 2.0], 0.5) == pytest.approx([3.0, 2.0])
