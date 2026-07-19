import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from src.metrics import average_precision_for_one_day, daily_average_precision


def test_perfect_ranking() -> None:
    assert average_precision_for_one_day([1, 1, 0], [0.9, 0.8, 0.1]) == 1.0


def test_reverse_ranking() -> None:
    result = average_precision_for_one_day([1, 1, 0], [0.1, 0.2, 0.9])
    assert result == pytest.approx((1 / 2 + 2 / 3) / 2)


def test_multiple_days() -> None:
    result = daily_average_precision(
        [1, 0, 1, 0],
        [0.9, 0.1, 0.1, 0.9],
        ["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-02"],
    )
    assert result.mean == pytest.approx((1.0 + 0.5) / 2)
    assert len(result.by_day) == 2


def test_ties_preserve_input_order() -> None:
    result = average_precision_for_one_day([1, 0, 1], [0.5, 0.5, 0.5])
    assert result == pytest.approx((1.0 + 2 / 3) / 2)


def test_day_without_positives_is_zero() -> None:
    assert average_precision_for_one_day([0, 0], [0.8, 0.2]) == 0.0


def test_matches_sklearn_without_ties() -> None:
    rng = np.random.default_rng(42)
    labels = rng.integers(0, 2, size=100)
    scores = rng.random(100)
    expected = average_precision_score(labels, scores)
    assert average_precision_for_one_day(labels, scores) == pytest.approx(expected)

