import pandas as pd

from src.validation import make_blocked_validation_folds, make_temporal_split


def _dates() -> pd.Series:
    return pd.Series(pd.date_range("2026-04-07", periods=16, freq="D").repeat(2))


def test_primary_folds_are_ordered_disjoint_and_outside_holdout() -> None:
    dates = _dates()
    split = make_temporal_split(dates, test_horizon_days=5, n_folds=6)
    for fold in split.folds:
        assert set(fold.train_indices).isdisjoint(fold.valid_indices)
        assert dates.iloc[fold.train_indices].max() < dates.iloc[fold.valid_indices].min()
        assert set(fold.valid_indices).isdisjoint(split.holdout_indices)
    assert dates.iloc[split.development_indices].max() < dates.iloc[split.holdout_indices].min()


def test_two_day_folds_are_built_programmatically() -> None:
    dates = _dates()
    split = make_temporal_split(dates, test_horizon_days=5, n_folds=6)
    folds = make_blocked_validation_folds(
        dates,
        split.development_dates,
        validation_block_days=2,
        n_folds=3,
    )
    assert [(fold.valid_start, fold.valid_end) for fold in folds] == [
        (pd.Timestamp("2026-04-12").date(), pd.Timestamp("2026-04-13").date()),
        (pd.Timestamp("2026-04-14").date(), pd.Timestamp("2026-04-15").date()),
        (pd.Timestamp("2026-04-16").date(), pd.Timestamp("2026-04-17").date()),
    ]
    for fold in folds:
        assert dates.iloc[fold.train_indices].max() < dates.iloc[fold.valid_indices].min()
