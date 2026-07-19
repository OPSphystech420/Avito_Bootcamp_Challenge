from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TemporalFold:
    fold: int
    train_indices: np.ndarray
    valid_indices: np.ndarray
    train_end: object
    valid_start: object
    valid_end: object


@dataclass(frozen=True)
class TemporalSplit:
    development_indices: np.ndarray
    holdout_indices: np.ndarray
    development_dates: tuple[object, ...]
    holdout_dates: tuple[object, ...]
    folds: tuple[TemporalFold, ...]


def make_temporal_split(
    assignment_date: pd.Series,
    test_horizon_days: int,
    n_folds: int = 6,
) -> TemporalSplit:
    """Отделяет последние H дней и строит expanding folds на ранних датах."""
    dates = pd.to_datetime(assignment_date).dt.date
    ordered = tuple(sorted(pd.unique(dates)))
    if test_horizon_days <= 0 or len(ordered) <= test_horizon_days + 1:
        raise ValueError("недостаточно дат для development и временного holdout")

    development_dates = ordered[:-test_horizon_days]
    holdout_dates = ordered[-test_horizon_days:]
    development_indices = np.flatnonzero(dates.isin(development_dates).to_numpy())
    holdout_indices = np.flatnonzero(dates.isin(holdout_dates).to_numpy())

    available_validation_days = len(development_dates) - 2
    actual_folds = min(n_folds, available_validation_days)
    if actual_folds < 2:
        raise ValueError("для expanding CV нужно хотя бы два фолда")
    validation_dates = development_dates[-actual_folds:]

    folds: list[TemporalFold] = []
    for fold_number, valid_day in enumerate(validation_dates, start=1):
        train_days = tuple(day for day in development_dates if day < valid_day)
        train_idx = np.flatnonzero(dates.isin(train_days).to_numpy())
        valid_idx = np.flatnonzero((dates == valid_day).to_numpy())
        if len(train_idx) == 0 or len(valid_idx) == 0:
            raise AssertionError("пустой временной фолд")
        if set(train_idx).intersection(valid_idx):
            raise AssertionError("train и validation пересекаются")
        if dates.iloc[train_idx].max() >= dates.iloc[valid_idx].min():
            raise AssertionError("нарушен временной порядок фолда")
        folds.append(
            TemporalFold(
                fold=fold_number,
                train_indices=train_idx,
                valid_indices=valid_idx,
                train_end=max(train_days),
                valid_start=valid_day,
                valid_end=valid_day,
            )
        )

    if set(development_indices).intersection(holdout_indices):
        raise AssertionError("development и holdout пересекаются")
    if dates.iloc[development_indices].max() >= dates.iloc[holdout_indices].min():
        raise AssertionError("holdout должен быть строго позже development")

    return TemporalSplit(
        development_indices=development_indices,
        holdout_indices=holdout_indices,
        development_dates=development_dates,
        holdout_dates=holdout_dates,
        folds=tuple(folds),
    )


def make_blocked_validation_folds(
    assignment_date: pd.Series,
    development_dates: tuple[object, ...],
    *,
    validation_block_days: int = 2,
    n_folds: int = 3,
) -> tuple[TemporalFold, ...]:
    """Строит expanding folds с соседними многодневными validation-блоками."""
    if validation_block_days <= 0 or n_folds <= 0:
        raise ValueError("размер validation-блока и число folds должны быть положительными")
    required_days = validation_block_days * n_folds
    if len(development_dates) <= required_days:
        raise ValueError("недостаточно development-дат для blocked validation")

    dates = pd.to_datetime(assignment_date).dt.date
    validation_dates = development_dates[-required_days:]
    folds: list[TemporalFold] = []
    for fold_number in range(n_folds):
        start = fold_number * validation_block_days
        valid_days = validation_dates[start : start + validation_block_days]
        train_days = tuple(day for day in development_dates if day < valid_days[0])
        train_idx = np.flatnonzero(dates.isin(train_days).to_numpy())
        valid_idx = np.flatnonzero(dates.isin(valid_days).to_numpy())
        if len(train_idx) == 0 or len(valid_idx) == 0:
            raise AssertionError("пустой blocked temporal fold")
        if set(train_idx).intersection(valid_idx):
            raise AssertionError("train и validation пересекаются")
        if dates.iloc[train_idx].max() >= dates.iloc[valid_idx].min():
            raise AssertionError("нарушен временной порядок blocked fold")
        folds.append(
            TemporalFold(
                fold=fold_number + 1,
                train_indices=train_idx,
                valid_indices=valid_idx,
                train_end=max(train_days),
                valid_start=valid_days[0],
                valid_end=valid_days[-1],
            )
        )
    return tuple(folds)


def folds_to_frame(split: TemporalSplit) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "fold": fold.fold,
                "train_end": fold.train_end,
                "valid_start": fold.valid_start,
                "valid_end": fold.valid_end,
                "train_rows": len(fold.train_indices),
                "valid_rows": len(fold.valid_indices),
            }
            for fold in split.folds
        ]
    )
