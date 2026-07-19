from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


@dataclass(frozen=True)
class DailyAPResult:
    mean: float
    by_day: pd.DataFrame


def _validated_arrays(
    y_true: Iterable[int], y_score: Iterable[float]
) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(y_true)
    scores = np.asarray(y_score, dtype=float)
    if labels.ndim != 1 or scores.ndim != 1 or len(labels) != len(scores):
        raise ValueError("y_true и y_score должны быть одномерными и равной длины")
    if len(labels) == 0:
        raise ValueError("пустой день нельзя оценить")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("y_true должен содержать только 0 и 1")
    if not np.isfinite(scores).all():
        raise ValueError("y_score должен содержать только конечные числа")
    return labels.astype(np.int8, copy=False), scores


def average_precision_for_one_day(
    y_true: Iterable[int], y_score: Iterable[float]
) -> float:
    """AP по формуле задания; ties сохраняют исходный порядок (stable sort).

    День без положительных объектов получает 0.0 и остается в дневном среднем.
    Это консервативное расширение формулы на случай N_+ = 0.
    """
    labels, scores = _validated_arrays(y_true, y_score)
    positives = int(labels.sum())
    if positives == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    ranked = labels[order]
    precision_at_k = np.cumsum(ranked) / np.arange(1, len(ranked) + 1)
    return float(np.sum(precision_at_k * ranked) / positives)


def daily_average_precision(
    y_true: Iterable[int], y_score: Iterable[float], assignment_date: Iterable[object]
) -> DailyAPResult:
    labels, scores = _validated_arrays(y_true, y_score)
    dates = pd.Series(assignment_date, copy=False)
    if len(dates) != len(labels) or dates.isna().any():
        raise ValueError("assignment_date должен иметь ту же длину и не содержать пропусков")

    rows: list[dict[str, object]] = []
    positions = np.arange(len(labels))
    for day in sorted(pd.unique(dates)):
        mask = dates.to_numpy() == day
        day_positions = positions[mask]
        day_labels = labels[day_positions]
        day_scores = scores[day_positions]
        rows.append(
            {
                "assignment_date": day,
                "rows": len(day_positions),
                "positives": int(day_labels.sum()),
                "ap": average_precision_for_one_day(day_labels, day_scores),
            }
        )
    by_day = pd.DataFrame(rows)
    return DailyAPResult(mean=float(by_day["ap"].mean()), by_day=by_day)


def ordinary_average_precision(y_true: Iterable[int], y_score: Iterable[float]) -> float:
    labels, scores = _validated_arrays(y_true, y_score)
    return float(average_precision_score(labels, scores)) if labels.sum() else 0.0

