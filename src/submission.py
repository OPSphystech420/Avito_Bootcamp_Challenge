from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def validate_submission(submission: pd.DataFrame, test: pd.DataFrame) -> None:
    if list(submission.columns) != ["lead_id", "score"]:
        raise AssertionError("submission должен содержать только lead_id и score")
    if len(submission) != len(test):
        raise AssertionError("число строк submission не совпадает с test")
    if not submission["lead_id"].is_unique:
        raise AssertionError("lead_id в submission должны быть уникальны")
    if submission["lead_id"].astype(str).tolist() != test["lead_id"].astype(str).tolist():
        raise AssertionError("порядок lead_id должен совпадать с test")
    scores = submission["score"].to_numpy(dtype=float)
    if not np.isfinite(scores).all() or not pd.Series(scores).between(0, 1).all():
        raise AssertionError("score должен быть конечным числом в [0, 1]")
    if pd.Series(scores).nunique() <= max(10, len(scores) // 100):
        raise AssertionError("слишком мало уникальных score для ранжирования")


def make_submission(test: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    submission = pd.DataFrame(
        {"lead_id": test["lead_id"].astype(str), "score": np.asarray(scores, dtype=float)}
    )
    validate_submission(submission, test)
    return submission


def save_submission(submission: pd.DataFrame, test: pd.DataFrame, path: Path) -> None:
    validate_submission(submission, test)
    submission.to_csv(path, index=False, float_format="%.12g")
    reloaded = pd.read_csv(path)
    validate_submission(reloaded, test)

