import numpy as np
import pandas as pd
import pytest

from src.submission import make_submission, validate_submission


def test_valid_submission_preserves_order() -> None:
    test = pd.DataFrame({"lead_id": [f"lead_{i}" for i in range(20)]})
    submission = make_submission(test, np.linspace(0.01, 0.99, len(test)))
    validate_submission(submission, test)
    assert submission["lead_id"].tolist() == test["lead_id"].tolist()


@pytest.mark.parametrize(
    "bad_scores",
    [
        np.array([np.nan] + [0.5] * 19),
        np.array([1.1] + [0.5] * 19),
        np.repeat(0.5, 20),
    ],
)
def test_invalid_scores_are_rejected(bad_scores: np.ndarray) -> None:
    test = pd.DataFrame({"lead_id": [f"lead_{i}" for i in range(20)]})
    with pytest.raises(AssertionError):
        make_submission(test, bad_scores)
