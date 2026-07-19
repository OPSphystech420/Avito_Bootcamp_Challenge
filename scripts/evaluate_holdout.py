from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ARTIFACTS_DIR, DATA_DIR  # noqa: E402
from src.metrics import daily_average_precision, ordinary_average_precision  # noqa: E402
from src.pipeline import fit_predict_ensemble, fit_predict_final, load_ensemble_config  # noqa: E402
from src.validation import make_temporal_split  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _evaluate(
    experiment_id: str,
    frame: pd.DataFrame,
    scores: np.ndarray,
) -> tuple[dict[str, float | str], pd.DataFrame]:
    daily = daily_average_precision(frame["target"], scores, frame["assignment_date"])
    per_day = daily.by_day.copy()
    per_day.insert(0, "experiment_id", experiment_id)
    return (
        {
            "experiment_id": experiment_id,
            "daily_ap_mean": daily.mean,
            "daily_ap_std": float(daily.by_day["ap"].std(ddof=1)),
            "daily_ap_min": float(daily.by_day["ap"].min()),
            "ordinary_ap": ordinary_average_precision(frame["target"], scores),
        },
        per_day,
    )


def main() -> None:
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    events = pd.read_csv(DATA_DIR / "events.csv")
    train["assignment_date"] = pd.to_datetime(train["assignment_date"])
    horizon = pd.to_datetime(test["assignment_date"]).nunique()
    split = make_temporal_split(train["assignment_date"], test_horizon_days=horizon, n_folds=6)
    development = train.iloc[split.development_indices].copy()
    holdout = train.iloc[split.holdout_indices].copy()

    old_config = load_ensemble_config(ARTIFACTS_DIR / "baseline_config.json")
    old_config = {**old_config, "catboost_weight": 0.0, "lgbm_weight": 1.0}
    old_scores = fit_predict_ensemble(development, holdout, events, old_config)["lgbm_multiseed"]

    final_config_path = ARTIFACTS_DIR / "final_config.json"
    final_config = json.loads(final_config_path.read_text(encoding="utf-8"))
    candidate_scores = fit_predict_final(development, holdout, events, final_config)["ensemble"]

    baseline_summary, baseline_days = _evaluate("E08_lgbm_multiseed", holdout, old_scores)
    candidate_summary, candidate_days = _evaluate(
        final_config["candidate_id"], holdout, candidate_scores
    )
    paired = candidate_days[["assignment_date", "ap"]].merge(
        baseline_days[["assignment_date", "ap"]],
        on="assignment_date",
        suffixes=("_candidate", "_baseline"),
        validate="1:1",
    )
    delta = paired["ap_candidate"] - paired["ap_baseline"]
    report = {
        "config_sha256": _sha256(final_config_path),
        "holdout_attempts": 2,
        "first_attempt": "остановлен до расчета метрик из-за проверки динамического числа context-признаков",
        "holdout_opened_after_candidate_freeze": True,
        "baseline": baseline_summary,
        "candidate": candidate_summary,
        "paired_vs_baseline": {
            "wins": int((delta > 0).sum()),
            "mean_delta": float(delta.mean()),
            "worst_delta": float(delta.min()),
        },
    }
    pd.concat([baseline_days, candidate_days], ignore_index=True).to_csv(
        ARTIFACTS_DIR / "holdout_per_day.csv", index=False
    )
    (ARTIFACTS_DIR / "holdout_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
