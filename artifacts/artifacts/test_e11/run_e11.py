from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_NAME = "S04_context_robust_ensemble"
PRIMARY_SCHEME = "primary_1d"
SCHEMES = (PRIMARY_SCHEME, "secondary_2d")
EPSILON = 1e-12

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics import daily_average_precision, ordinary_average_precision  # noqa: E402
from src.submission import save_submission  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _logit(scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(scores, dtype=float), EPSILON, 1.0 - EPSILON)
    return np.log(clipped / (1.0 - clipped))


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=float), -36.0, 36.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def fit_global_sigmoid(
    scores: np.ndarray, target: np.ndarray
) -> tuple[LogisticRegression, dict[str, float]]:
    """Platt scaling поверх logit исходной вероятности."""
    model = LogisticRegression(C=1_000_000.0, solver="lbfgs", max_iter=2_000)
    model.fit(_logit(scores).reshape(-1, 1), target)
    coefficient = float(model.coef_[0, 0])
    if coefficient <= 0:
        raise AssertionError("sigmoid calibration должна сохранять порядок score")
    return model, {
        "coefficient": coefficient,
        "intercept": float(model.intercept_[0]),
    }


def apply_global_sigmoid(model: LogisticRegression, scores: np.ndarray) -> np.ndarray:
    linear = model.coef_[0, 0] * _logit(scores) + model.intercept_[0]
    return _sigmoid(linear)


def fit_percentile_reference(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Эмпирический CDF с mid-rank и строгими граничными якорями."""
    values, counts = np.unique(np.asarray(scores, dtype=float), return_counts=True)
    count_before = np.cumsum(counts) - counts
    average_rank = count_before + (counts + 1.0) / 2.0
    percentiles = average_rank / (counts.sum() + 1.0)
    if values[0] > 0.0:
        values = np.insert(values, 0, 0.0)
        percentiles = np.insert(percentiles, 0, 0.0)
    if values[-1] < 1.0:
        values = np.append(values, 1.0)
        percentiles = np.append(percentiles, 1.0)
    return values, percentiles


def apply_percentile_reference(
    scores: np.ndarray, reference_values: np.ndarray, reference_percentiles: np.ndarray
) -> np.ndarray:
    return np.interp(
        np.asarray(scores, dtype=float),
        reference_values,
        reference_percentiles,
    )


def daily_rank(scores: np.ndarray, assignment_date: pd.Series) -> np.ndarray:
    frame = pd.DataFrame(
        {
            "score": np.asarray(scores, dtype=float),
            "assignment_date": assignment_date.astype(str).to_numpy(),
        }
    )
    return (
        frame.groupby("assignment_date", sort=False)["score"]
        .rank(method="average", pct=True)
        .to_numpy(dtype=float)
    )


def _daily_order_changes(
    raw_scores: np.ndarray, transformed: np.ndarray, assignment_date: pd.Series
) -> int:
    dates = assignment_date.astype(str).to_numpy()
    changed = 0
    for day in np.unique(dates):
        mask = dates == day
        raw_order = np.argsort(-raw_scores[mask], kind="mergesort")
        transformed_order = np.argsort(-transformed[mask], kind="mergesort")
        changed += int(not np.array_equal(raw_order, transformed_order))
    return changed


def evaluate_transformations(
    frame: pd.DataFrame,
) -> tuple[list[dict[str, object]], list[pd.DataFrame], dict[str, object]]:
    raw_scores = frame["prediction"].to_numpy(dtype=float)
    target = frame["target"].to_numpy(dtype=np.int8)
    dates = frame["assignment_date"].astype(str)

    sigmoid_model, sigmoid_params = fit_global_sigmoid(raw_scores, target)
    reference_values, reference_percentiles = fit_percentile_reference(raw_scores)
    transformed = {
        "raw_probability": raw_scores,
        "global_sigmoid": apply_global_sigmoid(sigmoid_model, raw_scores),
        "oof_percentile": apply_percentile_reference(
            raw_scores, reference_values, reference_percentiles
        ),
        "daily_rank": daily_rank(raw_scores, dates),
    }

    metrics_rows: list[dict[str, object]] = []
    per_day_parts: list[pd.DataFrame] = []
    for transform_name, scores in transformed.items():
        daily = daily_average_precision(target, scores, dates)
        per_day = daily.by_day.copy()
        per_day.insert(0, "transform", transform_name)
        per_day_parts.append(per_day)
        metrics_rows.append(
            {
                "transform": transform_name,
                "daily_ap_mean": daily.mean,
                "daily_ap_std": float(per_day["ap"].std(ddof=1)),
                "daily_ap_min": float(per_day["ap"].min()),
                "ordinary_ap": ordinary_average_precision(target, scores),
                "brier": float(np.mean((scores - target) ** 2)),
                "log_loss": float(
                    log_loss(target, np.clip(scores, EPSILON, 1.0 - EPSILON))
                ),
                "score_min": float(scores.min()),
                "score_max": float(scores.max()),
                "score_mean": float(scores.mean()),
                "unique_scores": int(pd.Series(scores).nunique()),
                "days_with_changed_order": _daily_order_changes(
                    raw_scores, scores, dates
                ),
            }
        )

    calibration = {
        "sigmoid": sigmoid_params,
        "percentile_reference": {
            "rows": int(len(raw_scores)),
            "unique_scores": int(pd.Series(raw_scores).nunique()),
            "score_min": float(raw_scores.min()),
            "score_max": float(raw_scores.max()),
            "boundary_anchors": [0.0, 1.0],
        },
        "sigmoid_model": sigmoid_model,
        "percentile_values": reference_values,
        "percentile_grid": reference_percentiles,
    }
    return metrics_rows, per_day_parts, calibration


def main() -> None:
    oof = pd.read_parquet(ARTIFACTS_DIR / "oof_predictions.parquet")
    source_submission = pd.read_csv(PROJECT_ROOT / "submission.csv")
    test = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")

    if source_submission["lead_id"].astype(str).tolist() != test["lead_id"].astype(str).tolist():
        raise AssertionError("submission.csv и test.csv имеют разный порядок lead_id")

    all_metrics: list[dict[str, object]] = []
    all_per_day: list[pd.DataFrame] = []
    calibrations: dict[str, dict[str, object]] = {}
    for scheme in SCHEMES:
        frame = oof.loc[
            oof["model_name"].eq(MODEL_NAME)
            & oof["validation_scheme"].eq(scheme)
        ].copy()
        if frame.empty or frame["lead_id"].duplicated().any():
            raise AssertionError(f"некорректный OOF для {scheme}")
        metrics, per_day, calibration = evaluate_transformations(frame)
        for row in metrics:
            row["validation_scheme"] = scheme
        for part in per_day:
            part.insert(0, "validation_scheme", scheme)
        all_metrics.extend(metrics)
        all_per_day.extend(per_day)
        calibrations[scheme] = calibration

    metrics_frame = pd.DataFrame(all_metrics)
    raw_by_scheme = metrics_frame.loc[
        metrics_frame["transform"].eq("raw_probability")
    ].set_index("validation_scheme")
    metrics_frame["daily_ap_delta_vs_raw"] = metrics_frame.apply(
        lambda row: row["daily_ap_mean"]
        - raw_by_scheme.loc[row["validation_scheme"], "daily_ap_mean"],
        axis=1,
    )
    metrics_frame["ordinary_ap_delta_vs_raw"] = metrics_frame.apply(
        lambda row: row["ordinary_ap"]
        - raw_by_scheme.loc[row["validation_scheme"], "ordinary_ap"],
        axis=1,
    )
    column_order = [
        "validation_scheme",
        "transform",
        "daily_ap_mean",
        "daily_ap_delta_vs_raw",
        "daily_ap_std",
        "daily_ap_min",
        "ordinary_ap",
        "ordinary_ap_delta_vs_raw",
        "brier",
        "log_loss",
        "score_min",
        "score_max",
        "score_mean",
        "unique_scores",
        "days_with_changed_order",
    ]
    metrics_frame[column_order].to_csv(OUTPUT_DIR / "e11_metrics.csv", index=False)
    pd.concat(all_per_day, ignore_index=True).to_csv(
        OUTPUT_DIR / "e11_per_day.csv", index=False
    )

    primary = calibrations[PRIMARY_SCHEME]
    raw_test = source_submission["score"].to_numpy(dtype=float)
    test_transforms = {
        "raw_probability": raw_test,
        "global_sigmoid": apply_global_sigmoid(
            primary["sigmoid_model"], raw_test  # type: ignore[arg-type]
        ),
        "oof_percentile": apply_percentile_reference(
            raw_test,
            primary["percentile_values"],  # type: ignore[arg-type]
            primary["percentile_grid"],  # type: ignore[arg-type]
        ),
        "daily_rank": daily_rank(raw_test, test["assignment_date"]),
    }

    submission_metadata: dict[str, dict[str, object]] = {}
    for name, scores in test_transforms.items():
        submission = pd.DataFrame(
            {"lead_id": test["lead_id"].astype(str), "score": scores}
        )
        path = OUTPUT_DIR / f"submission_e11_{name}.csv"
        save_submission(submission, test, path)
        submission_metadata[name] = {
            "file": path.name,
            "sha256": _sha256(path),
            "rows": int(len(submission)),
            "unique_scores": int(submission["score"].nunique()),
            "score_min": float(submission["score"].min()),
            "score_max": float(submission["score"].max()),
            "pearson_with_raw": float(
                np.corrcoef(raw_test, submission["score"].to_numpy(dtype=float))[0, 1]
            ),
            "days_with_changed_order": _daily_order_changes(
                raw_test,
                submission["score"].to_numpy(dtype=float),
                test["assignment_date"],
            ),
        }

    serializable_calibrations = {
        scheme: {
            "sigmoid": value["sigmoid"],
            "percentile_reference": value["percentile_reference"],
        }
        for scheme, value in calibrations.items()
    }
    config = {
        "experiment_id": "E11_score_postprocessing",
        "source_model": MODEL_NAME,
        "source_submission": "../submission.csv",
        "source_submission_sha256": _sha256(PROJECT_ROOT / "submission.csv"),
        "selection_note": (
            "Преобразования не меняют основной candidate; daily rank предназначен "
            "только для отдельной leaderboard-проверки."
        ),
        "calibrations": serializable_calibrations,
        "submissions": submission_metadata,
    }
    (OUTPUT_DIR / "e11_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(metrics_frame[column_order].to_string(index=False, float_format="%.9f"))
    print("\nГотовые файлы:")
    for name, metadata in submission_metadata.items():
        print(f"- {name}: {metadata['file']}")


if __name__ == "__main__":
    main()
