from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import N_THREADS, RANDOM_STATE
from src.features import FEATURE_SET_GROUPS, FeatureSpec, build_feature_set
from src.metrics import daily_average_precision, ordinary_average_precision
from src.validation import TemporalFold


@dataclass
class ExperimentOutput:
    summary: dict[str, Any]
    per_day: pd.DataFrame
    oof_scores: np.ndarray
    best_iterations: list[int]
    feature_importance: pd.DataFrame


def _independent_sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=float), -35, 35)
    return 1 / (1 + np.exp(-clipped))


def categorical_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame if not pd.api.types.is_numeric_dtype(frame[column])]


def _tree_preprocessor(frame: pd.DataFrame) -> ColumnTransformer:
    categorical = categorical_columns(frame)
    transformer = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    dtype=np.float32,
                ),
                categorical,
            )
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    return transformer


def _logistic_pipeline(frame: pd.DataFrame, class_weight: str | None) -> Pipeline:
    categorical = categorical_columns(frame)
    numeric = [column for column in frame if column not in categorical]
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", min_frequency=2),
                categorical,
            ),
        ]
    )
    return Pipeline(
        [
            ("preprocessing", preprocessing),
            (
                "model",
                LogisticRegression(
                    max_iter=2_000,
                    class_weight=class_weight,
                    solver="liblinear",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def _prepare_catboost(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    prepared = frame.copy()
    categorical = categorical_columns(prepared)
    for column in categorical:
        prepared[column] = prepared[column].astype("string").fillna("__MISSING__").astype(object)
    return prepared, categorical


def fit_model(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    model_name: str,
    params: dict[str, Any],
    *,
    x_valid: pd.DataFrame | None = None,
    y_valid: pd.Series | None = None,
    n_estimators: int | None = None,
    early_stopping_rounds: int = 80,
) -> dict[str, Any]:
    """Обучает модель; preprocessing всегда fit только на train-части."""
    if model_name == "logreg":
        pipeline = _logistic_pipeline(x_train, params.get("class_weight"))
        pipeline.fit(x_train, y_train)
        return {"model_name": model_name, "model": pipeline, "best_iteration": 0}

    if model_name == "lgbm":
        preprocessing = _tree_preprocessor(x_train)
        train_matrix = preprocessing.fit_transform(x_train)
        valid_matrix = preprocessing.transform(x_valid) if x_valid is not None else None
        model_params = {
            "objective": "binary",
            "n_estimators": n_estimators or params.get("n_estimators", 1_500),
            "random_state": params.get("random_state", RANDOM_STATE),
            "n_jobs": N_THREADS,
            "verbosity": -1,
            "deterministic": True,
            "force_col_wise": True,
            **{key: value for key, value in params.items() if key not in {"n_estimators", "random_state"}},
        }
        model = lgb.LGBMClassifier(**model_params)
        fit_kwargs: dict[str, Any] = {}
        if valid_matrix is not None and y_valid is not None:
            fit_kwargs = {
                "eval_X": valid_matrix,
                "eval_y": y_valid,
                "eval_metric": "average_precision",
                "callbacks": [
                    lgb.early_stopping(early_stopping_rounds, verbose=False),
                    lgb.log_evaluation(period=0),
                ],
            }
        model.fit(train_matrix, y_train, **fit_kwargs)
        best_iteration = int(model.best_iteration_ or model.n_estimators_)
        return {
            "model_name": model_name,
            "model": model,
            "preprocessing": preprocessing,
            "feature_names": list(preprocessing.get_feature_names_out()),
            "best_iteration": best_iteration,
        }

    if model_name == "catboost":
        train_prepared, categorical = _prepare_catboost(x_train)
        valid_prepared, _ = _prepare_catboost(x_valid) if x_valid is not None else (None, [])
        model_params = {
            "loss_function": "Logloss",
            "eval_metric": "AUC",
            "iterations": n_estimators or params.get("iterations", 1_000),
            "random_seed": params.get("random_seed", RANDOM_STATE),
            "thread_count": N_THREADS,
            "verbose": False,
            "allow_writing_files": False,
            **{key: value for key, value in params.items() if key not in {"iterations", "random_seed"}},
        }
        model = CatBoostClassifier(**model_params)
        fit_kwargs = {"cat_features": categorical}
        if valid_prepared is not None and y_valid is not None:
            fit_kwargs.update(
                {
                    "eval_set": (valid_prepared, y_valid),
                    "early_stopping_rounds": early_stopping_rounds,
                    "use_best_model": True,
                }
            )
        model.fit(train_prepared, y_train, **fit_kwargs)
        reported_best = model.get_best_iteration()
        best_iteration = (
            int(reported_best + 1)
            if reported_best is not None and reported_best >= 0
            else int(model.tree_count_)
        )
        return {
            "model_name": model_name,
            "model": model,
            "categorical": categorical,
            "best_iteration": best_iteration,
        }

    raise ValueError(f"неизвестная модель: {model_name}")


def predict_model(bundle: dict[str, Any], frame: pd.DataFrame) -> np.ndarray:
    model_name = bundle["model_name"]
    if model_name == "logreg":
        return bundle["model"].predict_proba(frame)[:, 1]
    if model_name == "lgbm":
        matrix = bundle["preprocessing"].transform(frame)
        return bundle["model"].predict_proba(matrix)[:, 1]
    if model_name == "catboost":
        prepared, _ = _prepare_catboost(frame)
        return bundle["model"].predict_proba(prepared)[:, 1]
    raise ValueError(f"неизвестная модель: {model_name}")


def _bundle_importance(bundle: dict[str, Any], fold: int) -> pd.DataFrame:
    if bundle["model_name"] == "lgbm":
        values = bundle["model"].booster_.feature_importance(importance_type="gain")
        names = bundle["feature_names"]
    elif bundle["model_name"] == "catboost":
        values = bundle["model"].get_feature_importance()
        names = bundle["model"].feature_names_
    else:
        return pd.DataFrame(columns=["feature", "importance", "fold"])
    return pd.DataFrame({"feature": names, "importance": values, "fold": fold})


def evaluate_cv(
    *,
    experiment_id: str,
    feature_set: str,
    model_name: str,
    params: dict[str, Any],
    features: pd.DataFrame,
    target: pd.Series,
    assignment_date: pd.Series,
    folds: tuple[TemporalFold, ...],
    seed: int = RANDOM_STATE,
) -> ExperimentOutput:
    started = time.perf_counter()
    oof_scores = np.full(len(features), np.nan, dtype=float)
    best_iterations: list[int] = []
    per_day_parts: list[pd.DataFrame] = []
    importance_parts: list[pd.DataFrame] = []

    for fold in folds:
        bundle = fit_model(
            features.iloc[fold.train_indices],
            target.iloc[fold.train_indices],
            model_name,
            params,
            x_valid=features.iloc[fold.valid_indices],
            y_valid=target.iloc[fold.valid_indices],
        )
        fold_scores = predict_model(bundle, features.iloc[fold.valid_indices])
        oof_scores[fold.valid_indices] = fold_scores
        best_iterations.append(int(bundle["best_iteration"]))
        metrics = daily_average_precision(
            target.iloc[fold.valid_indices],
            fold_scores,
            assignment_date.iloc[fold.valid_indices],
        )
        fold_days = metrics.by_day.copy()
        fold_days.insert(0, "fold", fold.fold)
        fold_days.insert(0, "experiment_id", experiment_id)
        per_day_parts.append(fold_days)
        importance_parts.append(_bundle_importance(bundle, fold.fold))

    valid_mask = np.isfinite(oof_scores)
    per_day = pd.concat(per_day_parts, ignore_index=True)
    daily_values = per_day["ap"].to_numpy()
    summary = {
        "experiment_id": experiment_id,
        "feature_set": feature_set,
        "model": model_name,
        "params_short": json.dumps(params, ensure_ascii=False, sort_keys=True),
        "n_features": features.shape[1],
        "cv_daily_ap_mean": float(daily_values.mean()),
        "cv_daily_ap_std": float(daily_values.std(ddof=1)) if len(daily_values) > 1 else 0.0,
        "cv_daily_ap_min": float(daily_values.min()),
        "holdout_daily_ap": np.nan,
        "ordinary_ap": ordinary_average_precision(target.iloc[valid_mask], oof_scores[valid_mask]),
        "runtime_sec": time.perf_counter() - started,
        "best_iteration": int(np.median(best_iterations)) if any(best_iterations) else 0,
        "seed": seed,
        "notes": "только development CV; фиксированный временной holdout не использован",
    }
    importance = pd.concat(importance_parts, ignore_index=True)
    return ExperimentOutput(
        summary=summary,
        per_day=per_day,
        oof_scores=oof_scores,
        best_iterations=best_iterations,
        feature_importance=importance,
    )


def evaluate_feature_set_cv(
    *,
    experiment_id: str,
    feature_set: str,
    model_name: str,
    params: dict[str, Any],
    assignments: pd.DataFrame,
    events: pd.DataFrame,
    target: pd.Series,
    assignment_date: pd.Series,
    folds: tuple[TemporalFold, ...],
    seed: int = RANDOM_STATE,
    context_min_count: int = 250,
) -> ExperimentOutput:
    """Оценивает feature set; обучаемый vocabulary fit отдельно внутри каждого fold."""
    groups = FEATURE_SET_GROUPS.get(feature_set, ())
    if "context" not in groups:
        features = build_feature_set(assignments, events, feature_set)
        return evaluate_cv(
            experiment_id=experiment_id,
            feature_set=feature_set,
            model_name=model_name,
            params=params,
            features=features,
            target=target,
            assignment_date=assignment_date,
            folds=folds,
            seed=seed,
        )

    started = time.perf_counter()
    oof_scores = np.full(len(assignments), np.nan, dtype=float)
    best_iterations: list[int] = []
    feature_counts: list[int] = []
    context_counts: list[int] = []
    per_day_parts: list[pd.DataFrame] = []
    importance_parts: list[pd.DataFrame] = []

    for fold in folds:
        train_assignments = assignments.iloc[fold.train_indices]
        valid_assignments = assignments.iloc[fold.valid_indices]
        spec = FeatureSpec.fit(
            train_assignments,
            events,
            feature_set,
            context_min_count=context_min_count,
        )
        x_train = spec.transform(train_assignments, events)
        x_valid = spec.transform(valid_assignments, events)
        if list(x_train.columns) != list(x_valid.columns):
            raise AssertionError("train/validation feature schema не совпадает")
        feature_counts.append(x_train.shape[1])
        context_counts.append(len(spec.context_values))
        bundle = fit_model(
            x_train,
            target.iloc[fold.train_indices],
            model_name,
            params,
            x_valid=x_valid,
            y_valid=target.iloc[fold.valid_indices],
        )
        fold_scores = predict_model(bundle, x_valid)
        oof_scores[fold.valid_indices] = fold_scores
        best_iterations.append(int(bundle["best_iteration"]))
        metrics = daily_average_precision(
            target.iloc[fold.valid_indices],
            fold_scores,
            assignment_date.iloc[fold.valid_indices],
        )
        fold_days = metrics.by_day.copy()
        fold_days.insert(0, "fold", fold.fold)
        fold_days.insert(0, "experiment_id", experiment_id)
        per_day_parts.append(fold_days)
        importance_parts.append(_bundle_importance(bundle, fold.fold))

    valid_mask = np.isfinite(oof_scores)
    per_day = pd.concat(per_day_parts, ignore_index=True)
    daily_values = per_day["ap"].to_numpy()
    summary = {
        "experiment_id": experiment_id,
        "feature_set": feature_set,
        "model": model_name,
        "params_short": json.dumps(params, ensure_ascii=False, sort_keys=True),
        "n_features": int(np.median(feature_counts)),
        "cv_daily_ap_mean": float(daily_values.mean()),
        "cv_daily_ap_std": float(daily_values.std(ddof=1)) if len(daily_values) > 1 else 0.0,
        "cv_daily_ap_min": float(daily_values.min()),
        "holdout_daily_ap": np.nan,
        "ordinary_ap": ordinary_average_precision(target.iloc[valid_mask], oof_scores[valid_mask]),
        "runtime_sec": time.perf_counter() - started,
        "best_iteration": int(np.median(best_iterations)) if best_iterations else 0,
        "seed": seed,
        "notes": (
            "fold-safe context vocabulary; "
            f"context categories {min(context_counts)}-{max(context_counts)}; "
            "фиксированный временной holdout не использован"
        ),
    }
    return ExperimentOutput(
        summary=summary,
        per_day=per_day,
        oof_scores=oof_scores,
        best_iterations=best_iterations,
        feature_importance=pd.concat(importance_parts, ignore_index=True),
    )


def _sort_for_ranking(
    frame: pd.DataFrame,
    target: pd.Series,
    dates: pd.Series,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, np.ndarray]:
    normalized_dates = pd.to_datetime(dates).reset_index(drop=True)
    order = np.argsort(normalized_dates.to_numpy(), kind="mergesort")
    sorted_frame = frame.iloc[order].reset_index(drop=True)
    sorted_target = target.iloc[order].reset_index(drop=True)
    sorted_dates = normalized_dates.iloc[order].reset_index(drop=True)
    group_sizes = sorted_dates.groupby(sorted_dates, sort=False).size().to_numpy(dtype=int)
    return sorted_frame, sorted_target, sorted_dates, group_sizes


def _fit_ranker(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    train_dates: pd.Series,
    x_valid: pd.DataFrame,
    y_valid: pd.Series,
    valid_dates: pd.Series,
    model_name: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    train_frame, train_target, train_group_ids, train_groups = _sort_for_ranking(
        x_train, y_train, train_dates
    )
    valid_frame, valid_target, valid_group_ids, valid_groups = _sort_for_ranking(
        x_valid, y_valid, valid_dates
    )

    if model_name == "lgbm_ranker":
        preprocessing = _tree_preprocessor(train_frame)
        train_matrix = preprocessing.fit_transform(train_frame)
        valid_matrix = preprocessing.transform(valid_frame)
        model_params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "label_gain": [0, 1],
            "n_estimators": params.get("n_estimators", 1_200),
            "random_state": params.get("random_state", RANDOM_STATE),
            "n_jobs": N_THREADS,
            "verbosity": -1,
            "deterministic": True,
            "force_col_wise": True,
            **{
                key: value
                for key, value in params.items()
                if key not in {"n_estimators", "random_state"}
            },
        }
        model = lgb.LGBMRanker(**model_params)
        model.fit(
            train_matrix,
            train_target,
            group=train_groups,
            eval_X=valid_matrix,
            eval_y=valid_target,
            eval_group=[valid_groups],
            callbacks=[
                lgb.early_stopping(80, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )
        return {
            "model_name": model_name,
            "model": model,
            "preprocessing": preprocessing,
            "valid_order": valid_frame.index.to_numpy(),
            "best_iteration": int(model.best_iteration_ or model.n_estimators_),
            "feature_names": list(preprocessing.get_feature_names_out()),
            "valid_frame": valid_frame,
        }

    if model_name == "catboost_ranker":
        train_prepared, categorical = _prepare_catboost(train_frame)
        valid_prepared, _ = _prepare_catboost(valid_frame)
        model_params = {
            "loss_function": "YetiRankPairwise",
            "eval_metric": "NDCG",
            "iterations": params.get("iterations", 800),
            "learning_rate": params.get("learning_rate", 0.04),
            "depth": params.get("depth", 6),
            "l2_leaf_reg": params.get("l2_leaf_reg", 5.0),
            "random_seed": params.get("random_seed", RANDOM_STATE),
            "thread_count": N_THREADS,
            "verbose": False,
            "allow_writing_files": False,
            **{
                key: value
                for key, value in params.items()
                if key
                not in {
                    "iterations",
                    "learning_rate",
                    "depth",
                    "l2_leaf_reg",
                    "random_seed",
                }
            },
        }
        train_pool = Pool(
            train_prepared,
            label=train_target,
            group_id=train_group_ids.astype(str),
            cat_features=categorical,
        )
        valid_pool = Pool(
            valid_prepared,
            label=valid_target,
            group_id=valid_group_ids.astype(str),
            cat_features=categorical,
        )
        model = CatBoostRanker(**model_params)
        model.fit(
            train_pool,
            eval_set=valid_pool,
            early_stopping_rounds=80,
            use_best_model=True,
        )
        reported_best = model.get_best_iteration()
        return {
            "model_name": model_name,
            "model": model,
            "categorical": categorical,
            "best_iteration": int(reported_best + 1) if reported_best >= 0 else int(model.tree_count_),
            "valid_frame": valid_frame,
        }
    raise ValueError(f"неизвестный ranker: {model_name}")


def _predict_ranker(bundle: dict[str, Any], frame: pd.DataFrame) -> np.ndarray:
    if bundle["model_name"] == "lgbm_ranker":
        matrix = bundle["preprocessing"].transform(frame)
        return _independent_sigmoid(bundle["model"].predict(matrix))
    if bundle["model_name"] == "catboost_ranker":
        prepared, _ = _prepare_catboost(frame)
        return _independent_sigmoid(bundle["model"].predict(prepared))
    raise ValueError(f"неизвестный ranker: {bundle['model_name']}")


def evaluate_ranker_cv(
    *,
    experiment_id: str,
    feature_set: str,
    model_name: str,
    params: dict[str, Any],
    assignments: pd.DataFrame,
    events: pd.DataFrame,
    target: pd.Series,
    assignment_date: pd.Series,
    folds: tuple[TemporalFold, ...],
    seed: int = RANDOM_STATE,
    context_min_count: int = 250,
) -> ExperimentOutput:
    """Оценивает ranker с дневными группами и независимым sigmoid на inference."""
    started = time.perf_counter()
    groups = FEATURE_SET_GROUPS.get(feature_set, ())
    static_features = None
    if "context" not in groups:
        static_features = build_feature_set(assignments, events, feature_set)

    oof_scores = np.full(len(assignments), np.nan, dtype=float)
    best_iterations: list[int] = []
    feature_counts: list[int] = []
    per_day_parts: list[pd.DataFrame] = []
    importance_parts: list[pd.DataFrame] = []
    for fold in folds:
        if static_features is None:
            spec = FeatureSpec.fit(
                assignments.iloc[fold.train_indices],
                events,
                feature_set,
                context_min_count=context_min_count,
            )
            x_train = spec.transform(assignments.iloc[fold.train_indices], events)
            x_valid = spec.transform(assignments.iloc[fold.valid_indices], events)
        else:
            x_train = static_features.iloc[fold.train_indices]
            x_valid = static_features.iloc[fold.valid_indices]
        feature_counts.append(x_train.shape[1])
        bundle = _fit_ranker(
            x_train,
            target.iloc[fold.train_indices],
            assignment_date.iloc[fold.train_indices],
            x_valid,
            target.iloc[fold.valid_indices],
            assignment_date.iloc[fold.valid_indices],
            model_name,
            params,
        )
        fold_scores = _predict_ranker(bundle, x_valid)
        oof_scores[fold.valid_indices] = fold_scores
        best_iterations.append(bundle["best_iteration"])
        daily = daily_average_precision(
            target.iloc[fold.valid_indices],
            fold_scores,
            assignment_date.iloc[fold.valid_indices],
        )
        fold_days = daily.by_day.copy()
        fold_days.insert(0, "fold", fold.fold)
        fold_days.insert(0, "experiment_id", experiment_id)
        per_day_parts.append(fold_days)
        if model_name == "lgbm_ranker":
            importance_parts.append(_bundle_importance(bundle | {"model_name": "lgbm"}, fold.fold))
        else:
            values = bundle["model"].get_feature_importance(type="PredictionValuesChange")
            importance_parts.append(
                pd.DataFrame(
                    {"feature": x_train.columns, "importance": values, "fold": fold.fold}
                )
            )

    per_day = pd.concat(per_day_parts, ignore_index=True)
    valid_mask = np.isfinite(oof_scores)
    daily_values = per_day["ap"].to_numpy()
    return ExperimentOutput(
        summary={
            "experiment_id": experiment_id,
            "feature_set": feature_set,
            "model": model_name,
            "params_short": json.dumps(params, ensure_ascii=False, sort_keys=True),
            "n_features": int(np.median(feature_counts)),
            "cv_daily_ap_mean": float(daily_values.mean()),
            "cv_daily_ap_std": float(daily_values.std(ddof=1)),
            "cv_daily_ap_min": float(daily_values.min()),
            "holdout_daily_ap": np.nan,
            "ordinary_ap": ordinary_average_precision(
                target.iloc[valid_mask], oof_scores[valid_mask]
            ),
            "runtime_sec": time.perf_counter() - started,
            "best_iteration": int(np.median(best_iterations)),
            "seed": seed,
            "notes": "дневные ranking groups; независимый sigmoid; holdout не использован",
        },
        per_day=per_day,
        oof_scores=oof_scores,
        best_iterations=best_iterations,
        feature_importance=pd.concat(importance_parts, ignore_index=True),
    )


def aggregate_importance(importance: pd.DataFrame) -> pd.DataFrame:
    if importance.empty:
        return importance
    result = importance.groupby("feature", as_index=False)["importance"].mean()
    total = result["importance"].sum()
    result["importance_share"] = result["importance"] / total if total else 0.0
    return result.sort_values("importance", ascending=False, ignore_index=True)
