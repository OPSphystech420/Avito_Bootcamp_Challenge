from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ARTIFACTS_DIR, DATA_DIR, RANDOM_STATE, configure_thread_env  # noqa: E402
from src.features import FeatureSpec  # noqa: E402
from src.metrics import daily_average_precision, ordinary_average_precision  # noqa: E402
from src.modeling import fit_model, predict_model  # noqa: E402
from src.validation import make_blocked_validation_folds, make_temporal_split  # noqa: E402


FEATURE_SET = "events_context_raw"
CONTEXT_MIN_COUNT = 500


@dataclass(frozen=True)
class CachedFold:
    train_indices: np.ndarray
    valid_indices: np.ndarray
    x_train: pd.DataFrame
    x_valid: pd.DataFrame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Настройка моделей на development CV")
    parser.add_argument("--model", choices=["lgbm", "catboost"], default="lgbm")
    parser.add_argument("--trials", type=int, default=30)
    return parser.parse_args()


def _cache_folds(
    train: pd.DataFrame,
    events: pd.DataFrame,
    folds: tuple,
) -> list[CachedFold]:
    cached: list[CachedFold] = []
    for fold in folds:
        train_assignments = train.iloc[fold.train_indices]
        valid_assignments = train.iloc[fold.valid_indices]
        spec = FeatureSpec.fit(
            train_assignments,
            events,
            FEATURE_SET,
            context_min_count=CONTEXT_MIN_COUNT,
        )
        x_train = spec.transform(train_assignments, events)
        x_valid = spec.transform(valid_assignments, events)
        if list(x_train.columns) != list(x_valid.columns):
            raise AssertionError("train/validation feature schema не совпадает")
        cached.append(
            CachedFold(
                train_indices=fold.train_indices,
                valid_indices=fold.valid_indices,
                x_train=x_train,
                x_valid=x_valid,
            )
        )
    return cached


def _evaluate_cached(
    train: pd.DataFrame,
    cached_folds: list[CachedFold],
    model_name: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    started = time.perf_counter()
    oof = np.full(len(train), np.nan)
    best_iterations: list[int] = []
    for cached in cached_folds:
        bundle = fit_model(
            cached.x_train,
            train.iloc[cached.train_indices]["target"],
            model_name,
            params,
            x_valid=cached.x_valid,
            y_valid=train.iloc[cached.valid_indices]["target"],
        )
        oof[cached.valid_indices] = predict_model(bundle, cached.x_valid)
        best_iterations.append(int(bundle["best_iteration"]))
    mask = np.isfinite(oof)
    daily = daily_average_precision(
        train.loc[mask, "target"], oof[mask], train.loc[mask, "assignment_date"]
    )
    return {
        "daily_ap_mean": daily.mean,
        "daily_ap_std": float(daily.by_day["ap"].std(ddof=1)),
        "daily_ap_min": float(daily.by_day["ap"].min()),
        "ordinary_ap": ordinary_average_precision(train.loc[mask, "target"], oof[mask]),
        "best_iteration": int(np.median(best_iterations)),
        "runtime_sec": time.perf_counter() - started,
    }


def _lgbm_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.055, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 63),
        "max_depth": trial.suggest_categorical("max_depth", [-1, 5, 6, 7, 8]),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 110, step=10),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "subsample_freq": trial.suggest_categorical("subsample_freq", [0, 1, 5]),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "max_bin": trial.suggest_categorical("max_bin", [63, 127, 255]),
        "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.15),
        "n_estimators": 1_800,
    }


def _tune_lgbm(
    train: pd.DataFrame,
    primary_cache: list[CachedFold],
    secondary_cache: list[CachedFold],
    n_trials: int,
) -> None:
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        study_name="context_lgbm_primary_daily_ap",
    )

    def objective(trial: optuna.Trial) -> float:
        params = _lgbm_params(trial)
        metrics = _evaluate_cached(train, primary_cache, "lgbm", params)
        for key, value in metrics.items():
            trial.set_user_attr(key, value)
        study.trials_dataframe().to_csv(ARTIFACTS_DIR / "optuna_trials.csv", index=False)
        return float(metrics["daily_ap_mean"])

    study.optimize(objective, n_trials=n_trials, n_jobs=1)
    study.trials_dataframe().to_csv(ARTIFACTS_DIR / "optuna_trials.csv", index=False)
    completed = sorted(
        (trial for trial in study.trials if trial.value is not None),
        key=lambda trial: float(trial.value),
        reverse=True,
    )
    candidate_rows: list[dict[str, Any]] = []
    for trial in completed[:5]:
        params = {**trial.params, "n_estimators": 1_800}
        secondary = _evaluate_cached(train, secondary_cache, "lgbm", params)
        candidate_rows.append(
            {
                "trial": trial.number,
                "primary_mean": trial.value,
                "primary_std": trial.user_attrs["daily_ap_std"],
                "primary_min": trial.user_attrs["daily_ap_min"],
                "secondary_mean": secondary["daily_ap_mean"],
                "secondary_std": secondary["daily_ap_std"],
                "secondary_min": secondary["daily_ap_min"],
                "ordinary_ap": trial.user_attrs["ordinary_ap"],
                "best_iteration": trial.user_attrs["best_iteration"],
                "params": json.dumps(params, sort_keys=True),
            }
        )
    candidates = pd.DataFrame(candidate_rows)
    candidates.to_csv(ARTIFACTS_DIR / "tuning_candidates.csv", index=False)

    best_primary = candidates["primary_mean"].max()
    robust = candidates.loc[
        (candidates["primary_mean"] >= best_primary - 0.0015)
        & (candidates["secondary_mean"] >= 0.681961)
    ]
    pool = robust if not robust.empty else candidates
    chosen = pool.sort_values(
        ["secondary_mean", "primary_mean", "primary_min"], ascending=False
    ).iloc[0]
    chosen_params = json.loads(chosen["params"])
    (ARTIFACTS_DIR / "hpo_lgbm_params.json").write_text(
        json.dumps(chosen_params, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("\nTop candidates")
    print(candidates.to_string(index=False))
    print(f"\nChosen trial: {int(chosen['trial'])}")
    print(json.dumps(chosen_params, ensure_ascii=False, sort_keys=True))


def _catboost_grid() -> list[dict[str, Any]]:
    return [
        {"depth": 5, "learning_rate": 0.035, "l2_leaf_reg": 5.0, "random_strength": 1.0, "bagging_temperature": 1.0, "rsm": 0.9, "iterations": 1_200},
        {"depth": 6, "learning_rate": 0.035, "l2_leaf_reg": 8.0, "random_strength": 0.5, "bagging_temperature": 0.5, "rsm": 0.9, "iterations": 1_200},
        {"depth": 6, "learning_rate": 0.045, "l2_leaf_reg": 5.0, "random_strength": 1.5, "bagging_temperature": 1.0, "rsm": 1.0, "iterations": 1_000},
        {"depth": 7, "learning_rate": 0.03, "l2_leaf_reg": 8.0, "random_strength": 1.0, "bagging_temperature": 0.5, "rsm": 0.85, "iterations": 1_300},
        {"depth": 7, "learning_rate": 0.04, "l2_leaf_reg": 12.0, "random_strength": 0.5, "bagging_temperature": 1.5, "rsm": 0.9, "iterations": 1_100},
        {"depth": 8, "learning_rate": 0.03, "l2_leaf_reg": 10.0, "random_strength": 1.0, "bagging_temperature": 1.0, "rsm": 0.8, "iterations": 1_300},
    ]


def _tune_catboost(
    train: pd.DataFrame,
    primary_cache: list[CachedFold],
    secondary_cache: list[CachedFold],
) -> None:
    rows: list[dict[str, Any]] = []
    for number, params in enumerate(_catboost_grid()):
        primary = _evaluate_cached(train, primary_cache, "catboost", params)
        secondary = _evaluate_cached(train, secondary_cache, "catboost", params)
        rows.append(
            {
                "trial": number,
                "primary_mean": primary["daily_ap_mean"],
                "primary_std": primary["daily_ap_std"],
                "primary_min": primary["daily_ap_min"],
                "secondary_mean": secondary["daily_ap_mean"],
                "secondary_std": secondary["daily_ap_std"],
                "secondary_min": secondary["daily_ap_min"],
                "ordinary_ap": primary["ordinary_ap"],
                "best_iteration": primary["best_iteration"],
                "params": json.dumps(params, sort_keys=True),
            }
        )
        print(
            f"trial={number}: primary={primary['daily_ap_mean']:.6f}; "
            f"secondary={secondary['daily_ap_mean']:.6f}",
            flush=True,
        )
    candidates = pd.DataFrame(rows).sort_values(
        ["primary_mean", "secondary_mean"], ascending=False, ignore_index=True
    )
    candidates.to_csv(ARTIFACTS_DIR / "catboost_tuning_candidates.csv", index=False)
    chosen = candidates.iloc[0]
    chosen_params = json.loads(chosen["params"])
    (ARTIFACTS_DIR / "catboost_params.json").write_text(
        json.dumps(chosen_params, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(candidates.to_string(index=False))


def main() -> None:
    configure_thread_env()
    args = parse_args()
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    events = pd.read_csv(DATA_DIR / "events.csv")
    train["assignment_date"] = pd.to_datetime(train["assignment_date"])
    horizon = pd.to_datetime(test["assignment_date"]).nunique()
    split = make_temporal_split(train["assignment_date"], test_horizon_days=horizon, n_folds=6)
    secondary_folds = make_blocked_validation_folds(
        train["assignment_date"], split.development_dates, validation_block_days=2, n_folds=3
    )
    print("Caching fold-safe feature matrices", flush=True)
    primary_cache = _cache_folds(train, events, split.folds)
    secondary_cache = _cache_folds(train, events, secondary_folds)
    if args.model == "lgbm":
        _tune_lgbm(train, primary_cache, secondary_cache, args.trials)
    else:
        _tune_catboost(train, primary_cache, secondary_cache)


if __name__ == "__main__":
    main()
