from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features import FeatureSpec, build_feature_set
from src.modeling import fit_model, predict_model


def load_ensemble_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def fit_predict_ensemble(
    train: pd.DataFrame,
    predict_frame: pd.DataFrame,
    events: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Обучает зафиксированный ансамбль и возвращает независимые score объектов."""
    lgbm_train = build_feature_set(train, events, config["feature_set"])
    lgbm_predict = build_feature_set(predict_frame, events, config["feature_set"])
    lgbm_predictions: list[np.ndarray] = []
    for seed in config["lgbm_seeds"]:
        params = {**config["lgbm_params"], "random_state": seed}
        iterations = int(config["lgbm_iterations_by_seed"][str(seed)])
        bundle = fit_model(
            lgbm_train,
            train["target"],
            "lgbm",
            params,
            n_estimators=iterations,
        )
        lgbm_predictions.append(predict_model(bundle, lgbm_predict))
    lgbm_scores = np.mean(np.vstack(lgbm_predictions), axis=0)

    catboost_weight = float(config["catboost_weight"])
    if catboost_weight > 0:
        catboost_train = build_feature_set(train, events, config["catboost_feature_set"])
        catboost_predict = build_feature_set(predict_frame, events, config["catboost_feature_set"])
        catboost_bundle = fit_model(
            catboost_train,
            train["target"],
            "catboost",
            config["catboost_params"],
            n_estimators=int(config["catboost_iterations"]),
        )
        catboost_scores = predict_model(catboost_bundle, catboost_predict)
    else:
        catboost_scores = np.zeros(len(predict_frame), dtype=float)

    ensemble_scores = float(config["lgbm_weight"]) * lgbm_scores + catboost_weight * catboost_scores
    return {
        "ensemble": ensemble_scores,
        "lgbm_multiseed": lgbm_scores,
        "catboost": catboost_scores,
    }


def fit_predict_final(
    train: pd.DataFrame,
    predict_frame: pd.DataFrame,
    events: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Обучает замороженный fold-safe candidate и возвращает независимые probabilities."""
    spec = FeatureSpec.fit(
        train,
        events,
        config["feature_set"],
        context_min_count=int(config["context_min_count"]),
    )
    x_train = spec.transform(train, events)
    x_predict = spec.transform(predict_frame, events)
    if list(x_train.columns) != list(x_predict.columns):
        raise AssertionError("train/predict feature schema не совпадает")
    expected_features = int(config["n_features_base"]) + int(
        config["n_features_per_context"]
    ) * len(spec.context_values)
    if x_train.shape[1] != expected_features:
        raise AssertionError("число признаков не согласуется с frozen FeatureSpec rule")

    result: dict[str, np.ndarray] = {}
    weighted = np.zeros(len(predict_frame), dtype=float)
    weight_sum = 0.0
    for model_config in config["models"]:
        bundle = fit_model(
            x_train,
            train["target"],
            "lgbm",
            model_config["params"],
            n_estimators=int(model_config["iterations"]),
        )
        scores = predict_model(bundle, x_predict)
        weight = float(model_config["weight"])
        result[str(model_config["name"])] = scores
        weighted += weight * scores
        weight_sum += weight
    if not np.isclose(weight_sum, 1.0):
        raise AssertionError("веса final ensemble должны давать сумму 1")
    result["ensemble"] = weighted
    return result
