from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    ARTIFACTS_DIR,
    DATA_DIR,
    RANDOM_STATE,
    configure_thread_env,
    ensure_directories,
)
from src.metrics import daily_average_precision, ordinary_average_precision  # noqa: E402
from src.modeling import (  # noqa: E402
    ExperimentOutput,
    aggregate_importance,
    evaluate_feature_set_cv,
    evaluate_ranker_cv,
)
from src.validation import (  # noqa: E402
    folds_to_frame,
    make_blocked_validation_folds,
    make_temporal_split,
)


RESULT_COLUMNS = [
    "experiment_id",
    "display_name",
    "feature_set",
    "model",
    "params_short",
    "n_features",
    "primary_daily_ap_mean",
    "primary_daily_ap_std",
    "primary_daily_ap_min",
    "secondary_daily_ap_mean",
    "secondary_daily_ap_std",
    "secondary_daily_ap_min",
    "ordinary_ap",
    "wins_vs_reference",
    "mean_paired_delta",
    "worst_paired_delta",
    "runtime_sec",
    "best_iteration",
    "seed",
    "status",
    "notes",
]

BASE_LGBM_PARAMS = {
    "class_weight": None,
    "colsample_bytree": 0.7301066274154215,
    "learning_rate": 0.026090991995704655,
    "max_bin": 127,
    "max_depth": 8,
    "min_child_samples": 40,
    "n_estimators": 1_800,
    "num_leaves": 25,
    "reg_alpha": 2.131809803944359,
    "reg_lambda": 0.033060540705101664,
    "subsample": 0.8954461802506362,
    "subsample_freq": 1,
}
BASE_CATBOOST_PARAMS = {
    "depth": 6,
    "iterations": 1_000,
    "l2_leaf_reg": 5.0,
    "learning_rate": 0.04,
    "random_strength": 1.0,
}
LGBM_SEEDS = (RANDOM_STATE, 2026, 3407)


@dataclass(frozen=True)
class ExperimentDefinition:
    experiment_id: str
    display_name: str
    feature_set: str
    model_name: str = "lgbm"
    params: dict[str, Any] | None = None
    context_min_count: int = 250
    status: str = "candidate"
    notes: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Development CV и feature ablation")
    parser.add_argument(
        "--stage", choices=["baseline", "ablations", "models"], default="ablations"
    )
    parser.add_argument("--only", nargs="*", help="ID экспериментов")
    return parser.parse_args()


def _evaluate(
    definition: ExperimentDefinition,
    train: pd.DataFrame,
    events: pd.DataFrame,
    folds: tuple,
) -> ExperimentOutput:
    function: Callable[..., ExperimentOutput]
    function = evaluate_ranker_cv if definition.model_name.endswith("ranker") else evaluate_feature_set_cv
    return function(
        experiment_id=definition.experiment_id,
        feature_set=definition.feature_set,
        model_name=definition.model_name,
        params=definition.params or BASE_LGBM_PARAMS,
        assignments=train,
        events=events,
        target=train["target"],
        assignment_date=train["assignment_date"],
        folds=folds,
        seed=RANDOM_STATE,
        context_min_count=definition.context_min_count,
    )


def _per_day_with_scheme(output: ExperimentOutput, scheme: str) -> pd.DataFrame:
    frame = output.per_day.copy()
    frame.insert(2, "validation_scheme", scheme)
    return frame


def _oof_frame(
    output: ExperimentOutput,
    train: pd.DataFrame,
    model_name: str,
    scheme: str,
) -> pd.DataFrame:
    mask = np.isfinite(output.oof_scores)
    fold_by_index: dict[int, int] = {}
    for row in output.per_day.itertuples(index=False):
        day = pd.Timestamp(row.assignment_date).normalize()
        day_indices = train.index[pd.to_datetime(train["assignment_date"]).dt.normalize().eq(day)]
        for index in day_indices:
            if mask[index]:
                fold_by_index[int(index)] = int(row.fold)
    indices = np.flatnonzero(mask)
    return pd.DataFrame(
        {
            "lead_id": train.iloc[indices]["lead_id"].astype(str).to_numpy(),
            "assignment_date": pd.to_datetime(
                train.iloc[indices]["assignment_date"]
            ).dt.date.astype(str),
            "fold": [fold_by_index[int(index)] for index in indices],
            "target": train.iloc[indices]["target"].to_numpy(dtype=np.int8),
            "model_name": model_name,
            "validation_scheme": scheme,
            "prediction": output.oof_scores[indices],
        }
    )


def _score_output(
    experiment_id: str,
    scores: np.ndarray,
    train: pd.DataFrame,
    template: ExperimentOutput,
    runtime_sec: float,
) -> ExperimentOutput:
    mask = np.isfinite(scores)
    daily = daily_average_precision(
        train.loc[mask, "target"], scores[mask], train.loc[mask, "assignment_date"]
    )
    per_day = daily.by_day.copy()
    date_to_fold = {
        pd.Timestamp(row.assignment_date).normalize(): int(row.fold)
        for row in template.per_day.itertuples(index=False)
    }
    per_day.insert(
        0,
        "fold",
        [date_to_fold[pd.Timestamp(value).normalize()] for value in per_day["assignment_date"]],
    )
    per_day.insert(0, "experiment_id", experiment_id)
    return ExperimentOutput(
        summary={
            "ordinary_ap": ordinary_average_precision(train.loc[mask, "target"], scores[mask]),
            "runtime_sec": runtime_sec,
            "best_iteration": int(np.median(template.best_iterations)),
        },
        per_day=per_day,
        oof_scores=scores,
        best_iterations=template.best_iterations,
        feature_importance=template.feature_importance,
    )


def _summary_row(
    definition: ExperimentDefinition,
    primary: ExperimentOutput,
    secondary: ExperimentOutput,
    *,
    n_features: int,
    reference_days: pd.DataFrame | None = None,
    notes: str = "",
) -> dict[str, Any]:
    primary_values = primary.per_day["ap"].to_numpy()
    secondary_values = secondary.per_day["ap"].to_numpy()
    wins: float = np.nan
    mean_delta: float = np.nan
    worst_delta: float = np.nan
    if reference_days is not None:
        candidate = primary.per_day.assign(
            assignment_date=lambda frame: pd.to_datetime(frame["assignment_date"]).dt.date
        )
        reference = reference_days.assign(
            assignment_date=lambda frame: pd.to_datetime(frame["assignment_date"]).dt.date
        )
        paired = candidate[["assignment_date", "ap"]].merge(
            reference[["assignment_date", "ap"]],
            on="assignment_date",
            suffixes=("_candidate", "_reference"),
            validate="1:1",
        )
        deltas = paired["ap_candidate"] - paired["ap_reference"]
        wins = int((deltas > 0).sum())
        mean_delta = float(deltas.mean())
        worst_delta = float(deltas.min())
    return {
        "experiment_id": definition.experiment_id,
        "display_name": definition.display_name,
        "feature_set": definition.feature_set,
        "model": definition.model_name,
        "params_short": json.dumps(
            definition.params or BASE_LGBM_PARAMS, ensure_ascii=False, sort_keys=True
        ),
        "n_features": n_features,
        "primary_daily_ap_mean": float(primary_values.mean()),
        "primary_daily_ap_std": float(primary_values.std(ddof=1)),
        "primary_daily_ap_min": float(primary_values.min()),
        "secondary_daily_ap_mean": float(secondary_values.mean()),
        "secondary_daily_ap_std": float(secondary_values.std(ddof=1)),
        "secondary_daily_ap_min": float(secondary_values.min()),
        "ordinary_ap": float(primary.summary["ordinary_ap"]),
        "wins_vs_reference": wins,
        "mean_paired_delta": mean_delta,
        "worst_paired_delta": worst_delta,
        "runtime_sec": float(primary.summary["runtime_sec"] + secondary.summary["runtime_sec"]),
        "best_iteration": int(primary.summary["best_iteration"]),
        "seed": RANDOM_STATE,
        "status": definition.status,
        "notes": "; ".join(part for part in [definition.notes, notes] if part),
    }


def _load_results() -> pd.DataFrame:
    path = ARTIFACTS_DIR / "experiment_results.csv"
    if not path.exists():
        return pd.DataFrame(columns=RESULT_COLUMNS)
    current = pd.read_csv(path)
    if set(RESULT_COLUMNS).issubset(current.columns):
        return current[RESULT_COLUMNS]

    display_names = {
        "E00b_logreg_raw_unweighted": "Логистическая регрессия",
        "E01b_lgbm_raw_balanced": "LightGBM, исходные признаки",
        "E04a_lgbm_events_basic_raw": "LightGBM + события",
        "E07_lgbm_tuned_events_basic_raw": "LightGBM, настроенная модель",
        "E08_lgbm_multiseed": "LightGBM, 3 seed",
        "E09_lgbm_catboost_blend": "LightGBM + CatBoost",
    }
    normalized = pd.DataFrame(columns=RESULT_COLUMNS)
    normalized["experiment_id"] = current["experiment_id"]
    normalized["display_name"] = current["experiment_id"].map(display_names).fillna(
        current["experiment_id"]
    )
    normalized["feature_set"] = current["feature_set"]
    normalized["model"] = current["model"]
    normalized["params_short"] = current["params_short"]
    normalized["n_features"] = current["n_features"]
    normalized["primary_daily_ap_mean"] = current["cv_daily_ap_mean"]
    normalized["primary_daily_ap_std"] = current["cv_daily_ap_std"]
    normalized["primary_daily_ap_min"] = current["cv_daily_ap_min"]
    normalized["ordinary_ap"] = current["ordinary_ap"]
    normalized["runtime_sec"] = current["runtime_sec"]
    normalized["best_iteration"] = current["best_iteration"]
    normalized["seed"] = current["seed"]
    normalized["status"] = "superseded"
    normalized["notes"] = "исторический development CV; secondary CV не выполнялась"
    normalized.loc[normalized["experiment_id"].eq("E09_lgbm_catboost_blend"), "n_features"] = 192
    return normalized[RESULT_COLUMNS]


def _save_records(
    rows: list[dict[str, Any]],
    per_day_parts: list[pd.DataFrame],
    oof_parts: list[pd.DataFrame],
) -> None:
    results = _load_results()
    replace_ids = {row["experiment_id"] for row in rows}
    results = pd.concat(
        [results.loc[~results["experiment_id"].isin(replace_ids)], pd.DataFrame(rows)],
        ignore_index=True,
    )
    results[RESULT_COLUMNS].to_csv(ARTIFACTS_DIR / "experiment_results.csv", index=False)

    per_day_path = ARTIFACTS_DIR / "cv_per_day.csv"
    previous_days = pd.read_csv(per_day_path) if per_day_path.exists() else pd.DataFrame()
    if not previous_days.empty:
        previous_days = previous_days.loc[~previous_days["experiment_id"].isin(replace_ids)]
    pd.concat([previous_days, *per_day_parts], ignore_index=True).to_csv(per_day_path, index=False)

    oof_path = ARTIFACTS_DIR / "oof_predictions.parquet"
    previous_oof = pd.read_parquet(oof_path) if oof_path.exists() else pd.DataFrame()
    if not previous_oof.empty:
        previous_oof = previous_oof.loc[~previous_oof["model_name"].isin(replace_ids)]
    pd.concat([previous_oof, *oof_parts], ignore_index=True).to_parquet(oof_path, index=False)


def _run_definition_pair(
    definition: ExperimentDefinition,
    train: pd.DataFrame,
    events: pd.DataFrame,
    primary_folds: tuple,
    secondary_folds: tuple,
    reference_days: pd.DataFrame | None,
) -> tuple[dict[str, Any], list[pd.DataFrame], list[pd.DataFrame], ExperimentOutput]:
    started = time.perf_counter()
    primary = _evaluate(definition, train, events, primary_folds)
    secondary = _evaluate(definition, train, events, secondary_folds)
    n_features = int(primary.summary["n_features"])
    row = _summary_row(
        definition,
        primary,
        secondary,
        n_features=n_features,
        reference_days=reference_days,
        notes=f"полный runtime {time.perf_counter() - started:.1f} с",
    )
    days = [
        _per_day_with_scheme(primary, "primary_1d"),
        _per_day_with_scheme(secondary, "secondary_2d"),
    ]
    oof = [
        _oof_frame(primary, train, definition.experiment_id, "primary_1d"),
        _oof_frame(secondary, train, definition.experiment_id, "secondary_2d"),
    ]
    return row, days, oof, primary


def _baseline_stage(
    train: pd.DataFrame,
    events: pd.DataFrame,
    primary_folds: tuple,
    secondary_folds: tuple,
) -> None:
    scheme_outputs: dict[str, list[ExperimentOutput]] = {}
    all_days: list[pd.DataFrame] = []
    all_oof: list[pd.DataFrame] = []
    for scheme, folds in (("primary_1d", primary_folds), ("secondary_2d", secondary_folds)):
        outputs = []
        for seed in LGBM_SEEDS:
            definition = ExperimentDefinition(
                experiment_id=f"E07_seed_{seed}",
                display_name=f"LightGBM, seed {seed}",
                feature_set="events_basic_raw",
                params={**BASE_LGBM_PARAMS, "random_state": seed},
            )
            output = _evaluate(definition, train, events, folds)
            outputs.append(output)
            all_oof.append(_oof_frame(output, train, definition.experiment_id, scheme))
        scheme_outputs[scheme] = outputs

    multiseed: dict[str, ExperimentOutput] = {}
    for scheme, outputs in scheme_outputs.items():
        stack = np.vstack([output.oof_scores for output in outputs])
        valid_columns = np.isfinite(stack).any(axis=0)
        scores = np.full(stack.shape[1], np.nan)
        scores[valid_columns] = np.nanmean(stack[:, valid_columns], axis=0)
        runtime = sum(float(output.summary["runtime_sec"]) for output in outputs)
        multiseed[scheme] = _score_output("E08_lgbm_multiseed", scores, train, outputs[0], runtime)
        all_days.append(_per_day_with_scheme(multiseed[scheme], scheme))
        all_oof.append(_oof_frame(multiseed[scheme], train, "E08_lgbm_multiseed", scheme))

    catboost: dict[str, ExperimentOutput] = {}
    cat_definition = ExperimentDefinition(
        experiment_id="E06_catboost_events_advanced_raw",
        display_name="CatBoost + расширенные события",
        feature_set="events_advanced_raw",
        model_name="catboost",
        params=BASE_CATBOOST_PARAMS,
    )
    for scheme, folds in (("primary_1d", primary_folds), ("secondary_2d", secondary_folds)):
        catboost[scheme] = _evaluate(cat_definition, train, events, folds)
        all_oof.append(_oof_frame(catboost[scheme], train, cat_definition.experiment_id, scheme))

    blend: dict[str, ExperimentOutput] = {}
    for scheme in ("primary_1d", "secondary_2d"):
        scores = 0.8 * multiseed[scheme].oof_scores + 0.2 * catboost[scheme].oof_scores
        blend[scheme] = _score_output(
            "E09_lgbm_catboost_blend",
            scores,
            train,
            multiseed[scheme],
            float(multiseed[scheme].summary["runtime_sec"])
            + float(catboost[scheme].summary["runtime_sec"]),
        )
        all_days.append(_per_day_with_scheme(blend[scheme], scheme))
        all_oof.append(_oof_frame(blend[scheme], train, "E09_lgbm_catboost_blend", scheme))

    e07_definition = ExperimentDefinition(
        experiment_id="E07_lgbm_tuned_events_basic_raw",
        display_name="LightGBM, настроенная модель",
        feature_set="events_basic_raw",
        params=BASE_LGBM_PARAMS,
        status="reference_single",
    )
    e08_definition = ExperimentDefinition(
        experiment_id="E08_lgbm_multiseed",
        display_name="LightGBM, 3 seed",
        feature_set="events_basic_raw",
        model_name="lgbm_multiseed",
        params={"seeds": LGBM_SEEDS},
        status="reference",
    )
    e09_definition = ExperimentDefinition(
        experiment_id="E09_lgbm_catboost_blend",
        display_name="LightGBM + CatBoost",
        feature_set="events_basic_raw + events_advanced_raw",
        model_name="blend",
        params={"lgbm_weight": 0.8, "catboost_weight": 0.2},
        status="rejected_complexity",
    )
    e07_alias: dict[str, ExperimentOutput] = {}
    for scheme in ("primary_1d", "secondary_2d"):
        source = scheme_outputs[scheme][0]
        e07_alias[scheme] = _score_output(
            "E07_lgbm_tuned_events_basic_raw",
            source.oof_scores.copy(),
            train,
            source,
            float(source.summary["runtime_sec"]),
        )
        all_oof.append(
            _oof_frame(e07_alias[scheme], train, "E07_lgbm_tuned_events_basic_raw", scheme)
        )
    rows = [
        _summary_row(
            e07_definition,
            e07_alias["primary_1d"],
            e07_alias["secondary_2d"],
            n_features=164,
        ),
        _summary_row(
            e08_definition,
            multiseed["primary_1d"],
            multiseed["secondary_2d"],
            n_features=164,
        ),
        _summary_row(
            e09_definition,
            blend["primary_1d"],
            blend["secondary_2d"],
            n_features=192,
            reference_days=multiseed["primary_1d"].per_day,
            notes="LightGBM 164; CatBoost 192; unique union 192",
        ),
    ]
    all_days.extend(
        [
            _per_day_with_scheme(e07_alias["primary_1d"], "primary_1d"),
            _per_day_with_scheme(e07_alias["secondary_2d"], "secondary_2d"),
        ]
    )
    _save_records(rows, all_days, all_oof)
    aggregate_importance(
        pd.concat([output.feature_importance for output in scheme_outputs["primary_1d"]])
    ).to_csv(ARTIFACTS_DIR / "feature_importance.csv", index=False)
    print(pd.DataFrame(rows)[RESULT_COLUMNS].to_string(index=False))


def _ablation_definitions() -> list[ExperimentDefinition]:
    return [
        ExperimentDefinition("A01_calendar_without_weekday", "Без weekday и weekend", "events_basic_raw_no_calendar"),
        ExperimentDefinition(
            "A02_calendar_hour_only",
            "Только assignment hour из календарных признаков",
            "events_basic_raw_no_calendar",
            notes="в raw-схеме совпадает с вариантом без weekday и weekend",
        ),
        ExperimentDefinition("F01_recency_by_type", "Recency по типам событий", "events_recency_raw"),
        ExperimentDefinition("F02_short_windows", "Короткие event-окна", "events_short_windows_raw"),
        ExperimentDefinition("F03_activity_velocity", "Скорость активности", "events_velocity_raw"),
        ExperimentDefinition("F04_event_sequence", "Последовательность событий", "events_sequence_raw"),
        ExperimentDefinition("F05_sessions_30m", "Сессии, gap 30 минут", "events_sessions_30m_raw"),
        ExperimentDefinition("F05_sessions_60m", "Сессии, gap 60 минут", "events_sessions_60m_raw"),
        ExperimentDefinition("F05_sessions_120m", "Сессии, gap 120 минут", "events_sessions_120m_raw"),
        ExperimentDefinition("F06_context_100", "Event × context, threshold 100", "events_context_raw", context_min_count=100),
        ExperimentDefinition("F06_context_250", "Event × context, threshold 250", "events_context_raw", context_min_count=250),
        ExperimentDefinition("F06_context_500", "Event × context, threshold 500", "events_context_raw", context_min_count=500),
        ExperimentDefinition(
            "S01_context_seed_2026",
            "Event × context, seed 2026",
            "events_context_raw",
            params={**BASE_LGBM_PARAMS, "random_state": 2026},
            context_min_count=500,
            status="seed_check",
        ),
        ExperimentDefinition(
            "S01_context_seed_3407",
            "Event × context, seed 3407",
            "events_context_raw",
            params={**BASE_LGBM_PARAMS, "random_state": 3407},
            context_min_count=500,
            status="seed_check",
        ),
        ExperimentDefinition("F07_event_price", "Динамика цены событий", "events_price_raw"),
        ExperimentDefinition("F08_behavior_diversity", "Разнообразие поведения", "events_diversity_raw"),
        ExperimentDefinition("F09_tabular_ratios", "Небольшая группа ratios", "events_tabular_ratios_raw"),
        ExperimentDefinition("F10_combined_candidate", "Объединение event-групп", "events_candidate_raw"),
    ]


def _load_reference_days(experiment_id: str) -> pd.DataFrame:
    per_day = pd.read_csv(ARTIFACTS_DIR / "cv_per_day.csv")
    return per_day.loc[
        per_day["experiment_id"].eq(experiment_id)
        & per_day["validation_scheme"].eq("primary_1d")
    ]


def _run_definitions(
    definitions: list[ExperimentDefinition],
    selected_ids: set[str],
    train: pd.DataFrame,
    events: pd.DataFrame,
    primary_folds: tuple,
    secondary_folds: tuple,
) -> None:
    reference_days = _load_reference_days("E07_lgbm_tuned_events_basic_raw")
    rows: list[dict[str, Any]] = []
    days: list[pd.DataFrame] = []
    oof: list[pd.DataFrame] = []
    importance: dict[str, pd.DataFrame] = {}
    for definition in definitions:
        if selected_ids and definition.experiment_id not in selected_ids:
            continue
        print(f"{definition.experiment_id}: {definition.display_name}", flush=True)
        row, day_parts, oof_parts, primary = _run_definition_pair(
            definition,
            train,
            events,
            primary_folds,
            secondary_folds,
            reference_days,
        )
        rows.append(row)
        days.extend(day_parts)
        oof.extend(oof_parts)
        importance[definition.experiment_id] = aggregate_importance(primary.feature_importance)
        _save_records(rows, days, oof)
        print(
            f"  primary={row['primary_daily_ap_mean']:.6f}; "
            f"secondary={row['secondary_daily_ap_mean']:.6f}; "
            f"delta={row['mean_paired_delta']:+.6f}; wins={row['wins_vs_reference']}",
            flush=True,
        )
    for experiment_id, frame in importance.items():
        frame.to_csv(ARTIFACTS_DIR / "cache" / f"importance__{experiment_id}.csv", index=False)


def main() -> None:
    configure_thread_env()
    ensure_directories()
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
    primary_frame = folds_to_frame(split).assign(validation_scheme="primary_1d")
    secondary_frame = pd.DataFrame(
        [
            {
                "fold": fold.fold,
                "train_end": fold.train_end,
                "valid_start": fold.valid_start,
                "valid_end": fold.valid_end,
                "train_rows": len(fold.train_indices),
                "valid_rows": len(fold.valid_indices),
                "validation_scheme": "secondary_2d",
            }
            for fold in secondary_folds
        ]
    )
    pd.concat([primary_frame, secondary_frame], ignore_index=True).to_csv(
        ARTIFACTS_DIR / "validation_folds.csv", index=False
    )

    if args.stage == "baseline":
        _baseline_stage(train, events, split.folds, secondary_folds)
        return
    if not (ARTIFACTS_DIR / "oof_predictions.parquet").exists():
        raise FileNotFoundError("сначала выполните --stage baseline")

    selected_ids = set(args.only or [])
    if args.stage == "ablations":
        definitions = _ablation_definitions()
    else:
        definitions = [
            ExperimentDefinition(
                "M00_catboost_context",
                "CatBoost + event × context",
                "events_context_raw",
                model_name="catboost",
                params=BASE_CATBOOST_PARAMS,
                context_min_count=500,
            ),
            ExperimentDefinition(
                "M01_lgbm_ranker",
                "LightGBM Ranker",
                "events_context_raw",
                model_name="lgbm_ranker",
                params={
                    **BASE_LGBM_PARAMS,
                    "objective": "lambdarank",
                    "n_estimators": 1_200,
                },
                context_min_count=500,
            ),
            ExperimentDefinition(
                "M02_catboost_ranker",
                "CatBoost Ranker",
                "events_context_raw",
                model_name="catboost_ranker",
                params={
                    "depth": 6,
                    "iterations": 800,
                    "l2_leaf_reg": 5.0,
                    "learning_rate": 0.04,
                },
                context_min_count=500,
            ),
        ]
        tuned_lgbm_path = ARTIFACTS_DIR / "hpo_lgbm_params.json"
        if tuned_lgbm_path.exists():
            definitions.append(
                ExperimentDefinition(
                    "H01_lgbm_tuned_context",
                    "LightGBM context, HPO",
                    "events_context_raw",
                    params=json.loads(tuned_lgbm_path.read_text(encoding="utf-8")),
                    context_min_count=500,
                )
            )
        tuned_catboost_path = ARTIFACTS_DIR / "catboost_params.json"
        if tuned_catboost_path.exists():
            definitions.append(
                ExperimentDefinition(
                    "H02_catboost_tuned_context",
                    "CatBoost context, настройка",
                    "events_context_raw",
                    model_name="catboost",
                    params=json.loads(tuned_catboost_path.read_text(encoding="utf-8")),
                    context_min_count=500,
                )
            )
    _run_definitions(
        definitions,
        selected_ids,
        train,
        events,
        split.folds,
        secondary_folds,
    )


if __name__ == "__main__":
    main()
