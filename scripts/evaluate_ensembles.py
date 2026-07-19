from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ARTIFACTS_DIR  # noqa: E402
from src.metrics import daily_average_precision, ordinary_average_precision  # noqa: E402


SEED_MODELS = ("F06_context_500", "S01_context_seed_2026", "S01_context_seed_3407")
FINAL_LGBM_MODELS = (
    "F06_context_500",
    "S01_context_seed_3407",
    "H01_lgbm_tuned_context",
)
CATBOOST_MODEL = "H02_catboost_tuned_context"


def _scored_frame(oof: pd.DataFrame, scheme: str, models: tuple[str, ...]) -> pd.DataFrame:
    selected = oof.loc[
        oof["validation_scheme"].eq(scheme) & oof["model_name"].isin(models)
    ]
    keys = ["lead_id", "assignment_date", "fold", "target", "validation_scheme"]
    wide = selected.pivot(index=keys, columns="model_name", values="prediction").reset_index()
    if wide[list(models)].isna().any().any():
        raise AssertionError("OOF models должны покрывать одинаковые validation-строки")
    return wide


def _metrics(frame: pd.DataFrame, score_column: str) -> tuple[dict[str, float], pd.DataFrame]:
    daily = daily_average_precision(frame["target"], frame[score_column], frame["assignment_date"])
    by_day = daily.by_day.merge(
        frame[["assignment_date", "fold"]].drop_duplicates(),
        on="assignment_date",
        how="left",
        validate="1:1",
    )
    return (
        {
            "mean": daily.mean,
            "std": float(by_day["ap"].std(ddof=1)),
            "min": float(by_day["ap"].min()),
            "ordinary_ap": ordinary_average_precision(frame["target"], frame[score_column]),
        },
        by_day,
    )


def _paired(candidate: pd.DataFrame, reference: pd.DataFrame) -> dict[str, float]:
    candidate_days = candidate[["assignment_date", "ap"]].assign(
        assignment_date=lambda frame: pd.to_datetime(frame["assignment_date"]).dt.date
    )
    reference_days = reference[["assignment_date", "ap"]].assign(
        assignment_date=lambda frame: pd.to_datetime(frame["assignment_date"]).dt.date
    )
    compared = candidate_days.merge(
        reference_days,
        on="assignment_date",
        suffixes=("_candidate", "_reference"),
        validate="1:1",
    )
    delta = compared["ap_candidate"] - compared["ap_reference"]
    return {
        "wins": int((delta > 0).sum()),
        "mean_delta": float(delta.mean()),
        "worst_delta": float(delta.min()),
    }


def _result_row(
    experiment_id: str,
    display_name: str,
    model: str,
    params: dict[str, object],
    primary_metrics: dict[str, float],
    secondary_metrics: dict[str, float],
    paired: dict[str, float],
    status: str,
    notes: str,
) -> dict[str, object]:
    return {
        "experiment_id": experiment_id,
        "display_name": display_name,
        "feature_set": "events_context_raw; context_min_count=500",
        "model": model,
        "params_short": json.dumps(params, ensure_ascii=False, sort_keys=True),
        "n_features": 214,
        "primary_daily_ap_mean": primary_metrics["mean"],
        "primary_daily_ap_std": primary_metrics["std"],
        "primary_daily_ap_min": primary_metrics["min"],
        "secondary_daily_ap_mean": secondary_metrics["mean"],
        "secondary_daily_ap_std": secondary_metrics["std"],
        "secondary_daily_ap_min": secondary_metrics["min"],
        "ordinary_ap": primary_metrics["ordinary_ap"],
        "wins_vs_reference": paired["wins"],
        "mean_paired_delta": paired["mean_delta"],
        "worst_paired_delta": paired["worst_delta"],
        "runtime_sec": 0.0,
        "best_iteration": np.nan,
        "seed": "42,2026,3407",
        "status": status,
        "notes": notes,
    }


def main() -> None:
    oof_path = ARTIFACTS_DIR / "oof_predictions.parquet"
    oof = pd.read_parquet(oof_path)
    per_day_all = pd.read_csv(ARTIFACTS_DIR / "cv_per_day.csv")
    results = pd.read_csv(ARTIFACTS_DIR / "experiment_results.csv")

    scheme_frames: dict[str, pd.DataFrame] = {}
    multiseed_metrics: dict[str, dict[str, float]] = {}
    multiseed_days: dict[str, pd.DataFrame] = {}
    for scheme in ("primary_1d", "secondary_2d"):
        frame = _scored_frame(oof, scheme, SEED_MODELS)
        frame["prediction"] = frame[list(SEED_MODELS)].mean(axis=1)
        scheme_frames[scheme] = frame
        multiseed_metrics[scheme], multiseed_days[scheme] = _metrics(frame, "prediction")

    reference_days = per_day_all.loc[
        per_day_all["experiment_id"].eq("E08_lgbm_multiseed")
        & per_day_all["validation_scheme"].eq("primary_1d")
    ]
    multiseed_paired = _paired(multiseed_days["primary_1d"], reference_days)

    final_metrics: dict[str, dict[str, float]] = {}
    final_days: dict[str, pd.DataFrame] = {}
    for scheme in ("primary_1d", "secondary_2d"):
        frame = _scored_frame(oof, scheme, FINAL_LGBM_MODELS)
        frame["prediction"] = frame[list(FINAL_LGBM_MODELS)].mean(axis=1)
        final_metrics[scheme], final_days[scheme] = _metrics(frame, "prediction")
    single_days = per_day_all.loc[
        per_day_all["experiment_id"].eq("F06_context_500")
        & per_day_all["validation_scheme"].eq("primary_1d")
    ]
    final_vs_single = _paired(final_days["primary_1d"], single_days)
    final_paired = _paired(final_days["primary_1d"], reference_days)

    blend_rows: list[dict[str, float]] = []
    blend_days_by_weight: dict[tuple[str, float], pd.DataFrame] = {}
    for weight in np.round(np.arange(0, 0.5001, 0.05), 2):
        row: dict[str, float] = {"catboost_weight": float(weight)}
        for scheme in ("primary_1d", "secondary_2d"):
            frame = _scored_frame(oof, scheme, (*FINAL_LGBM_MODELS, CATBOOST_MODEL))
            frame["lgbm_multiseed"] = frame[list(FINAL_LGBM_MODELS)].mean(axis=1)
            frame["blend"] = (1 - weight) * frame["lgbm_multiseed"] + weight * frame[
                CATBOOST_MODEL
            ]
            metrics, days = _metrics(frame, "blend")
            blend_days_by_weight[(scheme, float(weight))] = days
            row[f"{scheme}_mean"] = metrics["mean"]
            row[f"{scheme}_min"] = metrics["min"]
        paired = _paired(
            blend_days_by_weight[("primary_1d", float(weight))],
            final_days["primary_1d"],
        )
        row.update(
            wins_vs_best_single=paired["wins"],
            mean_paired_delta=paired["mean_delta"],
            worst_paired_delta=paired["worst_delta"],
        )
        blend_rows.append(row)
    blend_search = pd.DataFrame(blend_rows)

    leave_one_day_weights: list[dict[str, object]] = []
    primary_days = sorted(final_days["primary_1d"]["assignment_date"].astype(str))
    for held_out_day in primary_days:
        candidates = []
        for weight in blend_search["catboost_weight"]:
            days = blend_days_by_weight[("primary_1d", float(weight))]
            score = days.loc[days["assignment_date"].astype(str).ne(held_out_day), "ap"].mean()
            candidates.append((float(score), -float(weight), float(weight)))
        chosen = max(candidates)[2]
        leave_one_day_weights.append({"held_out_day": held_out_day, "chosen_weight": chosen})
    weight_stability = pd.DataFrame(leave_one_day_weights)

    eligible = blend_search.loc[
        (blend_search["primary_1d_mean"] - final_metrics["primary_1d"]["mean"] >= 0.002)
        & (blend_search["secondary_2d_mean"] >= final_metrics["secondary_2d"]["mean"])
        & (blend_search["wins_vs_best_single"] >= 4)
    ]
    if eligible.empty:
        chosen_weight = 0.0
        blend_status = "rejected_complexity"
    else:
        chosen_weight = float(
            eligible.sort_values(
                ["primary_1d_mean", "secondary_2d_mean"], ascending=False
            ).iloc[0]["catboost_weight"]
        )
        blend_status = "candidate"

    blend_metrics: dict[str, dict[str, float]] = {}
    blend_days: dict[str, pd.DataFrame] = {}
    blend_oof_parts: list[pd.DataFrame] = []
    multiseed_oof_parts: list[pd.DataFrame] = []
    final_oof_parts: list[pd.DataFrame] = []
    for scheme in ("primary_1d", "secondary_2d"):
        frame = _scored_frame(oof, scheme, (*SEED_MODELS, *FINAL_LGBM_MODELS, CATBOOST_MODEL))
        frame["lgbm_multiseed"] = frame[list(SEED_MODELS)].mean(axis=1)
        frame["lgbm_final"] = frame[list(FINAL_LGBM_MODELS)].mean(axis=1)
        frame["blend"] = (1 - chosen_weight) * frame["lgbm_final"] + chosen_weight * frame[
            CATBOOST_MODEL
        ]
        blend_metrics[scheme], blend_days[scheme] = _metrics(frame, "blend")
        common = frame[["lead_id", "assignment_date", "fold", "target", "validation_scheme"]]
        multiseed_part = common.copy()
        multiseed_part["model_name"] = "S02_context_multiseed"
        multiseed_part["prediction"] = frame["lgbm_multiseed"]
        multiseed_oof_parts.append(multiseed_part)
        final_part = common.copy()
        final_part["model_name"] = "S04_context_robust_ensemble"
        final_part["prediction"] = frame["lgbm_final"]
        final_oof_parts.append(final_part)
        blend_part = common.copy()
        blend_part["model_name"] = "S03_context_catboost_blend"
        blend_part["prediction"] = frame["blend"]
        blend_oof_parts.append(blend_part)

    blend_paired = _paired(blend_days["primary_1d"], final_days["primary_1d"])
    rows = [
        _result_row(
            "S02_context_multiseed",
            "LightGBM context, 3 seed",
            "lgbm_multiseed",
            {"seeds": [42, 2026, 3407]},
            multiseed_metrics["primary_1d"],
            multiseed_metrics["secondary_2d"],
            multiseed_paired,
            "alternative",
            "paired reference: старый E08",
        ),
        _result_row(
            "S04_context_robust_ensemble",
            "LightGBM context, устойчивый ансамбль",
            "lgbm_ensemble",
            {"models": list(FINAL_LGBM_MODELS), "weights": [1 / 3, 1 / 3, 1 / 3]},
            final_metrics["primary_1d"],
            final_metrics["secondary_2d"],
            final_paired,
            "final_candidate",
            (
                "paired reference: старый E08; "
                f"vs single mean delta {final_vs_single['mean_delta']:.6f}, "
                f"wins {final_vs_single['wins']}/6, worst {final_vs_single['worst_delta']:.6f}; "
                "unique feature union 214"
            ),
        ),
        _result_row(
            "S03_context_catboost_blend",
            "LightGBM context + CatBoost",
            "blend",
            {"catboost_weight": chosen_weight, "lgbm_weight": 1 - chosen_weight},
            blend_metrics["primary_1d"],
            blend_metrics["secondary_2d"],
            blend_paired,
            blend_status,
            "paired reference: финальный LightGBM ensemble; вес выбран только по development OOF",
        ),
    ]

    replace_ids = {row["experiment_id"] for row in rows}
    results = pd.concat(
        [results.loc[~results["experiment_id"].isin(replace_ids)], pd.DataFrame(rows)],
        ignore_index=True,
    )
    results.to_csv(ARTIFACTS_DIR / "experiment_results.csv", index=False)

    day_parts = []
    for experiment_id, values in (
        ("S02_context_multiseed", multiseed_days),
        ("S04_context_robust_ensemble", final_days),
        ("S03_context_catboost_blend", blend_days),
    ):
        for scheme, frame in values.items():
            part = frame.copy()
            part.insert(0, "validation_scheme", scheme)
            part.insert(0, "experiment_id", experiment_id)
            day_parts.append(part)
    per_day_all = pd.concat(
        [per_day_all.loc[~per_day_all["experiment_id"].isin(replace_ids)], *day_parts],
        ignore_index=True,
    )
    per_day_all.to_csv(ARTIFACTS_DIR / "cv_per_day.csv", index=False)

    oof = pd.concat(
        [
            oof.loc[~oof["model_name"].isin(replace_ids)],
            *multiseed_oof_parts,
            *final_oof_parts,
            *blend_oof_parts,
        ],
        ignore_index=True,
    )
    oof.to_parquet(oof_path, index=False)
    blend_search.merge(
        weight_stability.groupby("chosen_weight").size().rename("loo_selection_count"),
        left_on="catboost_weight",
        right_index=True,
        how="left",
    ).fillna({"loo_selection_count": 0}).to_csv(ARTIFACTS_DIR / "blend_search.csv", index=False)

    print(pd.DataFrame(rows).to_string(index=False))
    print("\nLeave-one-day-out weights")
    print(weight_stability.to_string(index=False))


if __name__ == "__main__":
    main()
