from __future__ import annotations

import hashlib
import json

from src.config import ARTIFACTS_DIR, DATA_DIR, ROOT, configure_thread_env, ensure_directories

configure_thread_env()

import pandas as pd  # noqa: E402

from src.features import FeatureSpec, leakage_report  # noqa: E402
from src.modeling import fit_model, predict_model  # noqa: E402
from src.pipeline import fit_predict_final, load_ensemble_config  # noqa: E402
from src.submission import make_submission, save_submission  # noqa: E402


def main() -> None:
    ensure_directories()
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    events = pd.read_csv(DATA_DIR / "events.csv")
    if set(train.columns) - {"target"} != set(test.columns):
        raise AssertionError("схемы train/test не совпадают")
    if not train["lead_id"].is_unique or not test["lead_id"].is_unique:
        raise AssertionError("lead_id должны быть уникальны")

    audit = leakage_report(pd.concat([train, test], ignore_index=True), events)
    if audit["events_after_assignment"] <= 0:
        raise AssertionError("ожидались будущие события для проверки строгого фильтра")

    config = load_ensemble_config(ARTIFACTS_DIR / "final_config.json")
    predictions = fit_predict_final(train, test, events, config)
    main_submission = make_submission(test, predictions["ensemble"])
    save_submission(main_submission, test, ROOT / "submission.csv")

    best_single = make_submission(test, predictions["lgbm_base_seed_42"])
    save_submission(
        best_single,
        test,
        ARTIFACTS_DIR / "candidates" / "submission_best_single.csv",
    )

    spec = FeatureSpec.fit(
        train,
        events,
        config["feature_set"],
        context_min_count=int(config["context_min_count"]),
    )
    x_train = spec.transform(train, events)
    x_test = spec.transform(test, events)
    catboost_params = load_ensemble_config(ARTIFACTS_DIR / "catboost_params.json")
    catboost_bundle = fit_model(
        x_train,
        train["target"],
        "catboost",
        catboost_params,
        n_estimators=518,
    )
    alternative_scores = predict_model(catboost_bundle, x_test)
    alternative = make_submission(test, alternative_scores)
    save_submission(
        alternative,
        test,
        ARTIFACTS_DIR / "candidates" / "submission_alternative_model.csv",
    )

    def file_sha256(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    results = pd.read_csv(ARTIFACTS_DIR / "experiment_results.csv").set_index("experiment_id")
    holdout = load_ensemble_config(ARTIFACTS_DIR / "holdout_summary.json")
    candidates = [
        (
            "submission.csv",
            ROOT / "submission.csv",
            "S04_context_robust_ensemble",
            holdout["candidate"]["daily_ap_mean"],
            main_submission,
        ),
        (
            "submission_best_single.csv",
            ARTIFACTS_DIR / "candidates" / "submission_best_single.csv",
            "F06_context_500",
            None,
            best_single,
        ),
        (
            "submission_alternative_model.csv",
            ARTIFACTS_DIR / "candidates" / "submission_alternative_model.csv",
            "H02_catboost_tuned_context",
            None,
            alternative,
        ),
    ]
    metadata = []
    for name, path, experiment_id, holdout_metric, frame in candidates:
        experiment = results.loc[experiment_id]
        metadata.append(
            {
                "file": name,
                "experiment_id": experiment_id,
                "model": experiment["model"],
                "feature_set": experiment["feature_set"],
                "development_primary_daily_ap": float(experiment["primary_daily_ap_mean"]),
                "development_secondary_daily_ap": float(
                    experiment["secondary_daily_ap_mean"]
                ),
                "holdout_daily_ap": holdout_metric,
                "sha256": file_sha256(path),
                "correlation_with_main": float(frame["score"].corr(main_submission["score"])),
            }
        )
    (ARTIFACTS_DIR / "candidates" / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    summary = {
        "train_rows": len(train),
        "test_rows": len(test),
        "n_test_dates": int(pd.to_datetime(test["assignment_date"]).nunique()),
        "score_min": float(main_submission["score"].min()),
        "score_max": float(main_submission["score"].max()),
        "score_mean": float(main_submission["score"].mean()),
        "score_unique": int(main_submission["score"].nunique()),
        "submission_sha256": file_sha256(ROOT / "submission.csv"),
        "feature_count": x_train.shape[1],
        "context_vocabulary": list(spec.context_values),
        "leakage_report": audit,
    }
    (ARTIFACTS_DIR / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("submission.csv is ready")
    print(pd.Series(summary | {"leakage_report": "artifacts/leakage_report.csv"}).to_string())


if __name__ == "__main__":
    main()
