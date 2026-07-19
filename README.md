# Приоритизация обращений: Classic ML

Модель оценивает вероятность целевого действия в течение пяти дней и ранжирует обращения внутри каждой даты назначения.

> **Итог:** равновесный ансамбль из трех LightGBM с fold-safe `event_type × ctx_seq` признаками. Основная development CV — `0.69311 ± 0.02461`, дополнительная CV — `0.68816`, фиксированный временной holdout — `0.70086`. Все события фильтруются строгим условием `event_ts < assignment_ts`.

```mermaid
flowchart LR
    A[train / test] --> B[Проверка данных]
    C[events] --> D[event_ts меньше assignment_ts]
    B --> E[Табличные признаки]
    D --> F[Event features]
    E --> G[Временная CV]
    F --> G
    G --> H[3 LightGBM]
    H --> I[submission.csv]
```

## Подход

- Основная схема: шесть expanding folds, следующий день используется для validation.
- Дополнительная схема: три expanding folds с двухдневными validation-блоками.
- Последние пять дат train образуют фиксированный временной holdout. Он не использовался в текущем цикле выбора признаков, параметров или весов.
- `FeatureSpec` обучает context vocabulary только на train-части каждого fold; rare и unseen значения переходят в `__OTHER__`.
- Raw `lead_id` и `user_id`, дневные ranks, percentiles и статистики полного будущего дня исключены.
- Score каждого обращения вычисляется независимо и находится в `[0, 1]`.

| Вариант | Основная Daily AP | Дополнительная Daily AP | Min |
|---|---:|---:|---:|
| Старый LightGBM, 3 seed | 0.65518 | 0.64930 | 0.61433 |
| LightGBM + context-взаимодействия | 0.68854 | 0.68196 | 0.65476 |
| Финальный LightGBM ensemble | **0.69311** | **0.68816** | **0.66196** |

Финальный ансамбль улучшил single context model на `+0.00457` основной и `+0.00620` дополнительной CV, выиграл 5 из 6 дней. CatBoost-blend добавлял только `+0.00056` и был отклонен как неоправданное усложнение. На фиксированном holdout новый candidate получил `0.70086` против `0.68119` у старого LightGBM; эта оценка приведена только как финальная диагностика.

## Данные

После скачивания архива ожидается такая структура:

```text
data/
├── train.csv
├── test.csv
└── events.csv
```

CSV исключены через `.gitignore` и не включаются в публичный репозиторий.

## Запуск на macOS и Linux

Требуются CPython 3.11 или 3.12, `pip` и `venv`.

```bash
python3 --version
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip setuptools wheel
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check . --exclude .venv
.venv/bin/python run_solution.py
```

Выполнение notebook с чистого kernel:

```bash
.venv/bin/jupyter nbconvert \
  --to notebook \
  --execute solution.ipynb \
  --output solution.executed.ipynb \
  --ExecutePreprocessor.timeout=-1
```

Platform notes:

- macOS: при необходимости `brew install python@3.11 libomp`;
- Ubuntu/Debian: пакеты `python3`, `python3-venv`, `python3-pip`, `libgomp1`.

Финальный прогон выполнен на MacBook Pro M4 Max, macOS arm64, CPython 3.11. Код не зависит от абсолютных путей и рассчитан на обычный CPU-запуск в macOS или Linux.

## Эксперименты

```bash
.venv/bin/python scripts/run_experiments.py --stage baseline
.venv/bin/python scripts/run_experiments.py --stage ablations
.venv/bin/python scripts/tune_models.py --model lgbm --trials 30
.venv/bin/python scripts/tune_models.py --model catboost
.venv/bin/python scripts/run_experiments.py --stage models
.venv/bin/python scripts/evaluate_ensembles.py
```

`scripts/evaluate_holdout.py` предназначен только для финальной отчетной проверки после заморозки candidate. Численный журнал находится в `artifacts/experiment_results.csv`.

## Структура

```text
.
├── README.md
├── requirements.txt
├── quickstart.ipynb
├── solution.ipynb
├── run_solution.py
├── sample_submission.csv
├── submission.csv
├── data/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── features.py
│   ├── metrics.py
│   ├── modeling.py
│   ├── pipeline.py
│   ├── submission.py
│   └── validation.py
├── tests/
│   ├── test_event_leakage.py
│   ├── test_features.py
│   ├── test_metrics.py
│   ├── test_submission.py
│   └── test_validation.py
├── scripts/
│   ├── run_experiments.py
│   ├── tune_models.py
│   ├── evaluate_ensembles.py
│   └── evaluate_holdout.py
└── artifacts/
    ├── baseline_config.json
    ├── blend_search.csv
    ├── catboost_params.json
    ├── catboost_tuning_candidates.csv
    ├── cv_per_day.csv
    ├── experiment_results.csv
    ├── feature_group_importance.csv
    ├── feature_importance.csv
    ├── final_config.json
    ├── holdout_per_day.csv
    ├── holdout_summary.json
    ├── hpo_lgbm_params.json
    ├── leakage_report.csv
    ├── optuna_trials.csv
    ├── run_summary.json
    ├── tuning_candidates.csv
    ├── validation_folds.csv
    └── candidates/
        ├── metadata.json
        ├── submission_alternative_model.csv
        └── submission_best_single.csv
```

## Файлы для отправки

1. `submission.csv` — финальный candidate;
2. `artifacts/candidates/submission_best_single.csv` — более простой single LightGBM;
3. `artifacts/candidates/submission_alternative_model.csv` — настроенный CatBoost для модельной диверсификации.

Holdout использовался только для первого файла. Метрики, SHA-256 и корреляции кандидатов сохранены в `artifacts/candidates/metadata.json`. Автоматической отправки на платформу нет.
