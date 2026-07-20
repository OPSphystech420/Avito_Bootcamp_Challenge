# Приоритизация обращений: Classic ML

Модель оценивает вероятность успешного целевого действия в течение пяти дней после назначения и ранжирует обращения внутри каждого дня.

> [!NOTE]
> На скрытой тестовой выборке получено **Daily AP = 0.71248** и **Average Precision = 0.71375**. Локальные метрики ниже использовались для выбора признаков и моделей до отправки решения.

**Итоговый подход:** ансамбль из трех LightGBM с fold-safe признаками `event_type × ctx_seq`. Основная временная CV составила `0.69311 ± 0.02461`, дополнительная CV — `0.68816 ± 0.02733`, фиксированный временной holdout — `0.70086`.

```mermaid
flowchart LR
    A[train.csv / test.csv] --> B[Проверка данных]
    C[events.csv] --> D[event_ts меньше assignment_ts]
    B --> E[Табличные признаки]
    D --> F[Признаки из событий]
    E --> G[Временная валидация]
    F --> G
    G --> H[3 LightGBM]
    H --> I[submission.csv]
```

## Подход

1. Основная схема валидации состоит из шести expanding folds: модель обучается на прошлом и проверяется на следующем дне.
2. Дополнительная схема содержит три expanding folds с двухдневными validation блоками.
3. Последние пять дат train используются как фиксированный временной holdout и не участвуют в текущем цикле выбора признаков, параметров или весов.
4. `FeatureSpec` формирует словарь контекстов только по train части каждого fold. Редкие и неизвестные значения переходят в `__OTHER__`.
5. Raw `lead_id`, `user_id`, дневные ranks, percentiles и статистики полного будущего дня не используются.
6. Score каждого обращения вычисляется независимо и находится в `[0, 1]`.

| Модель | Основная Daily AP | Дополнительная Daily AP | Минимум по дню |
|---|---:|---:|---:|
| LightGBM, 3 seed | 0.65518 | 0.64930 | 0.61433 |
| LightGBM + взаимодействия событий и контекста | 0.68854 | 0.68196 | 0.65476 |
| **Финальный ансамбль LightGBM** | **0.69311** | **0.68816** | **0.66196** |

На основной CV финальный ансамбль улучшил одиночную модель с context-признаками на `+0.00457` и выиграл 5 из 6 дней. Добавление CatBoost давало только `+0.00056`, поэтому более сложный ансамбль был отклонен.

На временном holdout новый вариант получил `0.70086` против `0.68119` у предыдущего LightGBM. Эта оценка использовалась только как финальная диагностика после фиксации решения.

## Данные

После скачивания архива ожидается следующая структура:

```text
data/
├── train.csv
├── test.csv
└── events.csv
```

Исходные CSV не включаются в публичный репозиторий

> [!NOTE]
> В `events.csv` найдено 16 124 события после момента назначения, или 6.33% совпавших событий. Они исключаются до любых агрегаций строгим условием `event_ts < assignment_ts`. События ровно в момент назначения также не допускаются.

## Запуск на macOS и Linux

Требуются CPython 3.11 или 3.12, `pip` и модуль `venv`.

```bash
python3 --version
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip setuptools wheel
.venv/bin/python -m pip install -r requirements.txt
```

Проверка и полный запуск:

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check . --exclude .venv
.venv/bin/python run_solution.py
```

> [!TIP]
> Для воспроизведения итогового `submission.csv` достаточно запустить `run_solution.py`. Скрипты из `scripts/` нужны только для повторения baseline, ablation, настройки моделей и проверки ансамблей.

Выполнение:

```bash
.venv/bin/jupyter nbconvert \
  --to notebook \
  --execute solution.ipynb \
  --output solution.executed.ipynb \
  --ExecutePreprocessor.timeout=-1
```

Примечания:

- macOS: при необходимости `brew install python@3.11 libomp`;
- Ubuntu/Debian: пакеты `python3`, `python3-venv`, `python3-pip`, `libgomp1`.

Финальный прогон выполнен на macOS arm64, CPython 3.11

## Эксперименты

Основные исследовательские этапы можно повторить отдельно:

```bash
.venv/bin/python scripts/run_experiments.py --stage baseline
.venv/bin/python scripts/run_experiments.py --stage ablations
.venv/bin/python scripts/tune_models.py --model lgbm --trials 30
.venv/bin/python scripts/tune_models.py --model catboost
.venv/bin/python scripts/run_experiments.py --stage models
.venv/bin/python scripts/evaluate_ensembles.py
```

`scripts/evaluate_holdout.py` предназначен только для финальной отчетной проверки после заморозки candidate. Численный журнал находится в `artifacts/experiment_results.csv`.

## Постобработка score

Отдельно проверены [преобразования](artifacts/test_e11) финального score:

- `global_sigmoid` слегка улучшает Brier и log loss, но не может улучшить
  ранговую метрику
- `oof_percentile` сохраняет порядок, но уничтожает смысл score как
  вероятности и сильно ухудшает calibration
- `daily_rank` не меняет Daily AP, зато на primary OOF повышает обычный AP на
  `+0.000828`

Все монотонные преобразования сохранили порядок обращений внутри дня, поэтому Daily AP не изменился

В финальном решении оставлен `raw probability`: этот вариант не требует знания полного дневного батча, сохраняет вероятностный смысл score и подходит для независимого скоринга

## Структура

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── quickstart.ipynb
├── solution.ipynb
├── run_solution.py
├── sample_submission.csv
├── submission.csv
├── data/
├── src/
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
    ├── experiment_results.csv
    ├── final_config.json
    ├── feature_importance.csv
    ├── feature_group_importance.csv
    ├── holdout_summary.json
    ├── validation_folds.csv
    ├── test_e11/
    └── candidates/
```

## Воспроизводимость

- random seed зафиксированы для NumPy, LightGBM, CatBoost и Optuna;
- категориальные словари формируются только по обучающей части каждого fold;
- число деревьев финальных моделей зафиксировано в `artifacts/final_config.json`;
- проверки временной утечки, метрики и формата submission находятся в `tests/`;
- итоговый файл создается в корне проекта как `submission.csv`.

Альтернативные модели и их метаданные сохранены в `artifacts/candidates/` только для аудита
