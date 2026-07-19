from __future__ import annotations

import os
from pathlib import Path

import psutil


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
CACHE_DIR = ARTIFACTS_DIR / "cache"
CANDIDATES_DIR = ARTIFACTS_DIR / "candidates"

TARGET = "target"
RANDOM_STATE = 42


def safe_thread_count() -> int:
    """Оставляет системе одно физическое ядро и имеет безопасный fallback."""
    physical = psutil.cpu_count(logical=False) or psutil.cpu_count(logical=True) or 2
    return max(1, physical - 1)


N_THREADS = safe_thread_count()


def configure_thread_env() -> None:
    """Ограничивает thread pools до импорта численных библиотек в CLI-сценариях."""
    value = str(N_THREADS)
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(name, value)


def ensure_directories() -> None:
    for path in (ARTIFACTS_DIR, CACHE_DIR, CANDIDATES_DIR):
        path.mkdir(parents=True, exist_ok=True)

