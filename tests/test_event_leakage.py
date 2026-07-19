import pandas as pd
import pytest

from src.features import build_event_features


def test_only_strictly_past_event_is_used() -> None:
    assignments = pd.DataFrame(
        {
            "lead_id": ["lead_1"],
            "assignment_ts": ["2026-01-02 12:00:00"],
            "item_price_log": [10.0],
        }
    )
    events = pd.DataFrame(
        {
            "lead_id": ["lead_1", "lead_1", "lead_1"],
            "event_ts": [
                "2026-01-02 11:00:00",
                "2026-01-02 12:00:00",
                "2026-01-02 13:00:00",
            ],
            "event_type": ["item_view", "favorite", "call_click"],
            "item_price_log": [9.5, 9.7, 9.9],
            "src_slot": [1.0, 2.0, 3.0],
            "ctx_seq": ["c01", "c02", "c03"],
        }
    )

    result = build_event_features(assignments, events, advanced=True)

    assert len(result) == 1
    assert result["lead_id"].is_unique
    assert result.loc[0, "event_count_total"] == 1
    assert result.loc[0, "event_count__item_view"] == 1
    assert result.loc[0, "event_count__favorite"] == 0
    assert result.loc[0, "event_count__call_click"] == 0
    assert result.loc[0, "event_recency_days"] == pytest.approx(1 / 24)


def test_lead_without_history_gets_zero_count_and_nan_recency() -> None:
    assignments = pd.DataFrame(
        {
            "lead_id": ["lead_1", "lead_2"],
            "assignment_ts": ["2026-01-02 12:00:00", "2026-01-03 12:00:00"],
            "item_price_log": [10.0, 11.0],
        }
    )
    events = pd.DataFrame(
        {
            "lead_id": ["lead_1"],
            "event_ts": ["2026-01-02 11:00:00"],
            "event_type": ["item_view"],
            "item_price_log": [9.5],
            "src_slot": [1.0],
            "ctx_seq": ["c01"],
        }
    )

    result = build_event_features(assignments, events)

    second = result.loc[result["lead_id"] == "lead_2"].iloc[0]
    assert second["event_count_total"] == 0
    assert pd.isna(second["event_recency_days"])

