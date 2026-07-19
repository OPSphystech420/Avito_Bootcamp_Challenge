import pandas as pd
import pytest

from src.features import (
    FeatureSpec,
    build_grouped_event_features,
    build_small_tabular_features,
)


def _assignments() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "lead_id": ["lead_1", "lead_2"],
            "assignment_ts": ["2026-01-02 12:00:00", "2026-01-03 12:00:00"],
            "assignment_date": ["2026-01-02", "2026-01-03"],
            "item_price_log": [10.0, 11.0],
        }
    )


def _events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "lead_id": ["lead_1", "lead_1", "lead_1", "lead_2"],
            "event_ts": [
                "2026-01-02 11:30:00",
                "2026-01-02 09:00:00",
                "2026-01-01 20:00:00",
                "2026-01-03 11:00:00",
            ],
            "event_type": ["item_view", "chat_open", "favorite", "call_click"],
            "item_price_log": [9.8, 9.9, 10.0, 10.8],
            "src_slot": [1.0, 2.0, 1.0, 3.0],
            "ctx_seq": ["c01", "c01", "c02", "c99"],
        }
    )


def test_short_windows_and_recency_are_exact() -> None:
    result = build_grouped_event_features(
        _assignments().iloc[[0]], _events(), ("short_windows", "recency")
    ).iloc[0]
    assert result["event_count_1h"] == 1
    assert result["event_count_3h"] == 2
    assert result["event_count_12h"] == 2
    assert result["event_count_1d"] == 3
    assert result["event_hours_since_last__item_view"] == pytest.approx(0.5)
    assert result["event_high_intent_hours_since_last"] == pytest.approx(3.0)


@pytest.mark.parametrize(
    ("gap_group", "expected_sessions"),
    [("sessions_30m", 3), ("sessions_60m", 3), ("sessions_120m", 3)],
)
def test_session_boundary(gap_group: str, expected_sessions: int) -> None:
    result = build_grouped_event_features(
        _assignments().iloc[[0]], _events(), (gap_group,)
    ).iloc[0]
    assert result["event_session_count"] == expected_sessions
    assert result["event_last_session_size"] == 1


def test_context_vocabulary_is_fit_only_on_train_assignments() -> None:
    train_assignments = _assignments().iloc[[0]]
    valid_assignments = _assignments().iloc[[1]]
    spec = FeatureSpec.fit(
        train_assignments,
        _events(),
        "events_context_raw",
        context_min_count=2,
    )
    assert spec.context_values == ("c01",)

    train_features = spec.transform(train_assignments, _events())
    valid_features = spec.transform(valid_assignments, _events())
    assert list(train_features.columns) == list(valid_features.columns)
    assert valid_features.loc[valid_features.index[0], "event_last_ctx_seq"] == "__OTHER__"
    assert "c99" not in " ".join(valid_features.columns)


def test_zero_denominator_has_explicit_flag() -> None:
    frame = pd.DataFrame(
        {
            "leadgen_prev_answered_30d": [0.0],
            "leadgen_prev_assigned_30d": [0.0],
            "leadgen_prev_positive_30d": [0.0],
            "user_contacts_30d": [0.0],
            "item_views_30d": [0.0],
            "chat_opens_30d": [0.0],
            "call_clicks_30d": [0.0],
            "item_views_7d": [0.0],
        }
    )
    features = build_small_tabular_features(frame)
    assert pd.isna(features.loc[0, "tab_contacts_to_views_30d"])
    assert features.loc[0, "tab_contacts_to_views_30d__zero_denominator"] == 1
