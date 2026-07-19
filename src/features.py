from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd


NON_FEATURE_COLUMNS = {
    "lead_id",
    "user_id",
    "assignment_ts",
    "assignment_date",
    "target",
    "split",
}
WINDOWS = (1, 3, 7, 14, 30, 90)
KEY_ACTIVITY_BASES = (
    "item_views",
    "item_favorites",
    "detail_expands",
    "photo_swipes",
    "search_views",
    "user_contacts",
    "chat_opens",
    "call_clicks",
)
EVENT_TYPES = ("item_view", "search", "favorite", "chat_open", "call_click")
HIGH_INTENT_TYPES = ("chat_open", "call_click")
CONTEXT_INTERACTION_TYPES = ("favorite", "chat_open", "call_click")

FEATURE_SET_GROUPS: dict[str, tuple[str, ...]] = {
    "events_recency_raw": ("recency",),
    "events_short_windows_raw": ("short_windows",),
    "events_velocity_raw": ("velocity",),
    "events_sequence_raw": ("sequence",),
    "events_sessions_30m_raw": ("sessions_30m",),
    "events_sessions_60m_raw": ("sessions_60m",),
    "events_sessions_120m_raw": ("sessions_120m",),
    "events_context_raw": ("context",),
    "events_price_raw": ("price",),
    "events_diversity_raw": ("diversity",),
    "events_tabular_ratios_raw": ("tabular_ratios",),
    "events_candidate_raw": (
        "recency",
        "short_windows",
        "velocity",
        "sequence",
        "sessions_60m",
        "context",
        "price",
        "diversity",
    ),
}


@dataclass(frozen=True)
class FeatureSpec:
    """Fold-specific vocabulary for feature groups that learn from data."""

    feature_set: str
    context_values: tuple[str, ...] = ()
    context_min_count: int = 250

    @classmethod
    def fit(
        cls,
        assignments: pd.DataFrame,
        events: pd.DataFrame,
        feature_set: str,
        *,
        context_min_count: int = 250,
    ) -> FeatureSpec:
        groups = FEATURE_SET_GROUPS.get(feature_set, ())
        context_values: tuple[str, ...] = ()
        if "context" in groups:
            work = _past_events(assignments, events)
            counts = work["ctx_seq"].astype("string").value_counts()
            context_values = tuple(sorted(counts[counts >= context_min_count].index.astype(str)))
        return cls(
            feature_set=feature_set,
            context_values=context_values,
            context_min_count=context_min_count,
        )

    def transform(self, assignments: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
        return build_feature_set(assignments, events, self.feature_set, spec=self)


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    result = numerator / denominator.replace(0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan)


def _categorical_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame if not pd.api.types.is_numeric_dtype(frame[column])]


def build_tabular_features(data: pd.DataFrame, derived: bool = False) -> pd.DataFrame:
    """Строит label-free признаки одной строки, доступные в assignment_ts."""
    frame = data.drop(columns=[c for c in NON_FEATURE_COLUMNS if c in data], errors="ignore").copy()
    if not derived:
        for column in _categorical_columns(frame):
            frame[column] = frame[column].astype("string").fillna("__MISSING__")
        return frame

    additions: dict[str, pd.Series] = {}
    hour = data["assignment_hour"].astype(float)
    weekday = data["assignment_weekday"].astype(float)
    additions["assignment_hour_sin"] = np.sin(2 * np.pi * hour / 24)
    additions["assignment_hour_cos"] = np.cos(2 * np.pi * hour / 24)
    additions["assignment_weekday_sin"] = np.sin(2 * np.pi * weekday / 7)
    additions["assignment_weekday_cos"] = np.cos(2 * np.pi * weekday / 7)
    additions["is_working_hour"] = hour.between(9, 18).astype("int8")
    additions["numeric_missing_count"] = data.select_dtypes(include=np.number).isna().sum(axis=1)

    count_columns = [
        column
        for column in frame
        if any(column.endswith(f"_{window}d") for window in WINDOWS)
        and pd.api.types.is_numeric_dtype(frame[column])
    ]
    for column in count_columns:
        additions[f"log1p__{column}"] = np.log1p(frame[column].clip(lower=0))

    for base in KEY_ACTIVITY_BASES:
        required = [f"{base}_{window}d" for window in (1, 7, 30, 90)]
        if not all(column in frame for column in required):
            continue
        additions[f"{base}__rate_7d"] = frame[f"{base}_7d"] / 7
        additions[f"{base}__rate_30d"] = frame[f"{base}_30d"] / 30
        additions[f"{base}__rate_90d"] = frame[f"{base}_90d"] / 90
        additions[f"{base}__recent_to_30d"] = _safe_ratio(
            frame[f"{base}_7d"] / 7, frame[f"{base}_30d"] / 30
        )
        additions[f"{base}__30d_to_90d"] = _safe_ratio(
            frame[f"{base}_30d"] / 30, frame[f"{base}_90d"] / 90
        )
        additions[f"{base}__has_1d"] = frame[f"{base}_1d"].fillna(0).gt(0).astype("int8")

    for window in WINDOWS:
        assigned = frame[f"leadgen_prev_assigned_{window}d"]
        answered = frame[f"leadgen_prev_answered_{window}d"]
        positive = frame[f"leadgen_prev_positive_{window}d"]
        additions[f"history_answer_rate_{window}d"] = (answered + 0.5) / (assigned + 2.0)
        additions[f"history_positive_rate_{window}d"] = (positive + 0.5) / (assigned + 2.0)

    interactions = {
        "region__car_segment": ("region", "car_segment"),
        "source__channel": ("lead_source", "lead_channel"),
        "tenure__price_bucket": ("user_tenure_bucket", "price_bucket"),
    }
    for name, (left, right) in interactions.items():
        additions[name] = data[left].astype("string") + "__" + data[right].astype("string")

    frame = pd.concat([frame, pd.DataFrame(additions, index=frame.index)], axis=1)

    for column in _categorical_columns(frame):
        frame[column] = frame[column].astype("string").fillna("__MISSING__")
    return frame


def leakage_report(assignments: pd.DataFrame, events: pd.DataFrame) -> dict[str, float | int]:
    required = assignments[["lead_id", "assignment_ts"]].copy()
    required["assignment_ts"] = pd.to_datetime(required["assignment_ts"], errors="raise")
    work = events[["lead_id", "event_ts"]].merge(required, on="lead_id", how="inner", validate="m:1")
    work["event_ts"] = pd.to_datetime(work["event_ts"], errors="coerce")
    before = work["event_ts"] < work["assignment_ts"]
    equal = work["event_ts"] == work["assignment_ts"]
    after = work["event_ts"] > work["assignment_ts"]
    past_leads = work.loc[before, "lead_id"].nunique()
    return {
        "events_total": int(len(events)),
        "events_matched_to_leads": int(len(work)),
        "events_before_assignment": int(before.sum()),
        "events_equal_assignment": int(equal.sum()),
        "events_after_assignment": int(after.sum()),
        "future_event_share": float(after.mean()) if len(work) else 0.0,
        "leads_without_past_events": int(assignments["lead_id"].nunique() - past_leads),
    }


def _past_events(assignments: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    lead_context = assignments[["lead_id", "assignment_ts", "item_price_log"]].copy()
    lead_context["assignment_ts"] = pd.to_datetime(lead_context["assignment_ts"], errors="raise")
    work = events.copy()
    work["event_ts"] = pd.to_datetime(work["event_ts"], errors="coerce")
    work = work.merge(lead_context, on="lead_id", how="inner", suffixes=("_event", "_lead"), validate="m:1")
    # единственная допустимая временная граница
    work = work.loc[work["event_ts"] < work["assignment_ts"]].copy()
    work["age_days"] = (work["assignment_ts"] - work["event_ts"]).dt.total_seconds() / 86_400
    work["event_date"] = work["event_ts"].dt.normalize()
    return work


def _pivot_count(
    work: pd.DataFrame, column: str, prefix: str, allowed: Iterable[object] | None = None
) -> pd.DataFrame:
    result = work.pivot_table(index="lead_id", columns=column, values="event_ts", aggfunc="size", fill_value=0)
    if allowed is not None:
        result = result.reindex(columns=list(allowed), fill_value=0)
    result.columns = [f"{prefix}{value}" for value in result.columns]
    return result


def build_event_features(
    assignments: pd.DataFrame,
    events: pd.DataFrame,
    advanced: bool = False,
) -> pd.DataFrame:
    """Векторизованно агрегирует только события строго раньше назначения."""
    lead_ids = assignments[["lead_id"]].copy()
    work = _past_events(assignments, events)
    event_types = tuple(sorted(events["event_type"].dropna().unique()))

    grouped = work.groupby("lead_id", sort=False, observed=True)
    features = grouped.agg(
        event_count_total=("event_ts", "size"),
        event_active_days=("event_date", "nunique"),
        event_type_nunique=("event_type", "nunique"),
        event_src_slot_nunique=("src_slot", "nunique"),
        event_ctx_seq_nunique=("ctx_seq", "nunique"),
        event_recency_days=("age_days", "min"),
        event_history_days=("age_days", "max"),
        event_price_mean=("item_price_log_event", "mean"),
        event_price_std=("item_price_log_event", "std"),
        event_price_min=("item_price_log_event", "min"),
        event_price_max=("item_price_log_event", "max"),
        event_src_slot_mean=("src_slot", "mean"),
        event_src_slot_std=("src_slot", "std"),
    )
    features = features.join(_pivot_count(work, "event_type", "event_count__", event_types), how="left")

    for window in (1, 3, 7, 14, 30):
        window_events = work.loc[work["age_days"] <= window]
        counts = window_events.groupby("lead_id", observed=True).size().rename(f"event_count_{window}d")
        features = features.join(counts, how="left")
        typed = _pivot_count(window_events, "event_type", f"event_{window}d__", event_types)
        features = features.join(typed, how="left")

    if advanced and not work.empty:
        recency_by_type = work.pivot_table(index="lead_id", columns="event_type", values="age_days", aggfunc="min")
        recency_by_type.columns = [f"event_recency__{column}" for column in recency_by_type]
        features = features.join(recency_by_type, how="left")

        type_counts = _pivot_count(work, "event_type", "", event_types)
        for event_type in event_types:
            features[f"event_share__{event_type}"] = type_counts[event_type] / features["event_count_total"]
        shares = type_counts.div(type_counts.sum(axis=1), axis=0).replace(0, np.nan)
        features["event_type_entropy"] = -(shares * np.log(shares)).sum(axis=1)

        chronological = work.sort_values(["lead_id", "event_ts"], kind="mergesort").copy()
        chronological["gap_hours"] = chronological.groupby("lead_id", observed=True)["event_ts"].diff().dt.total_seconds() / 3_600
        gap_stats = chronological.groupby("lead_id", observed=True)["gap_hours"].agg(["mean", "median", "std", "max"])
        gap_stats.columns = [f"event_gap_hours_{column}" for column in gap_stats]
        features = features.join(gap_stats, how="left")

        chronological["new_session"] = chronological["gap_hours"].isna() | chronological["gap_hours"].gt(0.5)
        chronological["session_id"] = chronological.groupby("lead_id", observed=True)["new_session"].cumsum()
        session_sizes = chronological.groupby(["lead_id", "session_id"], observed=True).size().rename("session_size").reset_index()
        session_stats = session_sizes.groupby("lead_id", observed=True).agg(
            event_session_count=("session_id", "nunique"),
            event_session_mean_size=("session_size", "mean"),
            event_last_session_size=("session_size", "last"),
        )
        features = features.join(session_stats, how="left")

        reverse = chronological.sort_values(["lead_id", "event_ts"], ascending=[True, False], kind="mergesort")
        reverse["rank_from_last"] = reverse.groupby("lead_id", observed=True).cumcount()
        last_types = reverse.loc[reverse["rank_from_last"].lt(2)].pivot(index="lead_id", columns="rank_from_last", values="event_type")
        last_types = last_types.rename(columns={0: "event_last_type", 1: "event_previous_type"})
        features = features.join(last_types, how="left")

        bins = [0, 1, 3, 7, 14, 30, np.inf]
        labels = ["0_1d", "1_3d", "3_7d", "7_14d", "14_30d", "30d_plus"]
        work["age_bin"] = pd.cut(work["age_days"], bins=bins, labels=labels, right=True, include_lowest=True)
        interval_counts = _pivot_count(work, "age_bin", "event_interval__", labels)
        features = features.join(interval_counts, how="left")

        high_intent = type_counts.get("chat_open", 0) + type_counts.get("call_click", 0) + type_counts.get("favorite", 0)
        features["event_high_intent_share"] = high_intent / features["event_count_total"]
        features["event_high_intent_to_views"] = high_intent / (type_counts.get("item_view", 0) + 1)

    lead_price = assignments.set_index("lead_id")["item_price_log"]
    features["event_price_diff_mean"] = features["event_price_mean"] - lead_price
    features["event_price_range"] = features["event_price_max"] - features["event_price_min"]

    result = lead_ids.merge(features.reset_index(), on="lead_id", how="left", validate="1:1")
    count_tokens = ("count", "nunique", "active_days", "session_count", "interval")
    count_columns = [column for column in result if column != "lead_id" and any(token in column for token in count_tokens)]
    result[count_columns] = result[count_columns].fillna(0)
    for column in _categorical_columns(result.drop(columns="lead_id")):
        result[column] = result[column].astype("string").fillna("__NO_EVENT__")
    if not result["lead_id"].is_unique or len(result) != len(assignments):
        raise AssertionError("event features должны сохранять одну строку на lead_id")
    return result


def _entropy_from_counts(counts: pd.Series, name: str) -> pd.Series:
    totals = counts.groupby(level=0).transform("sum")
    probabilities = counts / totals
    values = -(probabilities * np.log(probabilities)).groupby(level=0).sum()
    return values.rename(name)


def _recency_features(work: pd.DataFrame) -> pd.DataFrame:
    typed = (
        work.groupby(["lead_id", "event_type"], observed=True)
        .agg(
            count=("event_ts", "size"),
            active_days=("event_date", "nunique"),
            hours_since_last=("age_hours", "min"),
            hours_since_first=("age_hours", "max"),
        )
        .reset_index()
    )
    typed["history_span_hours"] = typed["hours_since_first"] - typed["hours_since_last"]
    typed["event_rate_per_day"] = typed["count"] / np.maximum(
        typed["hours_since_first"] / 24, 1 / 24
    )
    typed["log1p_count"] = np.log1p(typed["count"])
    typed["has_event"] = 1

    parts: list[pd.DataFrame] = []
    for value_column in (
        "active_days",
        "hours_since_last",
        "hours_since_first",
        "history_span_hours",
        "event_rate_per_day",
        "log1p_count",
        "has_event",
    ):
        pivot = typed.pivot(index="lead_id", columns="event_type", values=value_column)
        pivot = pivot.reindex(columns=EVENT_TYPES)
        pivot.columns = [f"event_{value_column}__{event_type}" for event_type in pivot]
        parts.append(pivot)

    high_intent = work.loc[work["event_type"].isin(HIGH_INTENT_TYPES)]
    high = high_intent.groupby("lead_id", observed=True).agg(
        event_high_intent_count=("event_ts", "size"),
        event_high_intent_active_days=("event_date", "nunique"),
        event_high_intent_hours_since_last=("age_hours", "min"),
        event_high_intent_hours_since_first=("age_hours", "max"),
    )
    high["event_high_intent_has_event"] = 1
    high["event_high_intent_rate_per_day"] = high["event_high_intent_count"] / np.maximum(
        high["event_high_intent_hours_since_first"] / 24, 1 / 24
    )
    return pd.concat([*parts, high], axis=1)


def _short_window_features(work: pd.DataFrame) -> pd.DataFrame:
    features = pd.DataFrame(index=pd.Index(work["lead_id"].unique(), name="lead_id"))
    for hours in (1, 3, 6, 12):
        recent = work.loc[work["age_hours"] <= hours]
        features[f"event_count_{hours}h"] = recent.groupby("lead_id", observed=True).size()
        typed = _pivot_count(recent, "event_type", f"event_{hours}h__", EVENT_TYPES)
        features = features.join(typed, how="left")

    bins = [0, 3, 12, 24, 72, 168, 336, 720]
    labels = ["0_3h", "3_12h", "12_24h", "1_3d", "3_7d", "7_14d", "14_30d"]
    intervals = work.loc[work["age_hours"] <= 720].copy()
    intervals["age_interval"] = pd.cut(
        intervals["age_hours"],
        bins=bins,
        labels=labels,
        right=True,
        include_lowest=True,
    )
    features = features.join(
        _pivot_count(intervals, "age_interval", "event_interval__", labels), how="left"
    )
    return features


def _velocity_features(work: pd.DataFrame) -> pd.DataFrame:
    features = pd.DataFrame(index=pd.Index(work["lead_id"].unique(), name="lead_id"))
    typed = _pivot_count(work, "event_type", "", EVENT_TYPES)
    total = typed.sum(axis=1)
    high_intent = typed[list(HIGH_INTENT_TYPES)].sum(axis=1)
    item_views = typed["item_view"]
    favorites = typed["favorite"]

    recent_3h = work.loc[work["age_hours"] <= 3].groupby("lead_id", observed=True).size()
    recent_24h = work.loc[work["age_hours"] <= 24].groupby("lead_id", observed=True).size()
    recent_7d = work.loc[work["age_hours"] <= 168].groupby("lead_id", observed=True).size()
    recent_30d = work.loc[work["age_hours"] <= 720].groupby("lead_id", observed=True).size()
    active_days_30d = (
        work.loc[work["age_hours"] <= 720]
        .groupby("lead_id", observed=True)["event_date"]
        .nunique()
    )

    features["event_ratio_3h_to_30d"] = recent_3h / recent_30d.replace(0, np.nan)
    features["event_ratio_24h_to_30d"] = recent_24h / recent_30d.replace(0, np.nan)
    features["event_rate_delta_24h_vs_7d"] = recent_24h - recent_7d / 7
    features["event_count_24h_per_active_day_30d"] = recent_24h / active_days_30d.replace(
        0, np.nan
    )
    features["event_high_intent_to_item_view"] = high_intent / item_views.replace(0, np.nan)
    features["event_contact_share"] = high_intent / total.replace(0, np.nan)
    features["event_favorite_to_item_view"] = favorites / item_views.replace(0, np.nan)
    features["event_zero_item_view"] = item_views.eq(0).astype("int8")
    features["event_zero_total"] = total.eq(0).astype("int8")
    return features


def _sequence_features(work: pd.DataFrame) -> pd.DataFrame:
    chronological = work.sort_values(["lead_id", "event_ts"], kind="mergesort").copy()
    chronological["gap_hours"] = (
        chronological.groupby("lead_id", observed=True)["event_ts"].diff().dt.total_seconds()
        / 3_600
    )
    gaps = chronological.groupby("lead_id", observed=True)["gap_hours"].agg(
        event_gap_hours_mean="mean",
        event_gap_hours_median="median",
        event_gap_hours_std="std",
        event_gap_hours_max="max",
    )

    reverse = chronological.sort_values(
        ["lead_id", "event_ts"], ascending=[True, False], kind="mergesort"
    ).copy()
    reverse["rank_from_last"] = reverse.groupby("lead_id", observed=True).cumcount()
    last_rows = reverse.loc[reverse["rank_from_last"] < 3]
    last_types = last_rows.pivot(
        index="lead_id", columns="rank_from_last", values="event_type"
    ).reindex(columns=[0, 1, 2])
    last_types.columns = ["event_last_type", "event_second_last_type", "event_third_last_type"]
    last_types["event_last_two_transition"] = (
        last_types["event_second_last_type"].astype("string")
        + "__"
        + last_types["event_last_type"].astype("string")
    )

    last_times = last_rows.pivot(
        index="lead_id", columns="rank_from_last", values="event_ts"
    ).reindex(columns=[0, 1, 2])
    timing = pd.DataFrame(index=last_times.index)
    timing["event_hours_between_last_two"] = (
        last_times[0] - last_times[1]
    ).dt.total_seconds() / 3_600
    timing["event_hours_between_second_and_third"] = (
        last_times[1] - last_times[2]
    ).dt.total_seconds() / 3_600
    timing["event_hours_spanned_by_last_three"] = (
        last_times[0] - last_times[2]
    ).dt.total_seconds() / 3_600
    return pd.concat([gaps, last_types, timing], axis=1)


def _session_features(work: pd.DataFrame, gap_minutes: int) -> pd.DataFrame:
    chronological = work.sort_values(["lead_id", "event_ts"], kind="mergesort").copy()
    chronological["gap_minutes"] = (
        chronological.groupby("lead_id", observed=True)["event_ts"].diff().dt.total_seconds()
        / 60
    )
    chronological["new_session"] = chronological["gap_minutes"].isna() | chronological[
        "gap_minutes"
    ].gt(gap_minutes)
    chronological["session_id"] = chronological.groupby("lead_id", observed=True)[
        "new_session"
    ].cumsum()
    chronological["is_high_intent"] = chronological["event_type"].isin(HIGH_INTENT_TYPES)
    sessions = (
        chronological.groupby(["lead_id", "session_id"], observed=True)
        .agg(
            session_start=("event_ts", "min"),
            session_end=("event_ts", "max"),
            session_size=("event_ts", "size"),
            high_intent=("is_high_intent", "max"),
            assignment_ts=("assignment_ts", "first"),
        )
        .reset_index()
    )
    sessions["session_duration_minutes"] = (
        sessions["session_end"] - sessions["session_start"]
    ).dt.total_seconds() / 60
    summary = sessions.groupby("lead_id", observed=True).agg(
        event_session_count=("session_id", "nunique"),
        event_session_mean_size=("session_size", "mean"),
        event_session_max_size=("session_size", "max"),
    )
    last = sessions.sort_values(["lead_id", "session_id"], kind="mergesort").groupby(
        "lead_id", observed=True
    ).tail(1)
    last = last.set_index("lead_id")
    summary["event_last_session_size"] = last["session_size"]
    summary["event_last_session_duration_minutes"] = last["session_duration_minutes"]
    summary["event_hours_since_last_session"] = (
        last["assignment_ts"] - last["session_end"]
    ).dt.total_seconds() / 3_600
    summary["event_high_intent_in_last_session"] = last["high_intent"].astype("int8")
    return summary


def _context_features(work: pd.DataFrame, context_values: tuple[str, ...]) -> pd.DataFrame:
    if not context_values:
        raise ValueError("context vocabulary должен быть fit на train-части")
    context_categories = (*context_values, "__OTHER__")
    contextual = work.copy()
    contextual["ctx_bucket"] = contextual["ctx_seq"].astype("string").where(
        contextual["ctx_seq"].astype("string").isin(context_values), "__OTHER__"
    )

    total_ctx = _pivot_count(
        contextual, "ctx_bucket", "event_ctx_count__", context_categories
    )
    total_ctx.columns = total_ctx.columns.astype(str)
    has_ctx = total_ctx.gt(0).astype("int8")
    has_ctx.columns = [column.replace("event_ctx_count__", "event_ctx_has__") for column in has_ctx]

    selected = contextual.loc[contextual["event_type"].isin(CONTEXT_INTERACTION_TYPES)].copy()
    selected["event_ctx"] = (
        selected["event_type"].astype("string") + "__" + selected["ctx_bucket"].astype("string")
    )
    pairs = tuple(
        f"{event_type}__{context}"
        for event_type in CONTEXT_INTERACTION_TYPES
        for context in context_categories
    )
    pair_counts = _pivot_count(selected, "event_ctx", "event_ctx_pair_count__", pairs)
    pair_recency = selected.pivot_table(
        index="lead_id", columns="event_ctx", values="age_hours", aggfunc="min"
    ).reindex(columns=pairs)
    pair_recency.columns = [f"event_ctx_pair_recency_hours__{column}" for column in pair_recency]

    reverse = contextual.sort_values(
        ["lead_id", "event_ts"], ascending=[True, False], kind="mergesort"
    )
    last_ctx = reverse.groupby("lead_id", observed=True)["ctx_bucket"].first().rename(
        "event_last_ctx_seq"
    )
    high = reverse.loc[reverse["event_type"].isin(HIGH_INTENT_TYPES)]
    last_high = high.groupby("lead_id", observed=True)["ctx_bucket"].first().rename(
        "event_last_high_intent_ctx_seq"
    )
    return pd.concat([total_ctx, has_ctx, pair_counts, pair_recency, last_ctx, last_high], axis=1)


def _price_features(work: pd.DataFrame) -> pd.DataFrame:
    chronological = work.sort_values(["lead_id", "event_ts"], kind="mergesort").copy()
    grouped = chronological.groupby("lead_id", observed=True)
    features = grouped.agg(
        event_price_last=("item_price_log_event", "last"),
        event_price_median=("item_price_log_event", "median"),
        event_price_observation_count=("item_price_log_event", "count"),
        current_item_price_log=("item_price_log_lead", "first"),
    )
    recent_24h = chronological.loc[chronological["age_hours"] <= 24]
    recent_7d = chronological.loc[chronological["age_hours"] <= 168]
    features["event_price_recent_24h_mean"] = recent_24h.groupby(
        "lead_id", observed=True
    )["item_price_log_event"].mean()
    features["event_price_recent_7d_mean"] = recent_7d.groupby(
        "lead_id", observed=True
    )["item_price_log_event"].mean()

    chronological["price_time_days"] = (
        chronological["event_ts"]
        - chronological.groupby("lead_id", observed=True)["event_ts"].transform("min")
    ).dt.total_seconds() / 86_400
    chronological["time_centered"] = chronological["price_time_days"] - chronological.groupby(
        "lead_id", observed=True
    )["price_time_days"].transform("mean")
    chronological["price_centered"] = chronological["item_price_log_event"] - grouped[
        "item_price_log_event"
    ].transform("mean")
    chronological["trend_numerator"] = (
        chronological["time_centered"] * chronological["price_centered"]
    )
    chronological["trend_denominator"] = chronological["time_centered"].pow(2)
    trend = chronological.groupby("lead_id", observed=True).agg(
        numerator=("trend_numerator", "sum"),
        denominator=("trend_denominator", "sum"),
        count=("item_price_log_event", "count"),
    )
    features["event_price_trend_per_day"] = (
        trend["numerator"] / trend["denominator"].replace(0, np.nan)
    ).where(trend["count"] >= 3)
    features["event_price_last_minus_current"] = (
        features["event_price_last"] - features["current_item_price_log"]
    )
    features["event_price_median_minus_current"] = (
        features["event_price_median"] - features["current_item_price_log"]
    )
    features["event_price_ratio_to_current"] = np.exp(
        features["event_price_last_minus_current"].clip(-20, 20)
    )
    return features.drop(columns="current_item_price_log")


def _diversity_features(work: pd.DataFrame) -> pd.DataFrame:
    type_counts = work.groupby(["lead_id", "event_type"], observed=True).size()
    ctx_counts = work.groupby(["lead_id", "ctx_seq"], observed=True).size()
    features = pd.concat(
        [
            _entropy_from_counts(type_counts, "event_type_entropy"),
            _entropy_from_counts(ctx_counts, "event_ctx_entropy"),
        ],
        axis=1,
    )
    typed = _pivot_count(work, "event_type", "", EVENT_TYPES)
    shares = typed.div(typed.sum(axis=1).replace(0, np.nan), axis=0)
    shares.columns = [f"event_share__{column}" for column in shares]
    return features.join(shares, how="outer")


def build_small_tabular_features(data: pd.DataFrame) -> pd.DataFrame:
    additions = pd.DataFrame(index=data.index)
    formulas = {
        "tab_answered_to_assignments_30d": (
            "leadgen_prev_answered_30d",
            "leadgen_prev_assigned_30d",
        ),
        "tab_success_to_assignments_30d": (
            "leadgen_prev_positive_30d",
            "leadgen_prev_assigned_30d",
        ),
        "tab_contacts_to_views_30d": ("user_contacts_30d", "item_views_30d"),
        "tab_chat_to_contacts_30d": ("chat_opens_30d", "user_contacts_30d"),
        "tab_calls_to_contacts_30d": ("call_clicks_30d", "user_contacts_30d"),
        "tab_recent_to_long_views": ("item_views_7d", "item_views_30d"),
    }
    for name, (numerator, denominator) in formulas.items():
        additions[name] = _safe_ratio(data[numerator], data[denominator])
        additions[f"{name}__zero_denominator"] = data[denominator].fillna(0).eq(0).astype("int8")
    additions["tab_missing_count"] = data.drop(
        columns=[column for column in NON_FEATURE_COLUMNS if column in data], errors="ignore"
    ).isna().sum(axis=1)
    return additions


def build_grouped_event_features(
    assignments: pd.DataFrame,
    events: pd.DataFrame,
    groups: tuple[str, ...],
    *,
    spec: FeatureSpec | None = None,
) -> pd.DataFrame:
    base = build_event_features(assignments, events, advanced=False).set_index("lead_id")
    event_groups = tuple(group for group in groups if group != "tabular_ratios")
    if not event_groups:
        return base.reset_index()

    work = _past_events(assignments, events)
    work["age_hours"] = work["age_days"] * 24
    additions: list[pd.DataFrame] = []
    for group in event_groups:
        if group == "recency":
            additions.append(_recency_features(work))
        elif group == "short_windows":
            additions.append(_short_window_features(work))
        elif group == "velocity":
            additions.append(_velocity_features(work))
        elif group == "sequence":
            additions.append(_sequence_features(work))
        elif group.startswith("sessions_"):
            additions.append(_session_features(work, int(group.removeprefix("sessions_").removesuffix("m"))))
        elif group == "context":
            if spec is None:
                raise ValueError("context feature set требует FeatureSpec")
            additions.append(_context_features(work, spec.context_values))
        elif group == "price":
            additions.append(_price_features(work))
        elif group == "diversity":
            additions.append(_diversity_features(work))
        else:
            raise ValueError(f"неизвестная группа event features: {group}")

    result = base.join(additions, how="left").reset_index()
    zero_tokens = (
        "count",
        "nunique",
        "active_days",
        "has_event",
        "has__",
        "interval",
        "in_last_session",
        "zero_",
    )
    zero_columns = [
        column
        for column in result
        if column != "lead_id" and any(token in column for token in zero_tokens)
    ]
    result[zero_columns] = result[zero_columns].fillna(0)
    for column in _categorical_columns(result.drop(columns="lead_id")):
        result[column] = result[column].astype("string").fillna("__NO_EVENT__")
    if len(result) != len(assignments) or not result["lead_id"].is_unique:
        raise AssertionError("event feature groups должны сохранять одну строку на lead_id")
    return result


def build_feature_set(
    assignments: pd.DataFrame,
    events: pd.DataFrame | None,
    feature_set: str,
    *,
    spec: FeatureSpec | None = None,
) -> pd.DataFrame:
    allowed = {
        "raw",
        "derived",
        "events_basic",
        "events_advanced",
        "events_basic_raw",
        "events_advanced_raw",
        "events_basic_raw_no_calendar",
        *FEATURE_SET_GROUPS,
    }
    if feature_set not in allowed:
        raise ValueError(f"неизвестный feature_set: {feature_set}")
    use_derived = feature_set in {"derived", "events_basic", "events_advanced"}
    tabular = build_tabular_features(assignments, derived=use_derived)
    if feature_set == "events_basic_raw_no_calendar":
        tabular = tabular.drop(columns=["assignment_weekday", "is_weekend"], errors="ignore")
    groups = FEATURE_SET_GROUPS.get(feature_set)
    if groups and "tabular_ratios" in groups:
        tabular = pd.concat(
            [tabular.reset_index(drop=True), build_small_tabular_features(assignments).reset_index(drop=True)],
            axis=1,
        )
    if feature_set.startswith("events"):
        if events is None:
            raise ValueError("для event feature set нужен events.csv")
        if groups is not None:
            event_frame = build_grouped_event_features(assignments, events, groups, spec=spec)
        else:
            event_frame = build_event_features(
                assignments,
                events,
                advanced="advanced" in feature_set,
            )
        tabular = pd.concat([tabular.reset_index(drop=True), event_frame.drop(columns="lead_id").reset_index(drop=True)], axis=1)
    for column in _categorical_columns(tabular):
        tabular[column] = tabular[column].astype("string").fillna("__MISSING__")
    if len(tabular) != len(assignments):
        raise AssertionError("число строк feature matrix изменилось")
    return tabular
