"""Stage 5.3 unit tests for deterministic natural-language date/time parsing."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from nexa.core.exceptions import ValidationError
from nexa.tasks.datetime_parser import parse_natural_datetime, resolve_timezone, to_utc_iso

IST = ZoneInfo("Asia/Kolkata")
NY = ZoneInfo("America/New_York")


def test_supported_relative_and_named_expressions() -> None:
    ref = datetime(2026, 12, 14, 14, 15, 0, tzinfo=IST)  # Monday

    today_dt = parse_natural_datetime("today", reference_now=ref)
    assert today_dt == datetime(2026, 12, 14, 23, 59, 59, tzinfo=IST)

    assert parse_natural_datetime("tomorrow", reference_now=ref) == datetime(
        2026, 12, 15, 9, 0, tzinfo=IST
    )
    assert parse_natural_datetime("day after tomorrow", reference_now=ref) == datetime(
        2026, 12, 16, 9, 0, tzinfo=IST
    )
    assert parse_natural_datetime("next Friday", reference_now=ref) == datetime(
        2026, 12, 18, 9, 0, tzinfo=IST
    )
    # Same weekday ('Monday') advances 7 days to next Monday
    assert parse_natural_datetime("next Monday", reference_now=ref) == datetime(
        2026, 12, 21, 9, 0, tzinfo=IST
    )

    assert parse_natural_datetime("in 2 hours", reference_now=ref) == datetime(
        2026, 12, 14, 16, 15, tzinfo=IST
    )
    assert parse_natural_datetime("in 30 minutes", reference_now=ref) == datetime(
        2026, 12, 14, 14, 45, tzinfo=IST
    )
    assert parse_natural_datetime("in 3 days", reference_now=ref) == datetime(
        2026, 12, 17, 14, 15, tzinfo=IST
    )
    assert parse_natural_datetime("after 2 weeks", reference_now=ref) == datetime(
        2026, 12, 28, 14, 15, tzinfo=IST
    )
    assert parse_natural_datetime("next month", reference_now=ref) == datetime(
        2027, 1, 14, 9, 0, tzinfo=IST
    )


def test_expressions_with_time_and_explicit_dates() -> None:
    ref = datetime(2026, 12, 14, 10, 0, 0, tzinfo=IST)

    assert parse_natural_datetime("tomorrow at 10 AM", reference_now=ref) == datetime(
        2026, 12, 15, 10, 0, tzinfo=IST
    )
    assert parse_natural_datetime("today at 6 PM", reference_now=ref) == datetime(
        2026, 12, 14, 18, 0, tzinfo=IST
    )
    assert parse_natural_datetime("15 December 2026 at 9 AM", reference_now=ref) == datetime(
        2026, 12, 15, 9, 0, tzinfo=IST
    )
    assert parse_natural_datetime("December 20, 2026 at 14:30", reference_now=ref) == datetime(
        2026, 12, 20, 14, 30, tzinfo=IST
    )
    assert parse_natural_datetime("2026-12-25 at 8:15 AM", reference_now=ref) == datetime(
        2026, 12, 25, 8, 15, tzinfo=IST
    )
    assert parse_natural_datetime("tomorrow at 12 AM", reference_now=ref) == datetime(
        2026, 12, 15, 0, 0, tzinfo=IST
    )
    assert parse_natural_datetime("tomorrow at 12 PM", reference_now=ref) == datetime(
        2026, 12, 15, 12, 0, tzinfo=IST
    )


def test_midnight_month_year_and_leap_year_boundaries() -> None:
    # Midnight + year rollover
    nye_late = datetime(2026, 12, 31, 23, 0, 0, tzinfo=IST)
    assert parse_natural_datetime("in 2 hours", reference_now=nye_late) == datetime(
        2027, 1, 1, 1, 0, 0, tzinfo=IST
    )
    assert parse_natural_datetime("tomorrow", reference_now=nye_late) == datetime(
        2027, 1, 1, 9, 0, 0, tzinfo=IST
    )

    # Leap-year vs non-leap-year month-end clamping on "next month"
    jan_31_leap = datetime(2024, 1, 31, 8, 0, 0, tzinfo=IST)
    assert parse_natural_datetime("next month", reference_now=jan_31_leap) == datetime(
        2024, 2, 29, 9, 0, 0, tzinfo=IST
    )
    jan_31_common = datetime(2025, 1, 31, 8, 0, 0, tzinfo=IST)
    assert parse_natural_datetime("next month", reference_now=jan_31_common) == datetime(
        2025, 2, 28, 9, 0, 0, tzinfo=IST
    )

    # Explicit leap-day parsing: 2024 valid, 2025 rejected
    leap_ok = parse_natural_datetime(
        "29 February 2024 at 9 AM",
        reference_now=datetime(2024, 2, 1, 9, 0, tzinfo=IST),
    )
    assert leap_ok == datetime(2024, 2, 29, 9, 0, tzinfo=IST)

    with pytest.raises(ValidationError):
        parse_natural_datetime(
            "29 February 2025 at 9 AM",
            reference_now=datetime(2025, 2, 1, 9, 0, tzinfo=IST),
        )


def test_timezone_awareness_env_resolution_and_past_date_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ref_utc = datetime(2026, 12, 14, 12, 0, 0, tzinfo=UTC)
    parsed_ny = parse_natural_datetime("tomorrow at 10 AM", reference_now=ref_utc, timezone_name=NY)
    assert parsed_ny.tzinfo == NY
    assert parsed_ny.utcoffset() == timedelta(hours=-5)
    assert to_utc_iso(parsed_ny) == "2026-12-15T15:00:00+00:00"

    # Configurable timezone from NEXA_TIMEZONE environment variable (no hardcoded fallback)
    monkeypatch.setenv("NEXA_TIMEZONE", "Asia/Kolkata")
    assert resolve_timezone(None) == ZoneInfo("Asia/Kolkata")

    monkeypatch.setenv("NEXA_TIMEZONE", "+05:30")
    resolved_env = resolve_timezone(None)
    assert resolved_env.utcoffset(datetime.now(UTC)) == timedelta(hours=5, minutes=30)

    monkeypatch.setenv("NEXA_TIMEZONE", "UTC")
    assert resolve_timezone(None) is UTC

    # OS local timezone resolution when env and explicit timezone are unset
    monkeypatch.delenv("NEXA_TIMEZONE", raising=False)
    local_resolved = resolve_timezone(None)
    assert local_resolved.utcoffset(datetime.now(UTC)) is not None

    # DST transition verification with real IANA America/New_York zone
    before_spring = datetime(2026, 3, 8, 1, 30, tzinfo=NY)  # EST (-05:00)
    plus_two_hours = parse_natural_datetime("in 2 hours", reference_now=before_spring)
    assert to_utc_iso(plus_two_hours) == "2026-03-08T08:30:00+00:00"
    assert plus_two_hours.utcoffset() == timedelta(hours=-4)

    before_dst_day = datetime(2026, 3, 7, 10, 0, tzinfo=NY)
    next_morning = parse_natural_datetime("tomorrow at 10 AM", reference_now=before_dst_day)
    assert next_morning.utcoffset() == timedelta(hours=-4)
    assert to_utc_iso(next_morning) == "2026-03-08T14:00:00+00:00"

    # Past date/time is rejected by default, permitted only when allow_past=True
    afternoon = datetime(2026, 12, 14, 15, 0, 0, tzinfo=IST)
    with pytest.raises(ValidationError, match="past"):
        parse_natural_datetime("today at 9 AM", reference_now=afternoon)
    with pytest.raises(ValidationError, match="past"):
        parse_natural_datetime("10 December 2026 at 9 AM", reference_now=afternoon)

    allowed = parse_natural_datetime("today at 9 AM", reference_now=afternoon, allow_past=True)
    assert allowed == datetime(2026, 12, 14, 9, 0, tzinfo=IST)


def test_rejects_invalid_and_ambiguous_expressions() -> None:
    ref = datetime(2026, 12, 14, 10, 0, 0, tzinfo=IST)
    bad_inputs = (
        "",
        "   ",
        "bad\nexpression",
        "sometime next week",
        "yesterday",
        "Monday",
        "03/04/2026",
        "tomorrow at 5",
        "tomorrow at 13 PM",
        "tomorrow at 25:00",
        "in 0 hours",
        "after 0 weeks",
        "31 April 2026",
        "in 2 hours at 10 AM",
    )
    for expr in bad_inputs:
        with pytest.raises(ValidationError):
            parse_natural_datetime(expr, reference_now=ref)

    with pytest.raises(ValidationError):
        parse_natural_datetime("tomorrow", reference_now=datetime(2026, 12, 14, 10, 0))
    with pytest.raises(ValidationError):
        resolve_timezone("Invalid/Zone_Name")
