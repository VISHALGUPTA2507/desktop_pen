"""Deterministic timezone-aware natural-language date/time parser for NEXA tasks."""

from __future__ import annotations

import calendar
import os
import re
from datetime import UTC, date, datetime, time, timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from nexa.core.exceptions import ValidationError

_MAX_EXPRESSION_LEN = 160

_WEEKDAYS: dict[str, int] = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

_MONTHS: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_RELATIVE_RE = re.compile(
    r"^(?:in|after)\s+(\d+)\s+"
    r"(minute|minutes|min|mins|hour|hours|hr|hrs|day|days|week|weeks)"
    r"(?:\s+at\s+(.+))?$"
)
_NEXT_WEEKDAY_RE = re.compile(
    r"^next\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)$"
)
_DMY_MONTH_RE = re.compile(r"^(\d{1,2})\s+([a-z]+)\s+(\d{4})$")
_MDY_MONTH_RE = re.compile(r"^([a-z]+)\s+(\d{1,2}),?\s+(\d{4})$")
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_ISO_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[tT ]\d{2}:\d{2}(?::\d{2})?(?:z|[+-]\d{2}:\d{2})?$"
)
_SLASH_OR_DMY_NUMERIC_RE = re.compile(r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}")
_TIME_12H_RE = re.compile(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)$")
_TIME_24H_RE = re.compile(r"^(\d{1,2}):(\d{2})$")


_OFFSET_TZ_RE = re.compile(r"^([+-])(\d{2}):(\d{2})$")


def _parse_timezone_string(name: str) -> tzinfo:
    """Resolve UTC, +/-HH:MM offsets, or IANA ZoneInfo names safely."""
    cleaned = name.strip()
    if not cleaned:
        raise ValidationError("Timezone name cannot be empty.")
    if cleaned.upper() in {"UTC", "Z", "ETC/UTC"}:
        return UTC

    offset_match = _OFFSET_TZ_RE.fullmatch(cleaned)
    if offset_match is not None:
        sign = 1 if offset_match.group(1) == "+" else -1
        hours = int(offset_match.group(2))
        minutes = int(offset_match.group(3))
        if hours > 23 or minutes > 59:
            raise ValidationError(f"Invalid timezone offset '{name}'.")
        return timezone(sign * timedelta(hours=hours, minutes=minutes), name=cleaned)

    try:
        return ZoneInfo(cleaned)
    except ZoneInfoNotFoundError as exc:
        raise ValidationError(f"Unknown or unavailable timezone '{name}'.") from exc


def resolve_timezone(timezone_name: str | tzinfo | None = None) -> tzinfo:
    """Resolve an explicit timezone/IANA zone, env NEXA_TIMEZONE, or OS local timezone."""
    if isinstance(timezone_name, tzinfo):
        return timezone_name
    if isinstance(timezone_name, str):
        return _parse_timezone_string(timezone_name)

    env_tz = os.environ.get("NEXA_TIMEZONE", "").strip()
    if env_tz:
        return _parse_timezone_string(env_tz)

    local_tz = datetime.now().astimezone().tzinfo
    return local_tz or UTC


def to_utc_iso(dt: datetime) -> str:
    """Convert a timezone-aware datetime into normalized UTC ISO-8601 format."""
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValidationError("Datetime must be timezone-aware.")
    return dt.astimezone(UTC).replace(microsecond=0).isoformat()


def _parse_time_of_day(raw_time: str) -> time:
    """Parse unambiguous 12-hour AM/PM or 24-hour HH:MM time expressions."""
    text = raw_time.strip().lower()
    if not text:
        raise ValidationError("Time expression after 'at' cannot be empty.")
    if text == "noon":
        return time(12, 0, 0)
    if text == "midnight":
        return time(0, 0, 0)

    match_12 = _TIME_12H_RE.fullmatch(text)
    if match_12 is not None:
        hour = int(match_12.group(1))
        minute = int(match_12.group(2) or 0)
        meridiem = match_12.group(3)
        if not (1 <= hour <= 12) or not (0 <= minute <= 59):
            raise ValidationError(f"Invalid 12-hour time '{raw_time}'.")
        if meridiem == "am":
            hour_24 = 0 if hour == 12 else hour
        else:
            hour_24 = 12 if hour == 12 else hour + 12
        return time(hour_24, minute, 0)

    match_24 = _TIME_24H_RE.fullmatch(text)
    if match_24 is not None:
        hour = int(match_24.group(1))
        minute = int(match_24.group(2))
        if not (0 <= hour <= 23) or not (0 <= minute <= 59):
            raise ValidationError(f"Invalid 24-hour time '{raw_time}'.")
        return time(hour, minute, 0)

    raise ValidationError(
        f"Ambiguous or invalid time '{raw_time}'. "
        "Specify AM/PM (e.g., '10 AM') or HH:MM (e.g., '14:30')."
    )


def _add_one_calendar_month(source: date) -> date:
    """Advance date by one calendar month, clamping end-of-month days safely."""
    next_year = source.year + (1 if source.month == 12 else 0)
    next_month = 1 if source.month == 12 else source.month + 1
    max_day = calendar.monthrange(next_year, next_month)[1]
    return date(next_year, next_month, min(source.day, max_day))


def _parse_date_base(
    base_text: str, ref: datetime, default_hour: int, default_minute: int
) -> tuple[date, time]:
    """Parse deterministic date expressions without time-of-day modifiers."""
    if base_text == "today":
        return ref.date(), time(23, 59, 59)

    if base_text == "tomorrow":
        return ref.date() + timedelta(days=1), time(default_hour, default_minute, 0)

    if base_text == "day after tomorrow":
        return ref.date() + timedelta(days=2), time(default_hour, default_minute, 0)

    if base_text == "next month":
        return _add_one_calendar_month(ref.date()), time(default_hour, default_minute, 0)

    wd_match = _NEXT_WEEKDAY_RE.fullmatch(base_text)
    if wd_match is not None:
        target_wd = _WEEKDAYS[wd_match.group(1)]
        delta_days = (target_wd - ref.weekday()) % 7
        if delta_days == 0:
            delta_days = 7
        return ref.date() + timedelta(days=delta_days), time(default_hour, default_minute, 0)

    if base_text in _WEEKDAYS:
        raise ValidationError(
            f"Ambiguous weekday '{base_text}'. Use 'next {base_text.capitalize()}' instead."
        )

    if _SLASH_OR_DMY_NUMERIC_RE.fullmatch(base_text):
        raise ValidationError(
            f"Ambiguous numeric date '{base_text}'. Use YYYY-MM-DD or '15 December 2026'."
        )

    iso_match = _ISO_DATE_RE.fullmatch(base_text)
    if iso_match is not None:
        try:
            parsed_date = date(
                int(iso_match.group(1)),
                int(iso_match.group(2)),
                int(iso_match.group(3)),
            )
        except ValueError as exc:
            raise ValidationError(f"Invalid calendar date '{base_text}': {exc}") from exc
        return parsed_date, time(default_hour, default_minute, 0)

    dmy_match = _DMY_MONTH_RE.fullmatch(base_text)
    if dmy_match is not None:
        day = int(dmy_match.group(1))
        month_name = dmy_match.group(2)
        year = int(dmy_match.group(3))
        month = _MONTHS.get(month_name)
        if month is None:
            raise ValidationError(f"Unknown month '{month_name}' in '{base_text}'.")
        try:
            parsed_date = date(year, month, day)
        except ValueError as exc:
            raise ValidationError(f"Invalid calendar date '{base_text}': {exc}") from exc
        return parsed_date, time(default_hour, default_minute, 0)

    mdy_match = _MDY_MONTH_RE.fullmatch(base_text)
    if mdy_match is not None:
        month_name = mdy_match.group(1)
        day = int(mdy_match.group(2))
        year = int(mdy_match.group(3))
        month = _MONTHS.get(month_name)
        if month is None:
            raise ValidationError(f"Unknown month '{month_name}' in '{base_text}'.")
        try:
            parsed_date = date(year, month, day)
        except ValueError as exc:
            raise ValidationError(f"Invalid calendar date '{base_text}': {exc}") from exc
        return parsed_date, time(default_hour, default_minute, 0)

    raise ValidationError(f"Unsupported or ambiguous date/time expression: '{base_text}'.")


def parse_natural_datetime(
    expression: str,
    *,
    reference_now: datetime | None = None,
    timezone_name: str | tzinfo | None = None,
    allow_past: bool = False,
    default_hour: int = 9,
    default_minute: int = 0,
) -> datetime:
    """Deterministically parse a date/time expression into a timezone-aware datetime.

    Rejects invalid, ambiguous, or unexpected past expressions rather than guessing.
    """
    if not isinstance(expression, str) or any(ch in expression for ch in ("\x00", "\r", "\n")):
        raise ValidationError("Date/time expression must be valid single-line text.")

    normalized = " ".join(expression.strip().split())
    if not normalized:
        raise ValidationError("Date/time expression cannot be empty.")
    if len(normalized) > _MAX_EXPRESSION_LEN:
        raise ValidationError(f"Date/time expression exceeds {_MAX_EXPRESSION_LEN} characters.")
    if not (0 <= default_hour <= 23 and 0 <= default_minute <= 59):
        raise ValidationError("Default hour/minute must be valid 24-hour clock values.")

    if timezone_name is not None:
        active_tz = resolve_timezone(timezone_name)
    elif reference_now is not None and reference_now.tzinfo is not None:
        active_tz = reference_now.tzinfo
    else:
        active_tz = resolve_timezone(None)

    if reference_now is None:
        ref = datetime.now(active_tz)
    else:
        if reference_now.tzinfo is None or reference_now.utcoffset() is None:
            raise ValidationError("Reference datetime must be timezone-aware.")
        ref = reference_now.astimezone(active_tz)

    lower = normalized.lower()

    # 1. Explicit ISO-8601 datetime strings (with or without explicit offset)
    if _ISO_DATETIME_RE.fullmatch(lower):
        iso_candidate = normalized[:-1] + "+00:00" if lower.endswith("z") else normalized
        try:
            parsed_iso = datetime.fromisoformat(iso_candidate)
        except ValueError as exc:
            raise ValidationError(f"Invalid ISO datetime '{expression}': {exc}") from exc
        if parsed_iso.tzinfo is None or parsed_iso.utcoffset() is None:
            result = parsed_iso.replace(tzinfo=active_tz)
        else:
            result = parsed_iso.astimezone(active_tz)
        if not allow_past and result < ref:
            raise ValidationError(f"Parsed date/time '{result.isoformat()}' is in the past.")
        return result

    # 2. Relative duration expressions ("in 2 hours", "in 30 minutes", "in 3 days", "after 2 weeks")
    rel_match = _RELATIVE_RE.fullmatch(lower)
    if rel_match is not None:
        amount = int(rel_match.group(1))
        unit = rel_match.group(2)
        explicit_time_str = rel_match.group(3)
        if amount <= 0:
            raise ValidationError("Relative duration must be greater than zero.")

        if unit in {"minute", "minutes", "min", "mins"}:
            if explicit_time_str is not None:
                raise ValidationError(
                    f"Cannot combine minute offset '{expression}' with an explicit 'at' time."
                )
            result = (ref.astimezone(UTC) + timedelta(minutes=amount)).astimezone(active_tz)
        elif unit in {"hour", "hours", "hr", "hrs"}:
            if explicit_time_str is not None:
                raise ValidationError(
                    f"Cannot combine hour offset '{expression}' with an explicit 'at' time."
                )
            result = (ref.astimezone(UTC) + timedelta(hours=amount)).astimezone(active_tz)
        else:
            days = amount * 7 if unit in {"week", "weeks"} else amount
            target_date = ref.date() + timedelta(days=days)
            if explicit_time_str is not None:
                target_time = _parse_time_of_day(explicit_time_str)
            else:
                target_time = ref.time().replace(tzinfo=None, microsecond=0)
            result = datetime.combine(target_date, target_time, tzinfo=active_tz)

        if not allow_past and result < ref:
            raise ValidationError(f"Parsed date/time '{result.isoformat()}' is in the past.")
        return result

    # 3. Date expression with optional "at <time>"
    if " at " in lower:
        parts = lower.rsplit(" at ", 1)
        base_text = parts[0].strip()
        time_text = parts[1].strip()
        target_date, _ = _parse_date_base(base_text, ref, default_hour, default_minute)
        target_time = _parse_time_of_day(time_text)
    else:
        target_date, target_time = _parse_date_base(lower, ref, default_hour, default_minute)

    result = datetime.combine(target_date, target_time, tzinfo=active_tz)
    if not allow_past and result < ref:
        raise ValidationError(f"Parsed date/time '{result.isoformat()}' is in the past.")
    return result
