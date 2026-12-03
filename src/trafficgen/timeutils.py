"""Time constants, hourly ranges and durations, shared by all parts of the project."""

from datetime import datetime

import pandas as pd

HOURS_PER_WEEK = 7 * 24
SECONDS_PER_HOUR = 3600

TimeLike = str | datetime | pd.Timestamp


def format_duration(seconds: float) -> str:
    """Format a duration for messages: ``42 s``, ``3 min 05 s`` or ``2 h 04 min``."""
    total = max(0, round(seconds))
    if total < 60:
        return f"{total} s"
    minutes, rest = divmod(total, 60)
    if minutes < 60:
        return f"{minutes} min {rest:02d} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min"


def hourly_range(start: TimeLike, end: TimeLike) -> pd.DatetimeIndex:
    """Build the hours of a time range, including ``start`` and excluding ``end``.

    Args:
        start: First hour of the range.
        end: Hour right after the last hour of the range.

    Returns:
        One timestamp per hour.

    Raises:
        ValueError: If a bound is not a whole hour or is timezone-aware, or if ``end``
            is not after ``start``.
    """
    first, stop = pd.Timestamp(start), pd.Timestamp(end)
    for bound in (first, stop):
        if bound.tz is not None:
            raise ValueError(f"expected a naive datetime: {bound}")
        if bound != bound.floor("h"):
            raise ValueError(f"expected a whole hour: {bound}")
    if stop <= first:
        raise ValueError(f"end must be after start: {first} to {stop}")
    return pd.date_range(first, stop, freq="h", inclusive="left", name="datetime")
