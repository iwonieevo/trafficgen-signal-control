"""Paths, durations and measures in the messages of the scripts."""

from pathlib import Path
from typing import Any

# The measures of a simulation as the scripts print them: key, label, format.
MEASURE_LINES = (
    ("vehicles", "vehicles", "{:.0f}"),
    ("unfinished", "still on the way at the end", "{:.0f}"),
    ("waiting_time_s", "waiting time per vehicle", "{:.1f} s"),
    ("time_loss_s", "time loss per vehicle", "{:.1f} s"),
    ("travel_time_s", "travel time per vehicle", "{:.1f} s"),
    ("depart_delay_s", "depart delay per vehicle", "{:.1f} s"),
)


def short_path(path: str | Path) -> str:
    """A path for messages: relative to the working directory when it is inside it."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(Path.cwd()).as_posix()
    except ValueError:
        return resolved.as_posix()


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


def format_measures(measures: dict[str, Any]) -> list[str]:
    """The measures of a simulation, one line each, for messages."""
    lines = []
    for key, label, form in MEASURE_LINES:
        value = measures.get(key)
        lines.append(f"  {label:<29} {'n/a' if value is None else form.format(value)}")
    return lines
