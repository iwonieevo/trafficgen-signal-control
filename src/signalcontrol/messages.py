"""Paths and durations in the messages of the scripts."""

from pathlib import Path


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
