"""Paths in messages of the scripts."""

from pathlib import Path


def short_path(path: str | Path) -> str:
    """A path for messages: relative to the working directory when it is inside it."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(Path.cwd()).as_posix()
    except ValueError:
        return resolved.as_posix()
