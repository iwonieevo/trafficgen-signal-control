"""Paths and durations for messages."""

import pytest

from signalcontrol.messages import format_duration


@pytest.mark.parametrize(
    ("seconds", "text"),
    [(0, "0 s"), (42.4, "42 s"), (59.6, "1 min 00 s"), (185, "3 min 05 s"), (7440, "2 h 04 min")],
)
def test_format_duration(seconds, text):
    assert format_duration(seconds) == text
