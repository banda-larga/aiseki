from __future__ import annotations

import pytest

from aiseki.units import fmt_duration, fmt_gib, parse_duration, parse_mem, round_up


@pytest.mark.parametrize(
    ("text", "gib"),
    [
        ("30G", 30.0),
        ("30", 30.0),
        ("30GiB", 30.0),
        ("30gb", 30.0),
        ("512M", 0.5),
        ("1.5T", 1536.0),
        (" 8 g ", 8.0),
        (4, 4.0),
    ],
)
def test_parse_mem(text: str, gib: float) -> None:
    assert parse_mem(text) == gib


@pytest.mark.parametrize("text", ["", "abc", "-1G", "0", "1X", "nanG"])
def test_parse_mem_rejects(text: str) -> None:
    with pytest.raises(ValueError, match="memory size"):
        parse_mem(text)


def test_parse_mem_zero_when_allowed() -> None:
    assert parse_mem("0", allow_zero=True) == 0.0


@pytest.mark.parametrize(
    ("text", "seconds"), [("90", 90), ("90s", 90), ("20m", 1200), ("1h30m", 5400), ("2d", 172800), ("0.5h", 1800)]
)
def test_parse_duration(text: str, seconds: float) -> None:
    assert parse_duration(text) == seconds


@pytest.mark.parametrize("text", ["", "m", "1x", "1h-2m"])
def test_parse_duration_rejects(text: str) -> None:
    with pytest.raises(ValueError, match="duration"):
        parse_duration(text)


def test_formatting() -> None:
    assert fmt_gib(30.0) == "30G" and fmt_gib(2.5) == "2.5G" and fmt_gib(0.25) == "0.25G" and fmt_gib(None) == "-"
    assert fmt_gib(512.0) == "512G"
    assert fmt_duration(45) == "45s" and fmt_duration(720) == "12m" and fmt_duration(11100) == "3h05m"
    assert fmt_duration(3 * 86400 + 4 * 3600) == "3d04h"
    assert round_up(7.6) == 8.0 and round_up(8.0) == 8.0 and round_up(8.01) == 8.5
