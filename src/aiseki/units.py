"""Parsing and formatting of memory sizes and durations.

Memory is handled in GiB (floats) everywhere inside aiseki; ``G`` means GiB, as in ``nvidia-smi``.
"""

from __future__ import annotations

import math
import re

_MEM = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kmgt]?)(?:i?b)?\s*$", re.IGNORECASE)
_MEM_FACTORS = {"": 1.0, "k": 1 / 1024**2, "m": 1 / 1024, "g": 1.0, "t": 1024.0}
_DURATION = re.compile(r"(\d+(?:\.\d+)?)\s*([smhd]?)", re.IGNORECASE)
_DURATION_FACTORS = {"": 1.0, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}


def parse_mem(text: str | float | int, allow_zero: bool = False) -> float:
    """Parse a memory size into GiB: ``30G``, ``30GiB``, ``30gb``, ``512M``, ``1.5T``; a bare number is GiB."""
    if isinstance(text, (int, float)):
        value = float(text)
    else:
        match = _MEM.match(text)
        if not match:
            raise ValueError(f"invalid memory size {text!r}: use a number with an optional unit, e.g. 30G or 512M")
        value = float(match.group(1)) * _MEM_FACTORS[match.group(2).lower()]
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"memory size must be positive, got {text!r}")
    return value


def parse_duration(text: str | float | int) -> float:
    """Parse a duration into seconds: ``90``, ``90s``, ``20m``, ``1h30m``, ``2d``."""
    if isinstance(text, (int, float)):
        seconds = float(text)
    else:
        compact = text.strip().replace(" ", "")
        parts = _DURATION.findall(compact)
        if not compact or "".join(n + u for n, u in parts) != compact:
            raise ValueError(f"invalid duration {text!r}: use e.g. 90s, 20m, 1h30m")
        seconds = sum(float(n) * _DURATION_FACTORS[u.lower()] for n, u in parts)
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"duration must be non-negative, got {text!r}")
    return seconds


def round_up(value: float, step: float = 0.5) -> float:
    """Round ``value`` up to a multiple of ``step`` (tolerant to float noise)."""
    return math.ceil(value / step - 1e-9) * step


def fmt_gib(value: float | None) -> str:
    """Format GiB compactly: ``30G``, ``2.5G``, ``0.25G``; ``-`` for unknown."""
    if value is None:
        return "-"
    if abs(value) >= 100:
        return f"{value:.0f}G"
    text = f"{value:.1f}" if abs(value) >= 1 else f"{value:.2f}"
    return text.rstrip("0").rstrip(".") + "G"


def fmt_duration(seconds: float) -> str:
    """Format a duration for tables: ``45s``, ``12m``, ``3h05m``, ``2d04h``."""
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes}m"
    hours, minutes = divmod(minutes, 60)
    if hours < 48:
        return f"{hours}h{minutes:02d}m"
    days, hours = divmod(hours, 24)
    return f"{days}d{hours:02d}h"
