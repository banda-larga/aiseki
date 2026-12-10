"""Settings: defaults, then ``<home>/config.json`` (shared by every job using that home), then ``AISEKI_*`` env."""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from aiseki.units import parse_duration, parse_mem

EXCEED_ACTIONS = ("warn", "block", "kill")
ISOLATION = ("session", "group")


def default_home() -> Path:
    """``$AISEKI_HOME``, else ``$XDG_STATE_HOME/aiseki``, else ``~/.local/state/aiseki``.

    The home is per user and independent of how aiseki was installed, so jobs started with ``uvx``, ``uv tool``
    or ``pip`` share one queue.
    """
    if env := os.environ.get("AISEKI_HOME"):
        return Path(env).expanduser()
    state = os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state")
    return Path(state) / "aiseki"


@dataclass(frozen=True)
class Settings:
    """Scheduler settings. Memory in GiB per GPU, times in seconds."""

    margin: float = 2.0
    """Memory kept free on every GPU on top of all reservations and outside usage."""
    age: float = 1200.0
    """A job waiting this long holds memory for itself: no later job may take it, so the GPU drains for it."""
    poll: float = 2.0
    """Seconds between GPU queries; one process queries for everyone."""
    budget: float | None = None
    """Upper bound on the memory aiseki jobs may reserve together on each GPU (None: the whole GPU)."""
    gpus: tuple[int, ...] | None = None
    """GPU indices aiseki may use (None: all)."""
    on_exceed: str = "block"
    """What happens when a job uses more than it reserved: warn, block (no new jobs on that GPU), kill."""
    hold: float = 600.0
    """A process outside aiseki counts at the highest usage seen in the last ``hold`` seconds (0: current usage),
    so a colleague's job that frees memory between phases is not squeezed out when it grows back."""
    tolerance: float = 0.5
    """Usage above the reservation by at most this much does not count as exceeding it."""
    grace: float = 30.0
    """Seconds between SIGTERM and SIGKILL when a job is cancelled or killed."""
    auto_margin: float = 0.10
    """``--mem auto`` reserves the measured peak times (1 + auto_margin) plus auto_extra."""
    auto_extra: float = 1.0
    isolate: str = "session"
    """Jobs start in a new session (session) or only a new process group (group, stays in the caller's session)."""
    backend: str = "auto"
    """auto (NVML, then nvidia-smi), nvml, nvidia-smi or fake:<dir>."""

    def __post_init__(self) -> None:
        if self.on_exceed not in EXCEED_ACTIONS:
            raise ValueError(f"on_exceed must be one of {', '.join(EXCEED_ACTIONS)}, got {self.on_exceed!r}")
        if self.isolate not in ISOLATION:
            raise ValueError(f"isolate must be one of {', '.join(ISOLATION)}, got {self.isolate!r}")
        if self.poll <= 0:
            raise ValueError("poll must be positive")

    def with_values(self, values: dict[str, Any], source: str = "setting") -> Settings:
        """A copy with string or typed values applied. Errors name the ``source`` and the key."""
        changes = {}
        for key, value in values.items():
            if key not in _PARSERS:
                raise ValueError(f"unknown {source} {key!r}; known: {', '.join(_PARSERS)}")
            try:
                changes[key] = _parse(key, value)
            except ValueError as exc:
                raise ValueError(f"{source} {key}: {exc}") from None
        return replace(self, **changes)


def _gpu_list(value: Any) -> tuple[int, ...]:
    items = value if isinstance(value, (list, tuple)) else str(value).split(",")
    return tuple(sorted({int(x) for x in items}))


_PARSERS: dict[str, Callable[[Any], Any]] = {
    "margin": lambda v: parse_mem(v, allow_zero=True),
    "age": parse_duration,
    "poll": parse_duration,
    "budget": parse_mem,
    "gpus": _gpu_list,
    "on_exceed": str,
    "hold": parse_duration,
    "tolerance": lambda v: parse_mem(v, allow_zero=True),
    "grace": parse_duration,
    "auto_margin": float,
    "auto_extra": lambda v: parse_mem(v, allow_zero=True),
    "isolate": str,
    "backend": str,
}
OPTIONAL = ("budget", "gpus")


def _parse(key: str, value: Any) -> Any:
    if value is None or (isinstance(value, str) and value.strip().lower() in ("", "none", "null")):
        if key in OPTIONAL:
            return None
        raise ValueError("cannot be empty")
    return _PARSERS[key](value)


def config_path(home: Path) -> Path:
    return home / "config.json"


def load_settings(home: Path, overrides: dict[str, Any] | None = None) -> Settings:
    """Defaults, then the home's config.json, then ``AISEKI_<KEY>`` environment variables, then ``overrides``."""
    settings = Settings()
    path = config_path(home)
    if path.is_file():
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} is not valid JSON: {exc}") from exc
        settings = settings.with_values(data, source=str(path))
    for key in _PARSERS:
        name = f"AISEKI_{key.upper()}"
        if name in os.environ:
            try:
                settings = replace(settings, **{key: _parse(key, os.environ[name])})
            except ValueError as exc:
                raise ValueError(f"environment variable {name}: {exc}") from None
    return settings.with_values(overrides or {})


def save_setting(home: Path, key: str, value: str | None) -> None:
    """Set (or with None, remove) one key of the home's config.json, validating it first."""
    path = config_path(home)
    data = json.loads(path.read_text()) if path.is_file() else {}
    if value is None:
        data.pop(key, None)
    else:
        Settings().with_values({key: value})  # validate
        data[key] = value
    home.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".config.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    if home.stat().st_mode & stat.S_IWGRP:
        os.chmod(tmp, 0o664)
    os.replace(tmp, path)
