"""Shared fixtures: a simulated GPU machine (fake backend) with its own aiseki home."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from aiseki.fake import make_machine, set_outside
from aiseki.scheduler import Scheduler


@dataclass
class Machine:
    dir: Path
    home: Path
    records: Path

    def scheduler(self, **settings: Any) -> Scheduler:
        values = {"backend": f"fake:{self.dir}", "poll": 0.1, "margin": 0.0, "grace": 2.0, **settings}
        return Scheduler(self.home, **values)

    def outside(self, entries: list[dict[str, Any]]) -> None:
        set_outside(self.dir, entries)

    def job(self, mem: float, seconds: float = 0.5, **extra: Any) -> list[str]:
        """Command of a fake job holding ``mem`` GiB per GPU; it appends its start/end times to ``records``."""
        cmd = [
            sys.executable,
            "-m",
            "aiseki.fake",
            "--mem",
            str(mem),
            "--seconds",
            str(seconds),
            "--record",
            str(self.records),
        ]
        for key, value in extra.items():
            cmd += [f"--{key.replace('_', '-')}", str(value)]
        return cmd

    def read_records(self) -> list[dict[str, Any]]:
        if not self.records.exists():
            return []
        return [json.loads(line) for line in self.records.read_text().splitlines() if line.strip()]


@pytest.fixture
def machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Machine]:
    """Factory: ``machine([24, 24])`` creates two fake 24 GiB GPUs."""
    for key in (
        "AISEKI_HOME",
        "AISEKI_MARGIN",
        "AISEKI_AGE",
        "AISEKI_POLL",
        "AISEKI_BUDGET",
        "AISEKI_ON_EXCEED",
        "AISEKI_GPUS",
    ):
        monkeypatch.delenv(key, raising=False)

    def create(totals: list[float], base: float = 0.0, hide_pids: bool = False) -> Machine:
        fake = make_machine(tmp_path / "machine", totals, base=base, hide_pids=hide_pids)
        monkeypatch.setenv("AISEKI_BACKEND", f"fake:{fake}")  # the fake jobs read it
        return Machine(fake, tmp_path / "home", tmp_path / "records.jsonl")

    return create


def wait_until(predicate: Callable[[], bool], timeout: float = 20.0, interval: float = 0.05) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        time.sleep(interval)


def max_concurrent(records: list[dict[str, Any]], gpu: int) -> float:
    """Largest total memory (from the jobs' own records) held at once on ``gpu``."""
    events = []
    for r in records:
        if gpu in r["gpus"]:
            events += [(r["start"], r["mem"]), (r["end"], -r["mem"])]
    level = peak = 0.0
    for _, delta in sorted(events, key=lambda e: (e[0], e[1])):
        level += delta
        peak = max(peak, level)
    return peak
