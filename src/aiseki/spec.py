"""What a user asks for (:class:`JobSpec`) and how ``--mem`` is resolved, including ``auto`` from measured peaks."""

from __future__ import annotations

import os
import shlex
from dataclasses import asdict, dataclass, field
from typing import Any

from aiseki.settings import EXCEED_ACTIONS, Settings
from aiseki.units import fmt_gib, parse_duration, parse_mem, round_up

PEAK_RUNS_KEPT = 5
PEAK_RUNS_USED = 3


@dataclass
class JobSpec:
    """A job request.

    ``mem`` is per GPU: a size (``30G``), ``all`` (every free GiB of whole GPUs, nothing else of ours on them),
    ``auto`` (the measured peak of earlier runs with the same name, plus a margin; ``all`` on the first run) or
    ``auto:<size>`` (``<size>`` on the first run).
    """

    cmd: list[str]
    mem: str = "auto"
    gpus: int = 1
    gpu_ids: list[int] | None = None
    name: str | None = None
    priority: int = 0
    exclusive: bool = False
    on_exceed: str | None = None
    after: list[int] = field(default_factory=list)
    after_any: list[int] = field(default_factory=list)
    time_limit: float | str | None = None
    cwd: str = field(default_factory=os.getcwd)

    def __post_init__(self) -> None:
        if not self.cmd:
            raise ValueError("no command given")
        if self.gpus < 1:
            raise ValueError("--gpus must be at least 1")
        if self.gpu_ids is not None:
            self.gpu_ids = sorted(set(self.gpu_ids))
            if len(self.gpu_ids) < self.gpus:
                raise ValueError(f"--gpu-ids lists {len(self.gpu_ids)} GPUs but the job needs {self.gpus}")
        if self.on_exceed is not None and self.on_exceed not in EXCEED_ACTIONS:
            raise ValueError(f"--on-exceed must be one of {', '.join(EXCEED_ACTIONS)}")
        for flag, attr in (("--after", "after"), ("--after-any", "after_any")):
            ids = sorted({int(x) for x in getattr(self, attr)})
            if any(i < 1 for i in ids):
                raise ValueError(f"{flag} job ids must be positive")
            setattr(self, attr, ids)
        if self.time_limit is not None:
            seconds = parse_duration(self.time_limit)
            if seconds <= 0:
                raise ValueError("--time must be positive")
            self.time_limit = seconds
        self.mem = str(self.mem).strip().lower()
        if self.mem not in ("auto", "all"):
            parse_mem(self.mem.removeprefix("auto:"))  # validate early

    @property
    def key(self) -> str:
        """Key of the measured-peak record: the name if given, else the exact command line."""
        return self.name or shlex.join(self.cmd)

    @property
    def display_name(self) -> str:
        """The name, else the script (``train.py``) or module (``-m pkg.mod``) the command runs, else its program."""
        if self.name:
            return self.name
        for word, following in zip(self.cmd, [*self.cmd[1:], ""], strict=True):
            if word.endswith((".py", ".sh")):
                return os.path.basename(word)
            if word == "-m" and following:
                return following
        return os.path.basename(self.cmd[0])

    def to_dict(self) -> dict[str, Any]:
        """Return this job specification as a plain dictionary."""
        return asdict(self)


def resolve_mem(spec: JobSpec, peaks: dict[str, Any], settings: Settings) -> tuple[float | None, str]:
    """Turn ``spec.mem`` into GiB per GPU (None: whole GPUs) and a note on how it was chosen."""
    text = spec.mem
    if text == "all":
        return None, "all free memory of whole GPUs"
    if not text.startswith("auto"):
        return parse_mem(text), ""
    runs = [r for r in peaks.get(spec.key, {}).get("runs", []) if r.get("peak") is not None]
    chosen = [r for r in runs if r.get("exit") == 0][-PEAK_RUNS_USED:] or runs[-PEAK_RUNS_USED:]
    if chosen:
        peak = max(float(r["peak"]) for r in chosen)
        mem = round_up(peak * (1 + settings.auto_margin) + settings.auto_extra, 0.5)
        return mem, f"auto: peak {fmt_gib(peak)} over the last {len(chosen)} run(s) + margin"
    if text.startswith("auto:"):
        return parse_mem(text[len("auto:") :]), "auto: first run, given default"
    return None, "auto: first run, whole GPU (later runs reserve the measured peak)"


def record_peak(peaks: dict[str, Any], key: str, run: dict[str, Any]) -> None:
    """Add a finished run (``peak``, ``gpus``, ``exit``, ``seconds``, ``end``) to the peak record of ``key``."""
    entry = peaks.setdefault(key, {"runs": []})
    entry["runs"] = [*entry.get("runs", []), run][-PEAK_RUNS_KEPT:]
