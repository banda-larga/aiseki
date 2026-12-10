"""A simulated GPU machine for tests, CI and trying aiseki on a laptop.

Select it with ``AISEKI_BACKEND=fake:<dir>``. The directory holds:

``gpus.json``
    ``{"gpus": [{"total": 80, "name": "Fake GPU", "base": 0.3}, ...], "hide_pids": false}``. ``base`` is memory
    the driver uses with no processes; ``hide_pids`` simulates a container where the driver reports memory but no
    processes (the PIDs live in another namespace).
``outside.json`` (optional)
    ``[{"gpu": 0, "mem": 10, "pid": 123}, ...]``: processes outside aiseki, e.g. a colleague's notebook. A missing
    or null ``pid`` is a process this machine cannot see.
``procs/<pid>.json``
    Written by fake jobs (``python -m aiseki.fake --mem 5 --seconds 3``): ``{"gpus": [0], "mem": 5}``, the memory
    the process holds on each GPU of ``CUDA_VISIBLE_DEVICES``. Files of dead processes are ignored.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from aiseki.backends import BackendError, Gpu, GpuProcess, Snapshot
from aiseki.ledger import write_atomic
from aiseki.procs import pid_exists


class FakeBackend:
    """File-backed GPU backend for tests and demos (``fake:<dir>``)."""

    name = "fake"

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self.dir = Path(directory)
        if not (self.dir / "gpus.json").is_file():
            raise BackendError(f"fake backend: {self.dir / 'gpus.json'} not found")

    def _load(self, relative: str) -> Any:
        """A JSON file of the machine, or None if it is missing or being replaced."""
        try:
            return json.loads((self.dir / relative).read_text())
        except (OSError, json.JSONDecodeError):
            return None

    def snapshot(self) -> Snapshot:
        """Read the machine's JSON files and return a :class:`Snapshot`."""
        spec = self._load("gpus.json")
        if not isinstance(spec, dict) or not isinstance(spec.get("gpus"), list):
            raise BackendError(f"fake backend: {self.dir / 'gpus.json'} is not a valid machine description")
        hide = bool(spec.get("hide_pids", False))
        totals = [float(g["total"]) for g in spec["gpus"]]
        used = [float(g.get("base", 0.0)) for g in spec["gpus"]]
        holders: list[tuple[int | None, int, float]] = [  # (pid, gpu, GiB)
            (entry.get("pid"), int(entry["gpu"]), float(entry["mem"])) for entry in self._load("outside.json") or []
        ]
        for path in sorted(self.dir.glob("procs/*.json")):
            data = self._load(f"procs/{path.name}")
            if path.stem.isdigit() and pid_exists(int(path.stem)) and isinstance(data, dict):
                holders += [(int(path.stem), int(gpu), float(data["mem"])) for gpu in data["gpus"]]
        procs = []
        for pid, gpu, mem in holders:
            used[gpu] += mem
            if pid is not None and not hide:
                procs.append(GpuProcess(int(pid), gpu, mem))
        names = [str(g.get("name", "Fake GPU")) for g in spec["gpus"]]
        gpus = tuple(Gpu(i, f"GPU-fake-{i}", names[i], totals[i], min(used[i], totals[i])) for i in range(len(totals)))
        return Snapshot(gpus, tuple(procs), self.name)


def make_machine(
    directory: str | os.PathLike[str], totals: list[float], base: float = 0.0, hide_pids: bool = False
) -> Path:
    """Create a fake machine with GPUs of the given sizes (GiB); returns the directory."""
    path = Path(directory)
    (path / "procs").mkdir(parents=True, exist_ok=True)
    gpus = [{"total": t, "name": "Fake GPU", "base": base} for t in totals]
    _write_json(path / "gpus.json", {"gpus": gpus, "hide_pids": hide_pids})
    return path


def set_outside(directory: str | os.PathLike[str], entries: list[dict[str, object]]) -> None:
    """Replace the fake machine's outside processes."""
    _write_json(Path(directory) / "outside.json", entries)


def _write_json(path: Path, data: object) -> None:
    write_atomic(path, json.dumps(data))


def _visible_gpus() -> list[int]:
    value = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return [int(x) for x in value.split(",") if x.strip().isdigit()]


def main(argv: list[str] | None = None) -> int:
    """A fake GPU job: holds ``--mem`` GiB on each visible GPU for ``--seconds``."""
    parser = argparse.ArgumentParser(prog="python -m aiseki.fake", description=main.__doc__)
    parser.add_argument("--mem", type=float, required=True, help="GiB held on each GPU")
    parser.add_argument("--seconds", type=float, default=1.0)
    parser.add_argument("--peak", type=float, help="GiB held from --peak-at seconds on")
    parser.add_argument("--peak-at", type=float, default=0.0)
    parser.add_argument("--exit", type=int, default=0, help="exit code")
    parser.add_argument("--record", help="append a JSON line with start/end times and GPUs to this file")
    args = parser.parse_args(argv)
    backend = os.environ.get("AISEKI_BACKEND", "")
    if not backend.startswith("fake:"):
        parser.error("AISEKI_BACKEND must be fake:<dir>")
    proc_file = Path(backend[len("fake:") :]) / "procs" / f"{os.getpid()}.json"
    gpus = _visible_gpus()
    start = time.time()
    current = None
    try:
        while (elapsed := time.time() - start) < args.seconds:
            mem = args.peak if args.peak is not None and elapsed >= args.peak_at else args.mem
            if mem != current:
                _write_json(proc_file, {"gpus": gpus, "mem": mem})
                current = mem
            time.sleep(min(0.05, max(0.0, args.seconds - elapsed)))
    finally:
        proc_file.unlink(missing_ok=True)
    if args.record:
        line = {
            "job": os.environ.get("AISEKI_JOB_ID"),
            "gpus": gpus,
            "mem": args.mem,
            "start": start,
            "end": time.time(),
        }
        with open(args.record, "a") as fh:
            fh.write(json.dumps(line) + "\n")
    return int(args.exit)


if __name__ == "__main__":
    raise SystemExit(main())
